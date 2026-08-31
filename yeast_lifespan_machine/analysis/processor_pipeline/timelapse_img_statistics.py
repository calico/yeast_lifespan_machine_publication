import argparse
import hashlib
import io
import json
import logging
import os
import time
import numpy as np
import pandas as pd
import warnings
import dask.array as da
import fsspec
from yeast_lifespan_machine.utils import tifffile
# NOTE: ``dask.distributed`` (Client/LocalCluster) is imported lazily inside the
# cluster launchers below so this module imports in environments that only have
# ``dask`` + ``pyarrow`` (e.g. the pipeline-api container running --no_cluster).

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.utils import slurm_utils
from yeast_lifespan_machine.utils import stack_utils
from yeast_lifespan_machine.analysis.analysis_utils import parquet_stored_data
import threading


config_defaults = config.CONFIG

# Order of statistics stacked along the trailing measurement axis by
# ``_process_block``. The first four are the original measurements (kept in
# place for backward compatibility with existing parquet/.npy files); the rest
# are foci-detection / intensity-shape metrics. This list MUST stay in sync
# with ``parquet_stored_data._MEASUREMENT_NAMES_BY_COUNT`` so downstream code
# can name each measurement from the array shape alone.
MEASUREMENT_NAMES = [
    "mean",             # nanmean intensity over Y,X
    "max",              # nanmax intensity
    "95",               # 95th percentile intensity
    "size",             # summed intensity of the reference channel (cell size proxy)
    "std",              # standard deviation of intensity
    "n_above_mean",     # count of pixels brighter than the cell mean
    "frac_above_2std",  # fraction of pixels brighter than mean + 2*std (foci fraction)
    "skew",             # Fisher-Pearson skewness of the intensity distribution
    "median",           # median intensity
]
N_MEASUREMENTS = len(MEASUREMENT_NAMES)


def load_array_from_file(file_name):
    """Loads a TIFF file and ensures it has a 5D shape (T, Z, C, Y, X).

    Streams ``gs://`` URIs via fsspec/gcsfs; local paths are opened directly.
    Reads the full file into RAM so tifffile's IFD seeks don't trigger
    repeated network round-trips.
    """
    with fsspec.open(file_name, "rb") as f:
        image_bytes = f.read()

    with tifffile.TiffFile(io.BytesIO(image_bytes)) as tif:
        tif.imagej_metadata.pop('channels', None)
        a = tif.asarray()

    return stack_utils.to_tzcyx(a)


def _load_tif_from_row(row):
    """Loads the primary image TIF for a given row."""
    assert hasattr(row, 'processed_tif'), "Row must have 'processed_tif' attribute"
    with fsspec.open(row.processed_tif, "rb") as f:
        image_bytes = f.read()
    return stack_utils.to_tzcyx(tifffile.imread(io.BytesIO(image_bytes)))


def _load_mask_from_row(row):
    """Loads the segmentation mask TIF for a given row."""
    assert hasattr(row, 'segmentation__path'), "Row must have 'segmentation__path' attribute"
    return load_array_from_file(row.segmentation__path)


def load_and_pad_mask(row, pad_to=None, seg_ch=0):
    """Load a mask and pad it to the same shape as the data."""
    a = _load_mask_from_row(row)
    a = a[:, :, seg_ch:seg_ch+1, :, :]
    pad_y = pad_to[-2] - a.shape[-2]
    pad_x = pad_to[-1] - a.shape[-1]
    
    # Corrected padding to handle odd/even differences robustly
    a = np.pad(
        a,
        (
            (0, 0), #T
            (0, 0), #Z
            (0, 0), #C
            (pad_y // 2, pad_y - (pad_y // 2)), #Y
            (pad_x // 2, pad_x - (pad_x // 2))  #X
        )
    ).astype('float32')
    a[a==0] = np.nan
    return a


def _process_block(block_indices, catchers_df, sample_shape, verbose=False):
    """
    Loads, processes, and calculates statistics for a block of images.
    This function contains the core logic and runs on a single Dask worker.
    It operates entirely on NumPy arrays, minimizing overhead.
    """
    # Corrected syntax: initialized an empty list
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    warnings.filterwarnings("ignore", message="Mean of empty slice")

    results_list = []
    # Iterate over the indices assigned to this block by Dask
    for idx in block_indices:
        row = catchers_df.iloc[idx]
        with np.errstate(invalid='ignore'):
            # 1. Load data for a single item
            catcher_image = _load_tif_from_row(row) ## TZCYX
            if verbose:
                print(f"Processing image {row.id} with shape {catcher_image.shape}")

            # Identify non-zero channels to reduce memory and computation
            original_c_dim = catcher_image.shape[2]
            non_zero_channels = np.where(np.any(catcher_image != 0, axis=(0, 1, 3, 4)))[0]

            if len(non_zero_channels) == 0:
                # Handle edge case of all-zero image - keep at least one channel
                non_zero_channels = np.array([0])

            # Extract only non-zero channels for processing
            catcher_image = catcher_image[:, :, non_zero_channels, :, :]
            if verbose:
                print(f"Processing {len(non_zero_channels)}/{original_c_dim} non-zero channels for image {row.id}")

            mask = load_and_pad_mask(row, pad_to=sample_shape) ## TZCYX
            if verbose:
                print(f"Loaded mask for image {row.id} with shape {mask.shape}")

            # 2. Perform calculations using NumPy
            mask_proj = np.nanmax(mask, axis=-4, keepdims=True) ## TZCYX
            del mask  # Release mask memory

            masked_catcher = (catcher_image * mask_proj).astype('float32') ## TZCYX
            del catcher_image, mask_proj  # Release intermediate arrays
            if verbose:
                print(f"Masked catcher shape for image {row.id}: {masked_catcher.shape}")

            # Do a z-projection
            max_proj = np.nanmax(masked_catcher, axis=-4, keepdims=True) ## TZCYX
            del masked_catcher  # Release masked_catcher memory
            if verbose:
                print(f"Max projection shape for image {row.id}: {max_proj.shape} (TZCYX)")

            # ---- Statistics over the Y and X dimensions (per T, Z, C) ----
            # Every metric reduces over axis=(-2, -1) -- the 2D (Y, X) patch --
            # collapsing it to one scalar per (T, Z, C). The keepdims versions of
            # mean/std are only used so they broadcast back against the pixels of
            # that same patch for the pixel-wise foci metrics below.
            cell_mean_k = np.nanmean(max_proj, axis=(-2, -1), keepdims=True)  ## TZC11
            cell_std_k = np.nanstd(max_proj, axis=(-2, -1), keepdims=True)    ## TZC11

            # Number of valid (non-NaN, i.e. in-mask) pixels per patch; used to
            # normalise the pixel counts into fractions.
            n_valid = np.sum(~np.isnan(max_proj), axis=(-2, -1)).astype('float32')  ## TZC

            # Basic intensity statistics.
            cell_mean = cell_mean_k[..., 0, 0]                                    ## TZC
            cell_std = cell_std_k[..., 0, 0]                                      ## TZC
            cell_max = np.nanmax(max_proj, axis=(-2, -1)).astype('float32')       ## TZC
            cell_p95 = np.nanpercentile(max_proj, 95, axis=(-2, -1)).astype('float32')  ## TZC
            cell_median = np.nanmedian(max_proj, axis=(-2, -1)).astype('float32')  ## TZC

            # Foci metrics. NaN comparisons evaluate to False, so out-of-mask
            # pixels are excluded from the counts automatically. Each pixel is
            # compared only against its own patch's mean/std.
            n_above_mean = np.sum(max_proj > cell_mean_k, axis=(-2, -1)).astype('float32')  ## TZC
            n_above_2std = np.sum(
                max_proj > (cell_mean_k + 2.0 * cell_std_k), axis=(-2, -1)
            ).astype('float32')                                                   ## TZC
            with np.errstate(divide='ignore', invalid='ignore'):
                frac_above_2std = np.where(
                    n_valid > 0, n_above_2std / n_valid, 0.0
                ).astype('float32')                                               ## TZC

            # Skewness (Fisher-Pearson standardized 3rd moment) of each patch.
            # Foci push the intensity distribution to the right (positive skew).
            m3 = np.nanmean((max_proj - cell_mean_k) ** 3, axis=(-2, -1))         ## TZC
            with np.errstate(divide='ignore', invalid='ignore'):
                cell_skew = np.where(
                    cell_std > 0, m3 / (cell_std ** 3), 0.0
                ).astype('float32')                                               ## TZC

            # Cell size: summed intensity of the first (reference) channel,
            # repeated across channels to keep a rectangular measurement axis.
            n_channels = max_proj.shape[2]
            cell_size = np.nansum(max_proj[:, :, 0, :, :], axis=(-2, -1))         ## TZ
            cell_size = np.repeat(
                cell_size[:, :, np.newaxis], n_channels, axis=-1
            ).astype('float32')                                                   ## TZC
            del max_proj  # Release max_proj after all statistics are calculated

            if verbose:
                print(f"Computed {N_MEASUREMENTS} statistics for image {row.id}, "
                      f"each with shape {cell_mean.shape} (TZC)")

            # Stack every statistic along a new trailing measurement axis, in the
            # exact order declared by MEASUREMENT_NAMES.
            data = np.stack(
                [
                    cell_mean, cell_max, cell_p95, cell_size,
                    cell_std, n_above_mean, frac_above_2std, cell_skew, cell_median,
                ],
                axis=-1,
            ).astype('float32')                                                   ## TZC(M)
            del (cell_mean, cell_max, cell_p95, cell_size, cell_std,
                 n_above_mean, n_above_2std, frac_above_2std, cell_skew,
                 cell_median, cell_mean_k, cell_std_k, n_valid, m3)

            # Pad the channel axis back to the original channel count so the
            # output shape is consistent across images regardless of which
            # channels happened to be non-zero.
            if len(non_zero_channels) < original_c_dim:
                full = np.zeros(
                    (data.shape[0], data.shape[1], original_c_dim, data.shape[3]),
                    dtype='float32',
                )
                full[:, :, non_zero_channels, :] = data
                data = full
                if verbose:
                    print(f"Padded statistics back to {original_c_dim} channels for image {row.id}")

            if verbose:
                print(f"Final data shape for image {row.id}: {data.shape} "
                      f"(T, Z, C, {N_MEASUREMENTS})")
            results_list.append(data)

        # Stack results for all images in the block into a single NumPy array
        if not results_list:
            # Handle empty blocks if they can occur, returning a correctly shaped
            # empty array (N=0, T, Z=1, C, M).
            return np.empty(
                (0, sample_shape[0], 1, sample_shape[2], N_MEASUREMENTS),
                dtype='float32',
            )

    return np.stack(results_list, axis=0)

def prepare_dask_arrays_optimized(catchers, block_size=16):
    """
    Prepares a Dask array for the entire dataset using the map_blocks strategy.
    This creates a small, efficient Dask graph.
    """
    # Get sample shape and dtype from the first image to inform Dask
    sample = _load_tif_from_row(catchers.iloc[0])
    n_images = len(catchers)

    # Create a 1D Dask array of indices. Dask handles the last smaller chunk automatically
    # when given an integer chunk size.
    indices_da = da.arange(n_images, chunks=block_size)
    n_full_blocks = n_images // block_size

    # Calculate the size of the last, smaller block
    last_block_size = n_images % block_size

    # Create a tuple of chunk sizes
    image_chunks = (block_size,) * n_full_blocks
    if last_block_size > 0:
        image_chunks += (last_block_size,)
    image_chunks = tuple(image_chunks)
    

    # Define the shape and dtype of the output for Dask's graph construction
    output_t_dim = sample.shape[0]
    output_z_dim_processed = 1  # The Z-dimension is projected to size 1
    output_c_dim = sample.shape[2]
    output_dtype = 'float32'

    # Provide a 'meta' array, a zero-length prototype of the output.
    meta_array = np.empty((0, output_t_dim, output_z_dim_processed, output_c_dim, N_MEASUREMENTS), dtype=output_dtype)
    # Map the processing function over the blocks of indices.
    # This is the most robust way to handle transformations that add dimensions.
    data_da = da.map_blocks(
        _process_block,
        indices_da,
        catchers_df=catchers,
        sample_shape=sample.shape,
        dtype=output_dtype,
        meta=meta_array,
        new_axis=[1, 2, 3, 4],
        chunks=(image_chunks,) + (output_t_dim, output_z_dim_processed, output_c_dim, N_MEASUREMENTS),
        verbose=False
    )
    return data_da

def _save_npy(path, arr):
    """Save a numpy array to a local path or a ``gs://`` URI (via fsspec)."""
    if "://" in str(path):
        with fsspec.open(path, "wb") as f:
            np.save(f, arr)
    else:
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        np.save(path, arr)


def _load_npy(path):
    """Load a numpy array from a local path or a ``gs://`` URI (via fsspec)."""
    if "://" in str(path):
        with fsspec.open(path, "rb") as f:
            return np.load(f)
    return np.load(path)


def _fs_for(path):
    """Return an fsspec filesystem for ``path`` (local or ``gs://``)."""
    path = str(path)
    if "://" in path:
        return fsspec.filesystem(path.split("://", 1)[0])
    return fsspec.filesystem("file")


def _ckpt_path(checkpoint_dir, name):
    """Join a filename onto a checkpoint dir (local or ``gs://``)."""
    return str(checkpoint_dir).rstrip("/") + "/" + name


def _npy_exists(path):
    """True if ``path`` (local or ``gs://``) exists."""
    return _fs_for(path).exists(str(path))


def _read_manifest(checkpoint_dir):
    """Return the checkpoint manifest dict, or None if absent."""
    path = _ckpt_path(checkpoint_dir, "manifest.json")
    if not _npy_exists(path):
        return None
    with fsspec.open(path, "r") as f:
        return json.load(f)


def _write_manifest(checkpoint_dir, manifest):
    with fsspec.open(_ckpt_path(checkpoint_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


def _clear_checkpoints(checkpoint_dir):
    """Remove all checkpoint files for a stale/mismatched or finished run."""
    fs = _fs_for(checkpoint_dir)
    if fs.exists(str(checkpoint_dir)):
        fs.rm(str(checkpoint_dir), recursive=True)


def _run_key(catchers):
    """Stable hash of the ordered catcher ids, used to detect a changed query."""
    ids = np.ascontiguousarray(catchers.id.values)
    return hashlib.sha1(ids.tobytes()).hexdigest()


def _compute_data_in_chunks(catchers, experiment_name, block_size, n_chunks,
                            checkpoint_dir):
    """Compute the measurement array in ``n_chunks`` coarse checkpoints.

    Each chunk is a contiguous group of catchers: it is computed with the Dask
    graph, gathered to the client, and saved to ``checkpoint_dir`` as
    ``chunk_<i>.npy``. On a later run, any chunk already on disk is loaded
    instead of recomputed -- so a lost cluster only costs the unfinished chunks,
    not the whole run.

    A ``manifest.json`` records the experiment, chunk count, block size and a
    hash of the ordered catcher ids; if the current query doesn't match it the
    stale checkpoints are cleared before recomputing, so chunk ``i`` can never
    silently correspond to a different set of catchers across runs.

    Returns the full ``(N, T, Z, C, M)`` array (chunks concatenated in order).
    Checkpoint cleanup is left to the caller so the files survive a later
    parquet-write failure.
    """
    n_images = len(catchers)
    n_chunks = max(1, min(n_chunks, n_images))

    # Guard against reusing checkpoints from a different query/config.
    run_key = _run_key(catchers)
    current = {
        "experiment": experiment_name,
        "n_chunks": n_chunks,
        "block_size": block_size,
        "run_key": run_key,
        "n_catchers": n_images,
    }
    existing = _read_manifest(checkpoint_dir)
    if existing is not None and (
        existing.get("run_key") != run_key
        or existing.get("n_chunks") != n_chunks
        or existing.get("block_size") != block_size
    ):
        print(f"Checkpoint manifest in {checkpoint_dir} doesn't match this run "
              f"(different catchers/chunks/block_size); clearing stale checkpoints.")
        _clear_checkpoints(checkpoint_dir)
        existing = None
    if "://" not in str(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
    if existing is None:
        _write_manifest(checkpoint_dir, current)

    chunk_indices = [c for c in np.array_split(np.arange(n_images), n_chunks) if len(c)]

    chunks = []
    for i, idx in enumerate(chunk_indices):
        chunk_path = _ckpt_path(checkpoint_dir, f"chunk_{i:04d}.npy")
        if _npy_exists(chunk_path):
            print(f"Loaded chunk {i + 1}/{len(chunk_indices)} from {chunk_path}")
            chunks.append(_load_npy(chunk_path))
            continue
        chunk_catchers = catchers.iloc[idx].reset_index(drop=True)
        print(f"Computing chunk {i + 1}/{len(chunk_indices)} "
              f"({len(chunk_catchers)} catchers)... Check Dask dashboard for progress.")
        data_da = prepare_dask_arrays_optimized(chunk_catchers, block_size=block_size)
        chunk_data = data_da.compute()
        _save_npy(chunk_path, chunk_data)
        print(f"Saved chunk {i + 1}/{len(chunk_indices)} to {chunk_path}")
        chunks.append(chunk_data)

    return np.concatenate(chunks, axis=0)


def process_data(experiment_name, filters=None, allow_cloud_storage=False,
                 block_size=16, limit=None, save_parquet=True, parquet_path=None,
                 save_arrays=False, array_path=None, version=None,
                 n_chunks=20, checkpoint_dir=None, keep_checkpoints=False):
    """
    Retrieves data and processes it using the optimized Dask pipeline.

    Saving is controlled independently for the two output formats:

    - ``save_parquet`` (default True): write results as a parquet to
      ``parquet_path``. When ``parquet_path`` is None it defaults to the project
      measurements-bucket path ``gs://<bucket>/simple-features/<exp>.parquet``
      (or ``<exp>.<version>.parquet`` when ``version`` is given). Any local path
      or ``gs://`` URI is accepted.
    - ``save_arrays`` (default False): also write the raw ``.npy`` arrays (data
      and catcher ids) into the directory ``array_path`` (default
      ``/data/yeast_lifespan_machine/processed_data/<exp>/``), as
      ``<exp>.mean.max.95.size.npy`` and ``<exp>.catcher_ids.npy``. Local or
      ``gs://`` directories are both supported.

    ``version``, when given, both labels the default parquet path and filters
    the catchers by ``processor_version`` (equivalent to passing
    ``--filters '{"processor_version": <version>}'``), unless a
    ``processor_version`` filter is already supplied.
    """
    t0 = time.time()
    print('Retrieving catchers...', end='')
    query_filters = {'experiment__name': experiment_name}
    query_filters.update(filters) if filters else None
    # A --version also selects which processed catchers to pull, unless an
    # explicit processor_version filter was already supplied.
    if version is not None and 'processor_version' not in query_filters:
        query_filters['processor_version'] = version
    catchers = {}
    def f():
        c_q = ylm.db.models.ProcessedCatcher.objects.filter(**query_filters)
        catchers['catchers'] = pd.DataFrame(
            c_q.values(
                'id', 'processed_tif', 'channel__channel_number', 'segmentation__path'
            )
        )
    th = threading.Thread(target=f)
    th.start()
    th.join()
    catchers = catchers['catchers']
    catchers['allow_cloud_storage'] = allow_cloud_storage
    print(f'done. {len(catchers)} catchers found.')

    if len(catchers) == 0:
        print("No catchers found for this experiment. Exiting.")
        return None
    if limit is not None and len(catchers) > limit:
        print(f'--limit {limit}: truncating from {len(catchers)} to {limit} catchers.')
        catchers = catchers.head(limit).reset_index(drop=True)
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    # Written up-front as a record of what this run is processing; removed on
    # successful completion (a failed/interrupted run leaves it for debugging).
    catchers_csv = f"catchers_to_process_{timestamp}.csv"
    catchers.to_csv(catchers_csv, index=False)
    # Compute in coarse checkpoint chunks: each chunk is gathered and saved to
    # checkpoint_dir as it finishes, so a lost cluster only costs the unfinished
    # chunks -- a rerun loads the completed ones from disk instead of recomputing.
    if checkpoint_dir is None:
        checkpoint_dir = f"./{experiment_name}_checkpoints"
    print(f"Computing results in up to {n_chunks} chunks "
          f"(checkpoints: {checkpoint_dir})...")
    data = _compute_data_in_chunks(
        catchers, experiment_name, block_size=block_size, n_chunks=n_chunks,
        checkpoint_dir=checkpoint_dir,
    )
    print('Computation complete.')
    print(f"Data shape: {data.shape} (N, T, Z, C, {N_MEASUREMENTS}); measurements={MEASUREMENT_NAMES}")

    # Always dump the raw arrays to the current working directory first, as a
    # safety net. The compute above is expensive, so we persist locally before
    # attempting any (possibly-remote) parquet/array writes that could fail.
    cwd_data_npy = f'{experiment_name}.mean.max.95.size.npy'
    cwd_id_npy = f'{experiment_name}.catcher_ids.npy'
    print(f"Saving arrays to current working directory: {cwd_data_npy} and {cwd_id_npy}")
    _save_npy(cwd_data_npy, data)
    _save_npy(cwd_id_npy, catchers.id.values)

    if save_parquet:
        # Write the parquet directly to parquet_path (local or gs://). pyarrow
        # handles both; there's no separate "upload" step.
        if parquet_path is None:
            print(parquet_stored_data.__file__)
            parquet_path = parquet_stored_data.bucket_parquet_uri(experiment_name, version=version)
        try:
            parquet_stored_data.convert_arrays_to_parquet(
                data, catchers.id.values, output_path=parquet_path, experiment_name=experiment_name,
            )
            print(f"Saved parquet to {parquet_path}")
        except Exception as e:
            # If the write failed for any reason (bad cloud path, missing local
            # directory, etc.), fall back to a copy in the current working
            # directory so the results aren't lost.
            local_parquet_path = os.path.basename(str(parquet_path).rstrip("/"))
            print(f"Failed to save parquet to {parquet_path}: {e}")
            if os.path.abspath(local_parquet_path) == os.path.abspath(str(parquet_path)):
                # Already targeting the cwd -- nothing left to fall back to.
                raise
            print(f"Saving parquet locally instead to {local_parquet_path}")
            parquet_stored_data.convert_arrays_to_parquet(
                data, catchers.id.values, output_path=local_parquet_path,
                experiment_name=experiment_name,
            )

    if save_arrays:
        # Write the raw .npy arrays into array_path (a directory, local or gs://).
        if array_path is None:
            array_path = f'/data/yeast_lifespan_machine/processed_data/{experiment_name}'
        data_npy_path = os.path.join(array_path, f'{experiment_name}.mean.max.95.size.npy')
        id_npy_path = os.path.join(array_path, f'{experiment_name}.catcher_ids.npy')
        print(f"Saving arrays to {data_npy_path} and {id_npy_path}")
        _save_npy(data_npy_path, data)
        _save_npy(id_npy_path, catchers.id.values)

    # Run finished successfully -- drop the catchers-to-process record and the
    # per-chunk checkpoints (the parquet is written, so they're no longer needed).
    if os.path.exists(catchers_csv):
        os.remove(catchers_csv)
    if not keep_checkpoints:
        print(f"Removing checkpoints in {checkpoint_dir}")
        _clear_checkpoints(checkpoint_dir)

    t1 = time.time()
    print(f"Processing completed in {(t1 - t0)/60:.2f} minutes.")
    return data


def parse_args():
    parser = argparse.ArgumentParser(description='Process experiment data.')
    parser.add_argument('--experiment_name', type=str, help='The name of the experiment to process')
    parser.add_argument('--n_workers', type=int, default=8, help='Number of workers for Dask cluster')
    parser.add_argument('--threads_per_worker', type=int, default=4, help='Threads per worker. Local: passed to LocalCluster. SLURM: also drives cores= (CPUs allocated per job). GKE: maps to CPU request/limit on each worker pod (Autopilot requires requests==limits).')
    parser.add_argument('--save_parquet', action=argparse.BooleanOptionalAction, default=True, help='Save results as a parquet (default: on; use --no-save_parquet to skip). Written to --parquet_path.')
    parser.add_argument('--parquet_path', type=str, default=None, help='Where to write the parquet: a local path or a gs:// URI. Default: the measurements-bucket path for this experiment (gs://<bucket>/simple-features/<exp>.parquet, or <exp>.<version>.parquet with --version). Bucket is the MEASUREMENTS_BUCKET config key.')
    parser.add_argument('--save_arrays', action='store_true', help='Also save the raw .npy arrays (data + catcher ids). Default: off.')
    parser.add_argument('--array_path', type=str, default=None, help='Directory (local or gs://) to write the .npy arrays into when --save_arrays is set; files are named <exp>.mean.max.95.size.npy and <exp>.catcher_ids.npy. Default: /data/yeast_lifespan_machine/processed_data/<exp>/.')
    parser.add_argument('--version', type=str, default=None, help='Optional version label used to build the default --parquet_path (<exp>.<version>.parquet). Also filters catchers by processor_version (unless a processor_version filter is passed via --filters). Omit for the default <exp>.parquet and no version filter.')
    parser.add_argument('--no_cluster', action='store_true', help="Run the compute locally with dask's default (threaded) scheduler -- no dask.distributed cluster/dashboard. Used by the pipeline API's /image_statistics endpoint. When --parquet_path is omitted, the output defaults to a local file under the image-statistics dir (config IMAGE_STATISTICS_DIR / data/image_statistics) instead of the cloud measurements bucket.")
    parser.add_argument('--slurm_cluster', action='store_true', help='Use SLURM cluster')
    parser.add_argument('--wait_on_slurm_job', type=int, default=None, help='Wait for the specified slurm job to finish before running')
    parser.add_argument('--filters', type=str, default=None, help='JSON string to filter catchers (e.g., \'{"channel__channel_number": 1}\') ')
    parser.add_argument('--allow_cloud_storage', action='store_true', help='Allow cloud storage access for TIF files')
    parser.add_argument('--test', action='store_true', help='Run in test mode with a small subset of data')
    parser.add_argument('--block_size', type=int, default=16, help='Block size for Dask array processing')
    parser.add_argument('--n_chunks', type=int, default=20, help='Number of coarse checkpoint chunks to split the compute into. Each chunk is computed, gathered, and saved to --checkpoint_dir as it finishes; on a rerun, existing chunk files are loaded instead of recomputed, so a lost cluster only costs the unfinished chunks. Default: 20.')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory (local or gs://) for per-chunk checkpoint .npy files. Default: ./<experiment_name>_checkpoints.')
    parser.add_argument('--keep_checkpoints', action='store_true', help='Keep the per-chunk checkpoint files after a successful run (default: delete them once the parquet is written).')
    parser.add_argument('--limit', type=int, default=None, help='Optional cap on the number of catchers to process (truncates after the DB query). Useful for smoke tests, e.g. --limit 100.')
    parser.add_argument('--mem_per_cpu', type=int, default=8, help='SLURM: memory per CPU in GB. Total per-worker memory is mem_per_cpu * threads_per_worker.')
    parser.add_argument('--gke_cluster', action='store_true', help='Use a GKE-backed Dask cluster (driven from this local machine via dask-kubernetes). Requires kubectl context already pointed at your GKE cluster.')
    parser.add_argument('--gke_namespace', type=str, default='dask', help='Kubernetes namespace for the Dask cluster')
    parser.add_argument('--gke_cluster_name', type=str, default='ylm-dask', help='Name of the DaskCluster CR')
    parser.add_argument('--gke_ksa', type=str, default='dask-worker-sa', help='Kubernetes ServiceAccount for scheduler+worker pods. Must be bound to a GSA with GCS read on the TIF buckets.')
    parser.add_argument('--gke_docker_image', type=str, default=None, help='Docker image (with ylm + deps) for scheduler and workers, e.g. <region>-docker.pkg.dev/<project>/<repo>/<image>:<tag>')
    parser.add_argument('--gke_worker_memory_gb', type=int, default=4, help='Memory request/limit per worker pod in GiB. Autopilot enforces a 1 vCPU : 1-6.5 GiB ratio.')
    parser.add_argument('--gke_adapt', action='store_true', help='Use adaptive scaling (1..n_workers) instead of a fixed worker count.')
    args = parser.parse_args()
    args.filters = json.loads(args.filters) if args.filters else None
    return args

def test(args):
    """
    Runs a test with a small subset of data.
    """
    print('Retrieving catchers...', end='')
    experiment_name = args.experiment_name
    filters = args.filters
    query_filters = {'experiment__name': experiment_name}
    query_filters.update(filters) if filters else None

    catchers = {}
    def f():
        c_q = ylm.db.models.ProcessedCatcher.objects.filter(**query_filters)
        catchers['catchers'] = pd.DataFrame(
            c_q.values(
                'id', 'processed_tif', 'channel__channel_number', 'segmentation__path'
            )
        )
    th = threading.Thread(target=f)
    th.start()
    th.join()
    catchers = catchers['catchers']
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    catchers_csv = f"catchers_to_process_{timestamp}.csv"
    catchers.to_csv(catchers_csv, index=False)
    print('done.')

    if len(catchers) == 0:
        print("No catchers found for this experiment. Exiting.")
        return None

    sample = _load_tif_from_row(catchers.iloc[0])
    _process_block([0, 1], catchers, sample.shape, verbose=True)

    # Clean up the catchers-to-process record on successful completion.
    if os.path.exists(catchers_csv):
        os.remove(catchers_csv)


def main_slurm(args):
    from dask.distributed import Client
    from dask_jobqueue import SLURMCluster
    total_mem = f'{args.mem_per_cpu * args.threads_per_worker}G'
    cluster = SLURMCluster(
        memory=total_mem,
        cores=args.threads_per_worker,
        processes=1,
        walltime="12:00:00",
        job_script_prologue=[
            f'export PYTHONPATH={os.path.dirname(ylm.__path__[0])}:$PYTHONPATH',
            'MALLOC_TRIM_THRESHOLD_=0'
        ]
    )
    cluster.scale(args.n_workers)
    client = Client(cluster)
    print(f"Dask dashboard link: {client.dashboard_link}")
    process_data(args.experiment_name, filters=args.filters, block_size=args.block_size, limit=args.limit, save_parquet=args.save_parquet, parquet_path=args.parquet_path, save_arrays=args.save_arrays, array_path=args.array_path, version=args.version, n_chunks=args.n_chunks, checkpoint_dir=args.checkpoint_dir, keep_checkpoints=args.keep_checkpoints)
    client.close()
    cluster.close()

def main_gke(args):
    """Drive a GKE-backed Dask cluster from this local process.

    The scheduler and workers run as pods in the ``dask`` namespace on your GKE
    cluster (e.g. Autopilot), managed by the Dask Kubernetes Operator.
    dask-kubernetes port-forwards to the scheduler so the local Client
    connects over localhost. The Kubernetes ServiceAccount (``--gke_ksa``) must
    be Workload-Identity-bound to a GSA with read access on the TIF /
    processed-data / cv-results buckets.

    The docker image must include this package and its runtime deps.
    """
    from dask.distributed import Client
    from dask_kubernetes.operator import KubeCluster, make_cluster_spec

    if not args.gke_docker_image:
        raise SystemExit('--gke_docker_image is required when using --gke_cluster')

    # The operator creates one Deployment + ReplicaSet per worker. Pushing past
    # ~100 at once 429s GKE Autopilot's control plane ("storage is
    # (re)initializing") which causes the operator to lose track of pods and
    # tear the cluster down mid-compute. If you need more compute, raise
    # threads_per_worker / gke_worker_memory_gb instead.
    MAX_GKE_WORKERS = 96
    if args.n_workers > MAX_GKE_WORKERS:
        raise SystemExit(
            f'--n_workers {args.n_workers} exceeds the safe cap of '
            f'{MAX_GKE_WORKERS} for the dask-kubernetes operator on GKE '
            f'Autopilot. Raise --threads_per_worker or --gke_worker_memory_gb '
            f'instead to do more per worker.'
        )

    resources = {
        "requests": {"cpu": str(args.threads_per_worker), "memory": f"{args.gke_worker_memory_gb}Gi"},
        "limits":   {"cpu": str(args.threads_per_worker), "memory": f"{args.gke_worker_memory_gb}Gi"},
    }
    spec = make_cluster_spec(
        name=args.gke_cluster_name,
        image=args.gke_docker_image,
        n_workers=args.n_workers,
        resources=resources,
    )
    for role in ("scheduler", "worker"):
        spec["spec"][role]["spec"]["serviceAccountName"] = args.gke_ksa

    cluster = KubeCluster(
        custom_cluster_spec=spec,
        namespace=args.gke_namespace,
        resource_timeout=600,
    )
    if args.gke_adapt:
        cluster.adapt(minimum=1, maximum=args.n_workers)
    client = Client(cluster)
    print(f"Dask dashboard link: {client.dashboard_link}")
    try:
        process_data(args.experiment_name, filters=args.filters, block_size=args.block_size, limit=args.limit, save_parquet=args.save_parquet, parquet_path=args.parquet_path, save_arrays=args.save_arrays, array_path=args.array_path, version=args.version, n_chunks=args.n_chunks, checkpoint_dir=args.checkpoint_dir, keep_checkpoints=args.keep_checkpoints)
    finally:
        # Teardown can 429 on a stressed control plane after a big run; swallow
        # so a successful compute isn't reported as a failure. If close() fails,
        # clean up manually with `kubectl -n {ns} delete daskcluster {name}`.
        try:
            client.close()
        except Exception as e:
            print(f'client.close() failed (non-fatal): {e}')
        try:
            cluster.close()
        except Exception as e:
            print(f'cluster.close() failed (non-fatal): {e}')
            print(f'Run: kubectl -n {args.gke_namespace} delete daskcluster {args.gke_cluster_name}')

def main(args):
    # Set up a local Dask cluster
    from dask.distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=args.n_workers, threads_per_worker=args.threads_per_worker)
    client = Client(cluster)
    print(f"Dask dashboard link: {client.dashboard_link}")
    process_data(args.experiment_name, filters=args.filters, block_size=args.block_size, limit=args.limit, save_parquet=args.save_parquet, parquet_path=args.parquet_path, save_arrays=args.save_arrays, array_path=args.array_path, version=args.version, n_chunks=args.n_chunks, checkpoint_dir=args.checkpoint_dir, keep_checkpoints=args.keep_checkpoints)
    client.close()
    cluster.close()


def main_no_cluster(args):
    """Run the compute locally without a distributed cluster.

    Uses dask's default (threaded) scheduler -- no ``dask.distributed``
    Client/LocalCluster, no dashboard, no extra processes. This is the
    lightweight path used by the pipeline API's ``/image_statistics`` endpoint,
    which runs inside the processor container where only ``dask`` + ``pyarrow``
    are installed (not ``distributed``).
    """
    process_data(args.experiment_name, filters=args.filters, block_size=args.block_size, limit=args.limit, save_parquet=args.save_parquet, parquet_path=args.parquet_path, save_arrays=args.save_arrays, array_path=args.array_path, version=args.version, n_chunks=args.n_chunks, checkpoint_dir=args.checkpoint_dir, keep_checkpoints=args.keep_checkpoints)

def _quiet_info_logs():
    """Silence the noisy INFO-level chatter emitted while running this pipeline.

    This file logs via print(), so the INFO spam comes from third-party
    libraries (chiefly dask.distributed, plus fsspec/gcsfs). Bump them to
    WARNING so only genuinely important messages get through.
    """
    for name in (
        "distributed",
        "distributed.worker",
        "distributed.scheduler",
        "distributed.nanny",
        "distributed.core",
        "distributed.comm",
        "distributed.utils_perf",
        "bokeh",
        "tornado",
        "fsspec",
        "gcsfs",
        "httpx",
        "httpcore",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


if __name__ == "__main__":
    _quiet_info_logs()
    ylm.db.connect()
    args = parse_args()
    if args.wait_on_slurm_job:
        slurm_utils.wait_on_job(args.wait_on_slurm_job)
    if args.test:
        test(args)
        exit(0)
    if args.slurm_cluster:
        main_slurm(args)
    elif args.gke_cluster:
        main_gke(args)
    elif args.no_cluster:
        # Local, no-distributed path: default the parquet output to a local file
        # under the image-statistics dir instead of the cloud measurements bucket.
        if args.save_parquet and args.parquet_path is None:
            stats_dir = config.image_statistics_dir()
            os.makedirs(stats_dir, exist_ok=True)
            fname = parquet_stored_data.experiment_parquet_filename(
                args.experiment_name, version=args.version
            )
            args.parquet_path = os.path.join(stats_dir, fname)
            print(f"Writing image-statistics parquet to {args.parquet_path}")
        main_no_cluster(args)
    else:
        main(args)

