import os
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import pyarrow.fs as pafs

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config as ylm_config

# GCS location where processed-measurement parquet files are stored, as
# ``gs://<bucket>/<MEASUREMENTS_PREFIX>/<exp>.parquet``.
MEASUREMENTS_PREFIX = "simple-features"

# Generic placeholder bucket. Replace with your own GCS bucket, or set the
# ``MEASUREMENTS_BUCKET`` key in config.json to override it at runtime.
MEASUREMENTS_BUCKET = "example-processed-measurements-bucket"


def measurements_bucket():
    """Bucket holding processed-measurement parquet files.

    Uses the ``MEASUREMENTS_BUCKET`` config key if set, otherwise the generic
    placeholder above (which is not a real bucket — set your own).
    """
    return ylm_config.CONFIG.get("MEASUREMENTS_BUCKET") or MEASUREMENTS_BUCKET


def experiment_parquet_filename(experiment_name, version=None):
    """Parquet filename for an experiment, optionally versioned.

    ``version=None`` -> ``<exp>.parquet`` (the default/primary file, unchanged
    single-version layout). A version label -> ``<exp>.<version>.parquet``.
    """
    if version is None:
        return f"{experiment_name}.parquet"
    return f"{experiment_name}.{version}.parquet"


def _version_from_filename(experiment_name, filename):
    """Inverse of :func:`experiment_parquet_filename`.

    Returns the version label for ``<exp>.<version>.parquet``, ``None`` for the
    default ``<exp>.parquet``, or ``False`` if ``filename`` doesn't belong to
    this experiment. Relies on experiment names containing no ``.`` (an
    assumption already baked into this module, e.g. ``basename.split('.')[0]``).
    """
    lead = f"{experiment_name}."
    if not filename.startswith(lead) or not filename.endswith(".parquet"):
        return False
    middle = filename[len(lead):-len(".parquet")]  # "" for the default file
    return middle or None


def bucket_parquet_uri(experiment_name, version=None, bucket=None, prefix=MEASUREMENTS_PREFIX):
    """gs:// URI of an experiment's parquet file in the measurements bucket.

    ``version=None`` returns the default/primary ``<prefix>/<exp>.parquet`` (the
    single-version layout, byte-for-byte unchanged). A version label returns the
    alternative ``<prefix>/<exp>.<version>.parquet`` in the same flat prefix.
    """
    filename = experiment_parquet_filename(experiment_name, version=version)
    return f"gs://{bucket or measurements_bucket()}/{prefix}/{filename}"


def list_experiment_versions(experiment_name, bucket=None, prefix=MEASUREMENTS_PREFIX):
    """Versions available for an experiment in the measurements bucket.

    Returns a list with the default/primary ``<exp>.parquet`` represented as
    ``None`` (first, if present) followed by any named versions sorted
    lexicographically, e.g. ``[None, "reprocessed", "v2"]``. Returns ``[]`` if
    nothing exists for the experiment.
    """
    dir_uri = f"gs://{bucket or measurements_bucket()}/{prefix}"
    fs, path = pafs.FileSystem.from_uri(dir_uri)
    selector = pafs.FileSelector(path, allow_not_found=True, recursive=False)
    found = [
        _version_from_filename(experiment_name, os.path.basename(info.path))
        for info in fs.get_file_info(selector)
    ]
    found = [v for v in found if v is not False]
    named = sorted(v for v in found if v is not None)
    return ([None] if None in found else []) + named

# The dask stats pipeline (`timelapse_img_statistics.process_data`) always stacks
# its statistics in this order along the trailing measurement axis. The names
# are therefore derived from the size of that axis rather than the filename,
# which lets us handle any output-file naming scheme (e.g. the default
# ``<exp>.mean.max.95.size.npy`` as well as ad-hoc names like ``<exp>.1325.npy``).
# Keep the 9-entry list in sync with
# ``timelapse_img_statistics.MEASUREMENT_NAMES`` (the pipeline stacks its stats in
# that exact order). Older 3/4-entry files predate the foci metrics.
_MEASUREMENT_NAMES_BY_COUNT = {
    3: ["mean", "max", "95"],
    4: ["mean", "max", "95", "size"],
    9: ["mean", "max", "95", "size",
        "std", "n_above_mean", "frac_above_2std", "skew", "median"],
}


def _measurement_names_for(num_m):
    """Return the ordered measurement names for a trailing axis of size ``num_m``."""
    try:
        return list(_MEASUREMENT_NAMES_BY_COUNT[num_m])
    except KeyError:
        raise ValueError(
            f"Don't know the measurement names for a measurement axis of size "
            f"{num_m}. Known sizes: {sorted(_MEASUREMENT_NAMES_BY_COUNT)}. "
            f"Pass measurement_names explicitly."
        )


def convert_arrays_to_parquet(
    data_array,
    catcher_ids,
    output_path=None,
    experiment_name=None,
    measurement_names=None,
):
    """
    Converts in-memory experiment arrays into a single Parquet file.

    data_array <np.ndarray> -- the (N, T, Z, C, M) measurement array produced by
        `timelapse_img_statistics`.
    catcher_ids <np.ndarray> -- the matching (N,) catcher-id array.
    output_path <str> -- full path to write the parquet to, either a local path
        or a ``gs://`` URI (pyarrow writes to either natively). Defaults to
        ``<experiment_name>.parquet`` in the current directory. Use
        :func:`bucket_parquet_uri` to build the default measurements-bucket path.
    experiment_name <str> -- name of the experiment (required; used for the DB
        channel lookup, the parquet metadata, and the default output path).
    measurement_names <list[str]> -- overrides the measurement names, which are
        otherwise derived from the size of the trailing axis of the data array.

    Returns the path to the written parquet file.
    """
    if experiment_name is None:
        raise ValueError("experiment_name is required when converting in-memory arrays.")

    print(f"Processing Experiment: {experiment_name}")

    # 1. Fetch Channel names from your database
    exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    im_chs = exp_config.get_img_names() # [(channel_id, channel_name), ...]
    im_chs = sorted(im_chs, key=lambda x: x[0]) # Sort by channel_id
    im_chs = [ch[1] for ch in im_chs] # Extract channel names
    print(f"Channels fetched: {im_chs}")

    if len(data_array) != len(catcher_ids):
        raise ValueError("Mismatch between number of catchers in data and ids files.")

    # Extract the shapes of the trailing dimensions
    num_t, num_z, num_c, num_m = data_array.shape[1:]

    # 2. Resolve measurement names from the array shape (or explicit override)
    if measurement_names is None:
        measurement_names = _measurement_names_for(num_m)
    elif len(measurement_names) != num_m:
        raise ValueError(
            f"measurement_names has {len(measurement_names)} entries but the data "
            f"array has {num_m} measurements."
        )
    print(f"Measurements: {measurement_names}")

    # Preserve the exact dtype so it can be reconstructed on read. The dask
    # pipeline emits float32; a hard-coded float64 read would corrupt the data.
    data_dtype = str(data_array.dtype)

    # 3. Flatten the data into rows
    print("Flattening arrays to binary...")
    rows = []
    for i in range(len(catcher_ids)):
        rows.append({
            "catcher_id": int(catcher_ids[i]),
            "measurement_bytes": data_array[i].tobytes(),
            "shape_t": num_t,
            "shape_z": num_z,
            "shape_c": num_c,
            "shape_m": num_m
        })

    df = pd.DataFrame(rows)

    # 4. Convert to PyArrow Table
    table = pa.Table.from_pandas(df)

    # 5. Embed Channels and Measurements as File-Level Metadata
    # Parquet metadata requires byte strings for keys and values
    custom_metadata = {
        b'experiment_name': experiment_name.encode('utf-8'),
        b'channel_names': json.dumps(im_chs).encode('utf-8'),
        b'measurement_names': json.dumps(measurement_names).encode('utf-8'),
        b'dtype': data_dtype.encode('utf-8'),
    }

    # Merge existing pandas metadata with our custom metadata
    existing_metadata = table.schema.metadata or {}
    merged_metadata = {**existing_metadata, **custom_metadata}
    table = table.replace_schema_metadata(merged_metadata)

    # 6. Save to Parquet. output_path may be a local path or a gs:// URI --
    # pyarrow writes to either natively; we only need to mkdir for local dirs.
    if output_path is None:
        output_path = f"{experiment_name}.parquet"
    out_dir = os.path.dirname(output_path)
    if out_dir and "://" not in str(output_path):
        os.makedirs(out_dir, exist_ok=True)

    pq.write_table(table, output_path, compression='snappy')
    print(f"Successfully wrote {len(catcher_ids)} rows to {output_path}")
    print("-" * 40)
    return output_path


def convert_experiment_to_parquet(
    data_file_path,
    ids_file_path,
    output_path=None,
    experiment_name=None,
    measurement_names=None,
):
    """
    Converts paired .npy experiment files into a single Parquet file.

    data_file_path <str> -- path to the (N, T, Z, C, M) measurement array saved
        by `timelapse_img_statistics`. Any filename works; the experiment name is
        taken from the leading token of the filename unless ``experiment_name``
        is given.
    ids_file_path <str> -- path to the matching (N,) catcher-id array.
    output_path <str> -- full path to write the parquet to (local or ``gs://``).
        Defaults to ``<experiment_name>.parquet`` in the current directory.
    experiment_name <str> -- overrides the name parsed from the data filename.
    measurement_names <list[str]> -- overrides the measurement names, which are
        otherwise derived from the size of the trailing axis of the data array.

    Returns the path to the written parquet file.
    """
    if experiment_name is None:
        # e.g. '20260701_RtgSwitchTest.1325.npy' -> '20260701_RtgSwitchTest'
        experiment_name = os.path.basename(data_file_path).split('.')[0]

    data_array = np.load(data_file_path) # Shape: (20485, 396, 1, 4, 4)
    catcher_ids = np.load(ids_file_path) # Shape: (20485,)

    return convert_arrays_to_parquet(
        data_array,
        catcher_ids,
        output_path=output_path,
        experiment_name=experiment_name,
        measurement_names=measurement_names,
    )


def _parse_buffer_to_array(row, dtype=np.float64):
    shape = (row['shape_t'], row['shape_z'], row['shape_c'], row['shape_m'])
    return np.frombuffer(row['measurement_bytes'], dtype=dtype).reshape(shape)

def read_parquet_experiment(parquet_file_path, catcher_id=None):
    """
    Read a measurement parquet file into a dataframe.

    parquet_file_path <str> -- a local path or a ``gs://`` URI. pyarrow
        resolves the filesystem from the URI, so GCS files are read directly
        with no local copy.
    catcher_id <int|list[int]|None> -- optionally restrict to these catchers.
    """
    dataset = ds.dataset(parquet_file_path, format="parquet")
    if isinstance(catcher_id, int):
        catcher_id = [catcher_id]
    table = dataset.to_table(
        filter=ds.field("catcher_id").isin(catcher_id) if catcher_id is not None else None
    )
    table = table.to_pandas()
    if table.empty:
        raise ValueError(f"No data found for catcher_id {catcher_id} in {parquet_file_path}")

    metadata = pq.read_metadata(parquet_file_path)
    custom_meta = metadata.metadata
    channels = json.loads(custom_meta[b'channel_names'].decode('utf-8'))
    measurements = json.loads(custom_meta[b'measurement_names'].decode('utf-8'))
    # Legacy files written before dtype was stored were float64.
    dtype = np.dtype(custom_meta.get(b'dtype', b'float64').decode('utf-8'))

    table['measurement_array'] = table.apply(
        lambda row: _parse_buffer_to_array(row, dtype=dtype), axis=1
    )
    table[['channels', 'measurements']] = pd.DataFrame([[channels, measurements]] * len(table), index=table.index)
    table = table.drop(columns=['measurement_bytes'])
    return table


# ---------------------------------------------------------------------------
# Google Cloud Storage helpers
#
# pyarrow resolves ``gs://`` URIs natively (reads and writes), so we just pass
# URIs around -- no google-cloud-storage client or explicit filesystem needed.
# ---------------------------------------------------------------------------

def parquet_exists_in_bucket(experiment_name, version=None, bucket=None, prefix=MEASUREMENTS_PREFIX):
    """Return True if the experiment's parquet exists in the measurements bucket.

    ``version=None`` checks the default ``<exp>.parquet``; a version label checks
    ``<exp>.<version>.parquet``.
    """
    uri = bucket_parquet_uri(experiment_name, version=version, bucket=bucket, prefix=prefix)
    fs, path = pafs.FileSystem.from_uri(uri)
    return fs.get_file_info(path).type != pafs.FileType.NotFound


# Note: there are no separate "upload"/"to_bucket" helpers -- pyarrow writes to
# ``gs://`` URIs natively, so callers just pass a bucket path (built with
# :func:`bucket_parquet_uri`) as ``output_path`` to ``convert_arrays_to_parquet``
# / ``convert_experiment_to_parquet``.

def explode_measurements_to_tabular(df):
    """
    Takes a dataframe with a nested 'measurement_array' (T, Z, C, M) 
    and explodes it into a tabular pandas DataFrame.
    """
    exploded_rows = []
    
    for _, row in df.iterrows():
        arr = row['measurement_array']
        channels = row['channels']
        measurements = row['measurements']
        catcher_id = row['catcher_id']
        
        # Get dimensions
        T, Z, C, M = arr.shape
        
        # Safety check to ensure metadata matches the array shape
        if len(channels) != C or len(measurements) != M:
            raise ValueError(f"Metadata length mismatch for catcher_id {catcher_id}. "
                             f"Channels: {len(channels)} vs {C}, "
                             f"Measurements: {len(measurements)} vs {M}")

        # The Magic Trick: Flatten the T, Z, and C dimensions into rows, 
        # but keep M (measurements) as distinct columns.
        # e.g., shape (396, 1, 4, 4) becomes a 2D matrix of shape (1584, 4)
        flat_arr = arr.reshape(-1, M)
        
        # Generate the coordinates (t, z, channel) for every row in our new 2D matrix
        index = pd.MultiIndex.from_product(
            [range(T), range(Z), channels],
            names=['t', 'z', 'channel']
        )
        
        # Create a dataframe for just this catcher
        catcher_df = pd.DataFrame(flat_arr, columns=measurements, index=index).reset_index()
        
        # Add the catcher_id as the very first column
        catcher_df.insert(0, 'catcher_id', catcher_id)
        
        exploded_rows.append(catcher_df)
        
    # Stitch all catchers together
    if not exploded_rows:
        return pd.DataFrame()
        
    return pd.concat(exploded_rows, ignore_index=True)

    
if __name__ == "__main__":
    import argparse
    import glob

    parser = argparse.ArgumentParser(
        description='Convert experiment .npy files to Parquet and optionally '
                    'upload them to the GCS measurements bucket.'
    )
    parser.add_argument('experiment_name', type=str,
                        help='Name of the experiment to convert (e.g., 20260408_heme_in_addbacks_fob1)')
    parser.add_argument('--data-dir', type=str,
                        default=ylm_config.CONFIG.get('PROCESSOR_PIPELINE_RESULTS_DIR'),
                        help='Base directory containing processed data '
                             '(default: PROCESSOR_PIPELINE_RESULTS_DIR from config.json)')
    parser.add_argument('--output', type=str, default=None,
                        help='Full path to write the parquet to (local path or '
                             'gs:// URI). Default: the measurements bucket path for '
                             'this experiment (gs://<bucket>/%s/<exp>.parquet, or '
                             '<exp>.<version>.parquet with --version). Bucket is the '
                             'MEASUREMENTS_BUCKET config key.' % MEASUREMENTS_PREFIX)
    parser.add_argument('--data-file', type=str, default=None,
                        help='Explicit path to the measurement .npy file. Use this for '
                             'files that do not follow the default naming, e.g. those in '
                             '~/Downloads like 20260701_RtgSwitchTest.1325.npy.')
    parser.add_argument('--ids-file', type=str, default=None,
                        help='Explicit path to the catcher-ids .npy file '
                             '(e.g. 20260701_RtgSwitchTest.1325.ids.npy).')
    parser.add_argument('--version', type=str, default=None,
                        help='Optional version label used to build the default '
                             '--output path. Omit for the default <exp>.parquet; '
                             'pass a label for <exp>.<version>.parquet. Ignored '
                             'when --output is given explicitly.')

    args = parser.parse_args()

    ylm.db.connect()

    exp_name = args.experiment_name
    data_dir = args.data_dir

    if args.data_file or args.ids_file:
        # Explicit paths provided (e.g. the ad-hoc-named files in ~/Downloads).
        assert args.data_file and args.ids_file, (
            "Provide both --data-file and --ids-file, or neither."
        )
        data_npy = args.data_file
        ids_npy = args.ids_file
    else:
        # Find the data_file and ids_file for the given experiment
        data_glob_pattern = os.path.join(data_dir, exp_name, f'{exp_name}.*mean*.npy')
        id_glob_pattern = os.path.join(data_dir, exp_name, f'{exp_name}.catcher_ids.npy')
        print(f"Looking for data files with pattern: {data_glob_pattern}")
        print(f"Looking for id files with pattern: {id_glob_pattern}")
        possible_data_npy = glob.glob(data_glob_pattern)
        possible_id_npy = glob.glob(id_glob_pattern)
        assert len(possible_id_npy) == 1, f"Expected exactly one ids file for {exp_name}, found {len(possible_id_npy)}"
        assert len(possible_data_npy) == 1, f"Expected exactly one data file for {exp_name}, found {len(possible_data_npy)}"

        data_npy = possible_data_npy[0]
        ids_npy = possible_id_npy[0]

    # Default to the measurements-bucket path (built with the optional version);
    # pyarrow writes to the gs:// URI directly, same as a local path.
    output_path = args.output or bucket_parquet_uri(exp_name, version=args.version)
    convert_experiment_to_parquet(
        data_npy, ids_npy, output_path=output_path, experiment_name=exp_name,
    )