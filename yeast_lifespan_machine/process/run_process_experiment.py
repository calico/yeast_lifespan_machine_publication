"""Run the catcher-patch processing pipeline for one experiment (local-only).

This reads raw images from a local directory, processes them, and (by default)
registers results in the local MySQL database via the Django ORM. There is no
cloud storage access in the public release.

Invoke via the pipeline API (``apis/pipeline_api.py``), or directly, e.g.::

    python -m yeast_lifespan_machine.process.run_process_experiment \\
        $EXPERIMENT \\
        --t_start 0 --t_end 10 --p_start 0 --p_end 1 \\
        --tif_dir ./data/tif --raw_dir ./data/raw

Offline mode needs no database — pass the experiment metadata directly and
outputs are written to disk only (no version/catcher registration)::

    python -m yeast_lifespan_machine.process.run_process_experiment \\
        $EXPERIMENT \\
        --t_start 0 --t_end 10 --p_start 0 --p_end 1 \\
        --tif_dir ./data/tif --jpg_dir ./data/jpg --raw_dir ./data/raw \\
        --offline --experiment_shape $P $Z $C $T --channel_names BF
"""

import argparse
import json
import os
import psutil
import time

import numpy as np
from multiprocessing import Pool
from multiprocessing import TimeoutError as MultiprocessingTimeoutError
import multiprocessing as mp

import django
from django.db import transaction

import logging

from yeast_lifespan_machine.process._logging import configure_logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import catchers_to_metadata
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.process import (
    wait_for_img,
    find_reference_img,
    find_catchers,
    find_drifts,
    create_patches,
    assemble_stacks,
    curate_data,
    register_and_upload,
)


configure_logging()

logger = logging.getLogger(__name__)

MIN_TO_WAIT = 5


def process_wrapper(args):
    (
        experiment_name,
        t,
        p,
        tif_dir,
        version_id,
        z_slice,
        im_slice,
        ref_t_idx,
        experiment_shape,
        channel_names,
        img_to_bool,
        raw_dir,
    ) = args
    process_position_timepoint(
        experiment_name,
        t,
        p,
        tif_dir,
        version_id,
        z_slice,
        im_slice,
        ref_t_idx,
        experiment_shape,
        channel_names,
        img_to_bool,
        raw_dir=raw_dir,
    )


def run_process_experiment(
    experiment_name,
    t_slice,
    p_slice,
    im_slice=None,
    z_slice=None,
    version_description="GCSv0.1_run1",
    ref_t_idx=20,
    tif_dir="",
    jpg_dir=None,
    raw_dir=None,
    num_workers=8,
    jpg_patch_size=256,
    offline=False,
    experiment_shape=None,
    channel_names=None,
    camera_rotation=None,
    img_to_bool=None,
):
    """Run the processing pipeline for a given experiment (local-only).

    Args:
        experiment_name (str): Name of the experiment to process
        t_slice (slice): Slice of timepoints to process
        p_slice (slice): Slice of positions to process
        im_slice (slice): Slice of images to include in the final stack
        z_slice (slice): Slice of z indexes to include in the final stack

        version_description (str): Description for this "version" of processing
        ref_t_idx (int): Timepoint to use as the reference image
        tif_dir (str): Directory for the assembled stack TIFs.
        jpg_dir (str): Directory for the per-catcher JPGs. Defaults to the
            ``PROCESSED_JPGS_DIR`` config value, else ``tif_dir``.
        raw_dir (str): Local directory holding the raw images. Defaults to the
            ``RAW_IMAGES_DIR`` config value.
        num_workers (int): Number of workers to use, if number of cpus is less than this, will use the number of cpus
        offline (bool): If True, do not touch the database. Experiment metadata
            must be supplied via ``experiment_shape``/``channel_names`` (and
            optionally ``camera_rotation``/``img_to_bool``), and results are
            written to disk only (no version/catcher registration).
        experiment_shape (tuple): (P, Z, C, T). Required when ``offline``.
        channel_names (list): Channel names in channel order (e.g. ["BF"]) or a
            list of ``(index, name)`` tuples. Required when ``offline``.
        camera_rotation (int): Camera rotation in degrees (default 0 offline).
        img_to_bool (np.ndarray): Optional (P, Z, C, T) bool array of which
            images exist; defaults to all-True (full acquisition) when offline.

    """
    ## arg checks
    assert isinstance(experiment_name, str), "experiment_name must be a string"
    assert isinstance(version_description, str), "version_desciption must be a string"
    assert isinstance(ref_t_idx, int), "ref_t_idx must be an integer"
    if not tif_dir:
        tif_dir = config.CONFIG.get("PROCESSED_TIFS_DIR")
    assert isinstance(tif_dir, str), "tif_dir must be a string"
    if im_slice is None:
        im_slice = slice(None, None, None)
    if z_slice is None:
        z_slice = slice(None, None, None)
    assert isinstance(t_slice, slice), "t_slice must be a slice"
    assert isinstance(p_slice, slice), "p_slice must be a slice"
    assert isinstance(im_slice, slice), "im_slice must be a slice"
    assert isinstance(z_slice, slice), "z_slice must be a slice"

    if raw_dir is None:
        raw_dir = config.CONFIG.get("RAW_IMAGES_DIR")
    if jpg_dir is None:
        jpg_dir = config.CONFIG.get("PROCESSED_JPGS_DIR") or tif_dir

    logger.info("Validated arguments")
    logger.info(f"Reading raw images from local directory: {raw_dir}")
    logger.info(f"Writing stack TIFs to {tif_dir}; JPGs to {jpg_dir}")
    start_time = time.time()

    if offline:
        # No database: metadata comes from the caller / CLI args.
        assert experiment_shape is not None, "offline mode requires experiment_shape"
        assert channel_names is not None, "offline mode requires channel_names"
        p, z, c, t = experiment_shape
        experiment_shape = (p, z, c, t)
        # Normalize ["BF", ...] -> [(0, "BF"), ...] (get_img_names() format).
        if channel_names and not isinstance(channel_names[0], (list, tuple)):
            channel_names = [(i, name) for i, name in enumerate(channel_names)]
        if img_to_bool is None:
            img_to_bool = np.ones((p, z, c, t), dtype=bool)
        if camera_rotation is None:
            camera_rotation = 0
        version_id = None
        logger.info("OFFLINE mode — no database; using metadata from arguments")
    else:
        ylm.db.connect()
        logger.info("Connected to the YLM database")
        p, z, c, t = get_experiment_shape(experiment_name)
        experiment_shape = (p, z, c, t)
        channel_names = get_channel_names(experiment_name)
        img_to_bool = get_img_to_bool(experiment_name)
        camera_rotation = get_img_rotation(experiment_name)
        ## Fail fast if channel-layout metadata (media/strain per channel) is
        ## missing: without it the run does all its work and only crashes at the
        ## final stack registration (ChannelLayout.DoesNotExist). The pipeline
        ## API guards this too, but check here for direct CLI/API launches.
        require_channel_layout(experiment_name)
    rot_k_required = -1 * camera_rotation // 90
    logger.info("Got experiment shape")

    timepoints_to_process = range(t)[t_slice]
    positions_to_process = range(p)[p_slice]

    logger.info(f"Count of timepoints to process: {len(timepoints_to_process)}")
    logger.info(f"Count of positions to process: {len(positions_to_process)}")

    ## The reference timepoint default (20) assumes a long acquisition. For
    ## shorter experiments t=20 is out of range and would select zero images,
    ## so clamp it to a timepoint that is actually being processed.
    if ref_t_idx not in timepoints_to_process:
        clamped = timepoints_to_process[min(ref_t_idx, len(timepoints_to_process) - 1)]
        logger.info(
            f"ref_t_idx {ref_t_idx} not in processed timepoints; "
            f"using timepoint {clamped} as the reference instead."
        )
        ref_t_idx = clamped

    logger.info(f"Will wait up to {MIN_TO_WAIT} minutes for images to become available")
    wait_for_img.wait_on_images(
        experiment_name,
        t_idx=t_slice,
        pos_idx=p_slice,
        im_idx=im_slice,
        z_idx=z_slice,
        img_to_bool=img_to_bool,
        channel_names=channel_names,
        raw_dir=raw_dir,
        time_to_wait_seconds=MIN_TO_WAIT * 60,
    )

    ## Register the processing version (skipped offline)
    if not offline:
        version_id = register_processor_version(
            experiment_name, version_description, t_slice, im_slice, z_slice, ref_t_idx
        )
        logger.info(f"Registered processing version {version_id}")

    ## Loop through all of the positions and find the reference image
    ## and the catcher locations.
    for pos in positions_to_process:
        find_reference_and_catchers(
            experiment_name,
            pos,
            ref_t_idx,
            experiment_shape=experiment_shape,
            channel_names=channel_names,
            img_to_bool=img_to_bool,
            camera_rotation=camera_rotation,
            raw_dir=raw_dir,
        )

    logger.info("Found reference and catchers")
    ## Loop through all the timepoints and positions and:
    ## 1. Find the drifts
    ## 2. Create a tif (patch) around the catcher locations after adjust img for drift
    num_workers = min(num_workers, psutil.cpu_count())
    logger.info(f"Using {num_workers} workers to process timepoints and positions")
    TIMEOUT = 60 * 5
    with Pool(num_workers) as pool:
        it = [
            (
                experiment_name,
                t,
                p,
                tif_dir,
                version_id,
                z_slice,
                im_slice,
                ref_t_idx,
                experiment_shape,
                channel_names,
                img_to_bool,
                raw_dir,
            )
            for t in timepoints_to_process
            for p in positions_to_process
        ]
        results_iterator = pool.imap_unordered(process_wrapper, it, chunksize=1)
        while True:
            try:
                results_iterator.next(TIMEOUT)
            except StopIteration:
                logger.info("Finished processing all timepoints and positions")
                break
            except MultiprocessingTimeoutError as e:
                pool.terminate()
                raise TimeoutError(
                    f"Processing timepoint and position timed out! "
                    f"No results were available within {TIMEOUT} seconds."
                ) from e
    logger.info("Done with drifts and catcher patches")
    start_time = refresh_connection_after_seconds(start_time)
    ## Loop through all the positions and:
    ## 1. Assemble the stacks
    ## 2. Curate the data
    ## 3. Register the stacks
    for p in positions_to_process:
        assemble_register_and_upload_stacks(
            experiment_name,
            tif_dir,
            version_id,
            p,
            t_slice,
            z_slice,
            im_slice,
            num_workers,
            experiment_shape,
            channel_names,
            img_to_bool,
            raw_dir=raw_dir,
            jpg_dir=jpg_dir,
            rot_k_required=rot_k_required,
            jpg_patch_size=jpg_patch_size,
            offline=offline,
        )
        start_time = refresh_connection_after_seconds(start_time)

    logger.info("Done with assembling and registering stacks")


def register_processor_version(
    experiment_name, version_description, t_slice, im_slice, z_slice, ref_t_idx
):
    ## Create a new processing "version" and register it with the sql database
    try:
        version, created = ylm.db.models.CatcherProcessingVersion.objects.get_or_create(
            experiment=ylm.db.models.ExperimentConfig.objects.get(name=experiment_name),
            description=version_description,
            arguments=json.dumps(
                {
                    "t_idxs": f"{t_slice.start}:{t_slice.stop}:{t_slice.step}",
                    ## Positions are not used in the version arguments
                    "im_idxs": f"{im_slice.start}:{im_slice.stop}:{im_slice.step}",
                    "z_idxs": f"{z_slice.start}:{z_slice.stop}:{z_slice.step}",
                    "ref_t_idx": ref_t_idx,
                }
            ),
        )
        if created:
            version.save()
        version_id = version.id
    except django.db.utils.IntegrityError:
        raise ValueError(
            "Error creating version! This is likely due to a version, "
            "with different arguments for how to process, but with the same "
            "description already existing in the database. Please change the"
            "version description to something unique."
        )
    return version_id


def require_channel_layout(experiment_name):
    """Raise ValueError if the experiment has no channel-layout metadata.

    ``register_stack_with_sql_database`` looks up a ``ChannelLayout`` for each
    channel, so processing cannot complete without it. The layout is entered on
    the setup page (creates a ``DeviceLayout`` + ``ChannelLayout`` rows).
    """
    has_layout = ylm.db.models.ChannelLayout.objects.filter(
        device_layout__experiment__name=experiment_name
    ).exists()
    if not has_layout:
        raise ValueError(
            f"No channel-layout metadata for experiment {experiment_name!r}. "
            "Enter the media/strain layout on the setup page before processing."
        )


def get_experiment_shape(experiment_name):
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    p, z, c, t = exp.get_img_to_bool().shape
    return p, z, c, t


def get_channel_names(experiment_name):
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    return exp.get_img_names()


def get_img_to_bool(experiment_name):
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    return exp.get_img_to_bool()


def get_img_rotation(experiment_name):
    """Return the camera rotation (in degrees) for the experiment's scope."""
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    return exp.scope.camera_rotation


def manage_db_connections():
    """Close old connections to the database and refresh the auth token."""
    if hasattr(ylm.db, "models"):
        ylm.db.models.db.close_old_connections()


def refresh_connection_after_seconds(start_time):
    """Refresh the connection to the database if it has been open for too long."""
    manage_db_connections()
    ## If 10 minutes have passed, refresh the connection
    elapsed_time = time.time() - start_time
    if elapsed_time >= 600:  # 10 minutes in seconds
        logger.info("Refreshing the connection to the database")
        return time.time()
    else:
        return start_time


def process_position_timepoint(
    experiment_name,
    t,
    p,
    tif_dir,
    version_id,
    z_slice,
    im_slice,
    ref_t_idx,
    experiment_shape=None,
    channel_names=None,
    img_to_bool=None,
    raw_dir=None,
):
    with open(f"{experiment_name}.{p}.reference.json", "r") as f:
        drift_input = json.load(f)
    drift_output = find_drifts.calculate_drifts_from_reference(
        experiment_name=experiment_name,
        ref_idxs=drift_input,
        pos_idx=p,
        t_idx=t,
        im_idx=0,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        raw_dir=raw_dir,
    )
    with open(f"{experiment_name}.{p}.{t}.drift.json", "w") as f:
        f.write(json.dumps(drift_output, indent=2))
    logger.info(f"Finished finding drifts p{p}t{t}")
    with open(f"{experiment_name}.{p}.catcher.json", "r") as f:
        catcher_locs = json.load(f)["catcher_locs"]
    create_patches_output = create_patches.create_catcher_patches(
        experiment_name=experiment_name,
        pos_idx=p,
        t_idx=t,
        z_idx=z_slice,
        im_idx=im_slice,
        drift_y=drift_output["drift_y"],
        drift_x=drift_output["drift_x"],
        catcher_locs=catcher_locs,
        tif_dir=tif_dir,
        version=version_id,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        raw_dir=raw_dir,
    )
    with open(f"{experiment_name}.{p}.{t}.created_catchers.json", "w") as f:
        f.write(json.dumps(create_patches_output, indent=2))
    logger.info(f"Finished creating patches p{p}t{t}")
    ## NB: the internal pipeline deleted the raw images here (they were
    ## re-fetchable from cloud storage). In the local-only public release the
    ## raw directory is the user's only copy, so we never delete it.


def find_reference_and_catchers(
    experiment_name,
    pos,
    ref_t_idx,
    experiment_shape=None,
    channel_names=None,
    img_to_bool=None,
    camera_rotation=None,
    raw_dir=None,
):
    logger.info(f"Finding Reference Image for Position {pos}")
    ref_output = find_reference_img.find_reference_img(
        experiment_name,
        pos,
        t_idx=ref_t_idx,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        raw_dir=raw_dir,
    )
    with open(f"{experiment_name}.{pos}.reference.json", "w") as f:
        f.write(json.dumps(ref_output, indent=2))
    logger.info(f"Finished finding reference image for Position {pos}")
    logger.info(f"Finding catcher locations for Position {pos}")
    find_catcher_ouput = find_catchers.find_catchers(
        experiment_name=experiment_name,
        pos_idx=ref_output["pos_idx"],
        t_idx=ref_output["t_idx"],
        z_idx=ref_output["z_idx"],
        im_idx=ref_output["im_idx"],
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        camera_rotation=camera_rotation,
        raw_dir=raw_dir,
    )
    with open(f"{experiment_name}.{pos}.catcher.json", "w") as f:
        f.write(json.dumps(find_catcher_ouput, indent=2))
    logger.info(f"Finished finding reference and catchers for Position {pos}")


def assemble_register_and_upload_stacks(
    experiment_name,
    tif_dir,
    version_id,
    p,
    t_slice,
    z_slice,
    im_slice,
    num_workers,
    experiment_shape=None,
    channel_names=None,
    img_to_bool=None,
    raw_dir=None,
    jpg_dir=None,
    rot_k_required=None,
    jpg_patch_size=256,
    offline=False,
):
    logger.info(f"Creating catcher stacks for Position {p}")
    if not offline:
        manage_db_connections()
    with open(f"{experiment_name}.{p}.catcher.json", "r") as f:
        catcher_locs = json.load(f)["catcher_locs"]
    stacked_catchers_output = assemble_stacks.stack_catchers(
        experiment_name=experiment_name,
        catcher_locs=catcher_locs,
        tif_dir=tif_dir,
        pos_idx=p,
        t_idx=t_slice,
        z_idx=z_slice,
        im_idx=im_slice,
        version=version_id,
        num_workers=num_workers,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        raw_dir=raw_dir,
        jpg_dir=jpg_dir,
        rot_k_required=rot_k_required,
        jpg_patch_size=jpg_patch_size,
    )
    with open(f"{experiment_name}.{p}.assembled_stacks.json", "w") as f:
        f.write(json.dumps(stacked_catchers_output, indent=2))
    logger.info(f"Finished creating catcher stacks for Position {p}")
    logger.info(f"Curating processing data for Position {p}")
    with open(f"{experiment_name}.{p}.reference.json", "r") as f:
        ref_idxs = json.load(f)
    curate_data_output = curate_data.curate_data(
        experiment_name=experiment_name,
        pos_idx=p,
        catcher_locs=catcher_locs,
        ref_idxs=ref_idxs,
        t_idx=t_slice,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        raw_dir=raw_dir,
    )
    with open(f"{experiment_name}.{p}.curated_data.json", "w") as f:
        f.write(json.dumps(curate_data_output, indent=2))
    logger.info(f"Finished curating processing data for Position {p}")

    if offline:
        # No database: the catcher .tif/.jpg + JSON artifacts are already on
        # disk. Skip version/catcher registration and metadata collection.
        logger.info(f"OFFLINE mode — skipping DB registration for Position {p}")
        logger.info(f"Done with Position {p}")
        return

    ## Then register the data
    manage_db_connections()
    if version_id is not None:
        logger.info("Registering processing data")
        v = ylm.db.models.CatcherProcessingVersion.objects.get(id=version_id)
        cpd = register_and_upload.register_processing_data(curate_data_output, v)
        logger.info("Finished registering processing data")
    else:
        logger.info("Skipping registering processing data")
        v, cpd = None, None
    ## Then register stacks with sql database
    logger.info("Registering stacks with sql database")
    manage_db_connections()
    registered_info = []
    with transaction.atomic():
        for stack_info in stacked_catchers_output:
            ## We could probably still improve this with bulk_create...
            info = register_and_upload.register_stack_with_sql_database(
                stack_info, version=v, data=cpd
            )
            registered_info.append(info)
    with open(f"{experiment_name}.{p}.registered_stacks.json", "w") as f:
        f.write(json.dumps(registered_info, indent=2))
    logger.info("Finished registering stacks with sql database")
    logger.info("Collecting metadata")
    metadata = catchers_to_metadata.get_metadata_for_catchers(registered_info)
    # write out the metadata to a json file for each catcher (local only)
    for catcher in metadata:
        catcher_json = f"{catcher['name']}.json"
        json_path = os.path.join(tif_dir, experiment_name, catcher_json)
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        catcher.update(metadata_path=json_path)
        with open(json_path, "w") as f:
            f.write(json.dumps(catcher, indent=2))
    logger.info(f"Finished collecting metadata for Position {p}")
    logger.info(f"Done with Position {p}")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment_name", type=str, help="Name of the experiment to process"
    )

    parser.add_argument(
        "--t_start", type=int, help="First timepoint to process", default=None
    )
    parser.add_argument(
        "--t_end", type=int, help="Last timepoint to process", default=None
    )
    parser.add_argument("--t_step", type=int, help="Timepoint step", default=None)

    parser.add_argument(
        "--p_start", type=int, help="First position to process", default=None
    )
    parser.add_argument(
        "--p_end", type=int, help="Last position to process", default=None
    )
    parser.add_argument("--p_step", type=int, help="Position step", default=None)

    parser.add_argument(
        "--im_start", type=int, help="First image to process", default=None
    )
    parser.add_argument(
        "--im_end", type=int, help="Last image to process", default=None
    )
    parser.add_argument("--im_step", type=int, help="Image step", default=None)

    parser.add_argument(
        "--z_start", type=int, help="First z index to process", default=None
    )
    parser.add_argument(
        "--z_end", type=int, help="Last z index to process", default=None
    )
    parser.add_argument("--z_step", type=int, help="Z index step", default=None)

    parser.add_argument("--tif_dir", type=str, help="Directory to save the stack tif files")
    parser.add_argument(
        "--jpg_dir",
        type=str,
        default=None,
        help="Directory to save the per-catcher jpg files "
        "(defaults to the PROCESSED_JPGS_DIR config value, else --tif_dir)",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Local directory holding the raw images "
        "(defaults to the RAW_IMAGES_DIR config value)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=24, help="Number of workers to use"
    )

    parser.add_argument(
        "--version_description",
        "-v",
        type=str,
        help="Version description",
        default="GCSv0.1_run1",
    )

    # ── Offline mode (no database) ──────────────────────────────────────
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without any database access: supply experiment metadata via "
        "--experiment_shape/--channel_names and write outputs to disk only "
        "(no version/catcher registration).",
    )
    parser.add_argument(
        "--experiment_shape",
        type=int,
        nargs=4,
        metavar=("P", "Z", "C", "T"),
        default=None,
        help="[offline] Experiment shape as 4 ints: positions z channels timepoints.",
    )
    parser.add_argument(
        "--channel_names",
        type=str,
        nargs="+",
        default=None,
        help="[offline] Channel names in channel order, e.g. --channel_names BF.",
    )
    parser.add_argument(
        "--camera_rotation",
        type=int,
        default=0,
        help="[offline] Camera rotation in degrees (default 0).",
    )
    parser.add_argument(
        "--img_to_bool",
        type=str,
        default=None,
        help="[offline] Optional path to a saved (P,Z,C,T) boolean .npy/.npz of "
        "which images exist; defaults to all-True (full acquisition).",
    )

    args = parser.parse_args()

    if args.offline and (args.experiment_shape is None or args.channel_names is None):
        parser.error(
            "--offline requires --experiment_shape P Z C T and --channel_names"
        )
    offline_img_to_bool = None
    if args.img_to_bool is not None:
        _loaded = np.load(args.img_to_bool)
        # Support both .npy (ndarray) and .npz (take the first stored array).
        offline_img_to_bool = (
            _loaded[_loaded.files[0]] if hasattr(_loaded, "files") else _loaded
        ).astype(bool)

    experiment_name = args.experiment_name
    t_start = args.t_start
    t_end = args.t_end
    t_step = args.t_step
    p_start = args.p_start
    p_end = args.p_end
    im_start = args.im_start
    im_end = args.im_end
    z_start = args.z_start
    z_end = args.z_end
    tif_dir = args.tif_dir
    jpg_dir = args.jpg_dir
    raw_dir = args.raw_dir
    num_workers = args.num_workers

    logger.info("Arguments passed in --")
    logger.info(f"experiment_name: {experiment_name}")
    logger.info(f"t_start: {t_start}")
    logger.info(f"t_end: {t_end}")
    logger.info(f"t_step: {t_step}")
    logger.info(f"p_start: {p_start}")
    logger.info(f"p_end: {p_end}")
    logger.info(f"im_start: {im_start}")
    logger.info(f"im_end: {im_end}")
    logger.info(f"z_start: {z_start}")
    logger.info(f"z_end: {z_end}")
    logger.info(f"tif_dir: {tif_dir}")
    logger.info(f"jpg_dir: {jpg_dir}")
    logger.info(f"raw_dir: {raw_dir}")
    logger.info(f"num_workers: {num_workers}")

    ## Convert to half-open intervals
    if args.t_end is not None:
        args.t_end = args.t_end + 1
    if args.p_end is not None:
        args.p_end = args.p_end + 1
    if args.im_end is not None:
        args.im_end = args.im_end + 1
    if args.z_end is not None:
        args.z_end = args.z_end + 1
    t_slice = slice(args.t_start, args.t_end, args.t_step)
    p_slice = slice(args.p_start, args.p_end, args.p_step)
    im_slice = slice(args.im_start, args.im_end, args.im_step)
    z_slice = slice(args.z_start, args.z_end, args.z_step)

    run_process_experiment(
        args.experiment_name,
        t_slice,
        p_slice,
        im_slice=im_slice,
        z_slice=z_slice,
        tif_dir=args.tif_dir,
        jpg_dir=args.jpg_dir,
        raw_dir=args.raw_dir,
        version_description=args.version_description,
        num_workers=num_workers,
        offline=args.offline,
        experiment_shape=tuple(args.experiment_shape) if args.experiment_shape else None,
        channel_names=args.channel_names,
        camera_rotation=args.camera_rotation,
        img_to_bool=offline_img_to_bool,
    )

    logger.info("Done processing w/ arguments:")
    logger.info(f"  experiment_name: {experiment_name}")
    logger.info(f"  t_start: {t_start}")
    logger.info(f"  t_end: {t_end}")
    logger.info(f"  t_step: {t_step}")
    logger.info(f"  p_start: {p_start}")
    logger.info(f"  p_end: {p_end}")
    logger.info(f"  im_start: {im_start}")
    logger.info(f"  im_end: {im_end}")
    logger.info(f"  z_start: {z_start}")
    logger.info(f"  z_end: {z_end}")
    logger.info(f"  tif_dir: {tif_dir}")
    logger.info(f"  jpg_dir: {jpg_dir}")
    logger.info(f"  raw_dir: {raw_dir}")
    logger.info(f"  num_workers: {num_workers}")
    logger.info("Exiting...")
