import argparse
import os
import json
import subprocess
import time
from datetime import datetime, timezone
from subprocess import CalledProcessError

from yeast_lifespan_machine.processor_cv.script import local_jpgs
from yeast_lifespan_machine.utils import config

# Model weights ship separately (not in git / not baked into the image); they
# live under data/cv_weights, which is the host-mounted ./data volume, so the
# pipeline-api container sees them via the mount. Fetch them with
# bin/fetch_artifacts.py (from the Zenodo record). Override the directory with
# YLM_CV_WEIGHTS_DIR or individual files with the --*_weight CLI args.
RESOURCES_DIR = config.cv_weights_dir()
# Default weight filenames expected under resources/. Override any of them with
# the corresponding --*_weight CLI argument.
DEFAULT_WEIGHT_FILENAMES = {
    "cnt": "cnt.pth",
    "dw0": "dw0.pth",
    "dw1": "dw1.pth",
    "seg": "seg.pth",
    "mod": "mod.pth",
}

# Demo mode processes at most this many catchers (see --demo) so the CPU-bound
# CV step finishes quickly during a demonstration.
DEMO_CATCHER_LIMIT = 10

# Package-relative model-definition module paths. The inference subprocesses turn
# these into importable modules via ``path.replace("/", ".")[:-3]``, so they must
# be slash-paths under the package root (on PYTHONPATH), not absolute paths.
_MODEL_DIR = "yeast_lifespan_machine/processor_cv/model"
DEFAULT_MODEL_DEFS = {
    "cnt": f"{_MODEL_DIR}/model570.py",
    "dw0": f"{_MODEL_DIR}/model427_3.py",
    "dw1": f"{_MODEL_DIR}/model435_1.py",
    "mod": f"{_MODEL_DIR}/death_mode_model06.py",
    "seg": f"{_MODEL_DIR}/seg_model03_aug.py",
}


def _resolve_weight(cli_value, key):
    """Return an existing local weight path for ``key``.

    Uses the CLI-provided path if given, otherwise the default under
    ``data/cv_weights`` (see ``config.cv_weights_dir``). Raises a clear error if
    the file is absent (weights are fetched separately via bin/fetch_artifacts.py).
    """
    path = cli_value or os.path.join(RESOURCES_DIR, DEFAULT_WEIGHT_FILENAMES[key])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model weights for '{key}' not found at {path}. Fetch the weights "
            f"with `python bin/fetch_artifacts.py` (downloads them into "
            f"{RESOURCES_DIR}), set YLM_CV_WEIGHTS_DIR, or pass an explicit "
            f"--{key}_weight path."
        )
    return path


def _phase(msg: str) -> None:
    """Emit a timestamped phase marker. flush=True is critical — Cloud
    Batch SIGKILLs workers on timeout, and unflushed Python stdout is
    lost on signal. With flush=True every marker survives to Cloud
    Logging immediately, so we can pin down which phase hung."""
    now = datetime.now(timezone.utc).isoformat()
    print(f"[phase {now}] {msg}", flush=True)


# Hardcoded values
nTTA = 3
chunk_id = 0

map_to_condition = False
death_thr = 0.2
washout_thr = 0.2
min_peak_dist = 20
olap_thr = 15
restart_thr = 50


def run_command(command):
    """
    Run a shell command and handle errors appropriately.

    Args:
        command (str): The command to run

    Raises:
        CalledProcessError: If the command fails
    """
    try:
        # capture_output=True captures both stdout and stderr
        # text=True returns strings instead of bytes
        # check=True will raise CalledProcessError if return code != 0
        result = subprocess.run(
            command, shell=False, capture_output=True, text=True, check=True
        )

        # If we get here, command succeeded (return code 0)
        return result.stdout

    except CalledProcessError as e:
        # e.stderr contains the error output
        # e.returncode contains the return code
        raise CalledProcessError(
            returncode=e.returncode, cmd=e.cmd, output=e.stdout, stderr=e.stderr
        ) from None  # Suppress context for cleaner traceback


def print_command_output(command_name, output):
    """Print the output of a command with a prefix."""
    for line in output.splitlines():
        print(f"{command_name}: {line}")


def run_cv_pipeline(args):
    _phase("entered run_cv_pipeline")
    out_dir = args.out_dir
    mod_dir = args.mod_dir
    seg_dir = args.seg_dir
    resfile = args.resfile

    img_dir = args.img_dir
    if args.offline:
        # No database: run inference over the JPGs already present in img_dir.
        _phase("OFFLINE mode — using JPGs already in img_dir")
        ret_paths = sorted(
            os.path.join(img_dir, f)
            for f in os.listdir(img_dir)
            if f.lower().endswith(".jpg")
        )
        if not ret_paths:
            raise FileNotFoundError(f"No .jpg files found in --img_dir {img_dir!r}")
        _phase(f"found {len(ret_paths)} JPGs in {img_dir}")
        if args.demo and len(ret_paths) > DEMO_CATCHER_LIMIT:
            _phase(f"DEMO mode: limiting to the first {DEMO_CATCHER_LIMIT} of "
                   f"{len(ret_paths)} JPGs for a faster demonstration (the rest are "
                   "skipped; not for real analysis).")
            ret_paths = ret_paths[:DEMO_CATCHER_LIMIT]
    else:
        catcher_ids = json.loads(args.test_list)
        assert isinstance(catcher_ids, list), "catcher_ids must be a list"
        ## coerce to integers
        catcher_ids = [int(i) for i in catcher_ids]
        if args.demo and len(catcher_ids) > DEMO_CATCHER_LIMIT:
            _phase(f"DEMO mode: limiting to the first {DEMO_CATCHER_LIMIT} of "
                   f"{len(catcher_ids)} catchers for a faster demonstration (the "
                   "rest are skipped; not for real analysis).")
            catcher_ids = catcher_ids[:DEMO_CATCHER_LIMIT]
        _phase(f"about to resolve {len(catcher_ids)} JPGs from the local database")
        t0 = time.time()
        ret_paths = local_jpgs.resolve_jpgs_from_db(catcher_ids, img_dir, verbose=True)
        _phase(
            f"JPG resolution done in {time.time() - t0:.1f}s ({len(ret_paths)} files)"
        )
        assert len(ret_paths) == len(catcher_ids), (
            f"Number of downloaded files ({len(ret_paths)}) "
            f"does not match number of catcher_ids ({len(catcher_ids)})"
        )
    with open("list_of_jpgs.txt", "w") as f:
        f.writelines([f"{os.path.basename(p)}\n" for p in ret_paths])
    test_list = "list_of_jpgs.txt"

    cnt_model_def = args.cnt_model_def
    dw0_model_def = args.dw0_model_def
    dw1_model_def = args.dw1_model_def
    mod_model_def = args.mod_model_def
    seg_model_def = args.seg_model_def

    # Resolve model weights locally (from resources/ or explicit --*_weight args).
    cnt_weight = _resolve_weight(args.cnt_weight, "cnt")
    dw0_weight = _resolve_weight(args.dw0_weight, "dw0")
    dw1_weight = _resolve_weight(args.dw1_weight, "dw1")
    mod_weight = _resolve_weight(args.mod_weight, "mod")
    seg_weight = _resolve_weight(args.seg_weight, "seg")

    print("Weights to use:")
    print(f"  -cnt_weight: {cnt_weight}")
    print(f"  -dw0_weight: {dw0_weight}")
    print(f"  -dw1_weight: {dw1_weight}")
    print(f"  -mod_weight: {mod_weight}")
    print(f"  -seg_weight: {seg_weight}")

    experiment_name = args.experiment_name

    cv_model_version = args.cv_model_version
    mode_of_death_model_version = args.mode_of_death_model_version
    segmentation_model_version = args.segmentation_model_version

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mod_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    count_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.dotest_n2n3",
        "-model_id",
        "0",
        "-chunk_id",
        str(chunk_id),
        "-num_chunk",
        "1",
        "-raw_out",
        f"{out_dir}/cnt.pkl",
        "-nTTA",
        str(nTTA),
        "-model",
        f'[["{cnt_model_def}", "{cnt_weight}"]]',
        "-data_dir",
        img_dir,
        "-batch_size",
        "1",
        "-test_list",
        test_list,
        "-version",
        "v2",
        "-out_dim",
        "1",
        "-num_input_channel",
        "1",
    ]

    dw0_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.dotest_n2n3",
        "-model_id",
        "0",
        "-chunk_id",
        str(chunk_id),
        "-num_chunk",
        "1",
        "-raw_out",
        f"{out_dir}/dw_{chunk_id}_0.pkl",
        "-nTTA",
        str(nTTA),
        "-model",
        f'[["{dw0_model_def}", "{dw0_weight}"], ["{dw1_model_def}", "{dw1_weight}"]]',
        "-data_dir",
        img_dir,
        "-batch_size",
        "1",
        "-test_list",
        test_list,
        "-version",
        "v2",
        "-num_input_channel",
        "1",
        "-out_dim",
        "3",
    ]

    dw1_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.dotest_n2n3",
        "-model_id",
        "1",
        "-chunk_id",
        str(chunk_id),
        "-num_chunk",
        "1",
        "-raw_out",
        f"{out_dir}/dw_{chunk_id}_1.pkl",
        "-nTTA",
        str(nTTA),
        "-model",
        f'[["{dw0_model_def}", "{dw0_weight}"], ["{dw1_model_def}", "{dw1_weight}"]]',
        "-data_dir",
        img_dir,
        "-batch_size",
        "1",
        "-test_list",
        test_list,
        "-version",
        "v2",
        "-num_input_channel",
        "1",
        "-out_dim",
        "3",
    ]

    merge_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.merge3",
        "-result_dir",
        out_dir,
        "-cnt_file",
        f"{out_dir}/bud_cnt.hdf5",
        "-map_to_condition",
        str(map_to_condition),
        "-out_file",
        resfile,
        "-death_thr",
        str(death_thr),
        "-washout_thr",
        str(washout_thr),
        "-min_peak_dist",
        str(min_peak_dist),
        "-olap_thr",
        str(olap_thr),
        "-restart_thr",
        str(restart_thr),
    ]

    death_mode_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.death_mode_predict",
        "-model_id",
        "0",
        "-out_dir",
        mod_dir,
        "-model",
        f'[["{mod_model_def}", "{mod_weight}"]]',
        "-chunk_id",
        str(chunk_id),
        "-num_chunk",
        "1",
        "-data_dir",
        img_dir,
        "-test_list",
        resfile,
        "-out_prefix",
        "death_mode_prediction",
        "-offset",
        "25",
        "-n_input_channel",
        "1",
        "-batch_size",
        "8",
    ]

    segment_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.seg_mthr_tc3",
        "-model_id",
        "0",
        "-chunk_id",
        str(chunk_id),
        "-num_chunk",
        "1",
        "-out_dir",
        seg_dir,
        "-model",
        f'[["{seg_model_def}", "{seg_weight}"]]',
        "-data_dir",
        img_dir,
        "-test_list",
        test_list,
    ]

    register_command = [
        "python",
        "-m",
        "yeast_lifespan_machine.processor_cv.script.register_results_with_database",
        "-experiment_name",
        experiment_name,
        "-cv_model_version",
        cv_model_version,
        "-mode_of_death_model_version",
        mode_of_death_model_version,
        "-segmentation_model_version",
        segmentation_model_version,
        "-path_to_results_csv",
        resfile,
        "-path_to_mod_results_csv",
        f"{mod_dir}/death_mode_prediction.csv",
        "-predictions_dir",
        f"{out_dir}",
    ]
    _phase("starting CV pipeline subprocesses")
    print("Starting CV pipeline...")

    # Phase-bracket each subprocess so the surviving Cloud Batch log
    # shows exactly which step hangs when a task is SIGKILL'd by the
    # max_run_duration timeout. subprocess.run(capture_output=True)
    # buffers child stdout until the child exits, so we use parent-side
    # _phase() prints (flush=True) to mark entry/exit of each step.
    pipeline_steps = [
        ("Count", count_command),
        ("DW0", dw0_command),
        ("DW1", dw1_command),
        ("Merge", merge_command),
        ("Death mode", death_mode_command),
        ("Segment", segment_command),
    ]
    # The Register step writes predictions/segmentations to the database; skip it
    # in offline mode (results remain on disk in out_dir/mod_dir/seg_dir/resfile).
    if not args.offline:
        pipeline_steps.append(("Register", register_command))
    else:
        _phase("OFFLINE mode — skipping DB registration (Register step)")
    for label, command in pipeline_steps:
        _phase(f"about to start {label} subprocess")
        t0 = time.time()
        try:
            printed_out = run_command(command)
            _phase(f"{label} subprocess done in {time.time() - t0:.1f}s")
            print(f"{label} command completed successfully.")
            print_command_output(f"{label} Command Output", printed_out)
        except CalledProcessError as e:
            _phase(
                f"{label} subprocess FAILED after {time.time() - t0:.1f}s "
                f"with code {e.returncode}"
            )
            print(f"{label} command failed with code {e.returncode}")
            print_command_output(f"{label} Command Output", e.stdout)
            print(f"Error output: {e.stderr}")
            raise

    _phase("run_cv_pipeline complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CV Pipeline")
    parser.add_argument("--out_dir", help="Output directory")
    parser.add_argument("--mod_dir", help="Mode of death output directory")
    parser.add_argument("--seg_dir", help="Segmentation output directory")
    parser.add_argument("--resfile", help="Result file")

    parser.add_argument("--test_list", help="Test list file")
    parser.add_argument("--img_dir", help="Image directory")

    parser.add_argument("--cnt_weight", help="Count model weight file")
    parser.add_argument("--dw0_weight", help="DW0 model weight file")
    parser.add_argument("--dw1_weight", help="DW1 model weight file")
    parser.add_argument("--mod_weight", help="Mode of death model weight file")
    parser.add_argument("--seg_weight", help="Segmentation model weight file")

    parser.add_argument(
        "--cnt_model_def",
        help="Count model definition file",
        default=DEFAULT_MODEL_DEFS["cnt"],
    )
    parser.add_argument(
        "--dw0_model_def",
        help="DW0 model definition file",
        default=DEFAULT_MODEL_DEFS["dw0"],
    )
    parser.add_argument(
        "--dw1_model_def",
        help="DW1 model definition file",
        default=DEFAULT_MODEL_DEFS["dw1"],
    )
    parser.add_argument(
        "--mod_model_def",
        help="Mode of death model definition file",
        default=DEFAULT_MODEL_DEFS["mod"],
    )
    parser.add_argument(
        "--seg_model_def",
        help="Segmentation model definition file",
        default=DEFAULT_MODEL_DEFS["seg"],
    )

    parser.add_argument("--cnt_model_version", help="Count model version", default=None)
    parser.add_argument("--dw0_model_version", help="DW0 model version", default=None)
    parser.add_argument("--dw1_model_version", help="DW1 model version", default=None)
    parser.add_argument(
        "--mod_model_version", help="Mode of death model version", default=None
    )
    parser.add_argument(
        "--seg_model_version", help="Segmentation model version", default=None
    )

    parser.add_argument("--experiment_name", help="Experiment name")

    parser.add_argument("--cv_model_version", help="CV model version", default=1.5)
    parser.add_argument(
        "--mode_of_death_model_version", help="Mode of death model version", default=1.0
    )
    parser.add_argument(
        "--segmentation_model_version", help="Segmentation model version", default=0.1
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without any database access: read the JPGs already present in "
        "--img_dir (instead of resolving catcher IDs from the DB) and skip the "
        "final registration step (results stay on disk in "
        "out_dir/mod_dir/seg_dir/resfile). --test_list and --experiment_name "
        "are not required.",
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help=f"Demo mode: process only the first {DEMO_CATCHER_LIMIT} catchers so "
        "the (CPU-slow) CV step finishes quickly for a demonstration. NOT for real "
        "analysis — it deliberately drops the rest.",
    )

    args = parser.parse_args()
    run_cv_pipeline(args)

    print("All done!")
