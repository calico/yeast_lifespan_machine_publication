"""End-to-end demo of the YLM workflow: configure -> acquire -> process -> stats.

This orchestrator drives the *already-running* local publication stack
(``run_publication.sh`` / ``docker-compose.publication.yml``) to demonstrate a
full experiment lifecycle against the mocked ``DEMO_YLM`` scope:

1. Create an ExperimentConfig via the experiment-setup API (main-api :8006).
2. Enter per-channel metadata via the same API (this also creates the
   ChannelLayout rows that processing requires).
3. Acquire the experiment by driving ``acquisition/experiment.py`` directly with
   mocked hardware (NOT the acquisition API).
4. Trigger processing, CV processing, and image statistics via the pipeline API
   (:8012), streaming their logs, and print where to view the results.

Run it via ``bin/run_demo_pipeline.sh`` (which prepares the venv), or directly
with a Python env that has the package installed and the stack up::

    python -m yeast_lifespan_machine.interfaces.demo_pipeline

The mock camera renders a synthetic scene with no yeast, so processing completes
but no lifespans are detected -- that is expected (see the survival note below).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Service base URLs (overridable for non-default deployments).
MAIN_API = os.environ.get("YLM_DEMO_MAIN_API", "http://localhost:8006")
PIPELINE_API = os.environ.get("YLM_DEMO_PIPELINE_API", "http://localhost:8012")
FRONTEND = os.environ.get("YLM_DEMO_FRONTEND", "http://localhost:8010")

SCOPE_NAME = "DEMO_YLM"
OWNER = "DEMO_USER"
NUM_MF_CHANNELS = 2  # small demo: origin (channel 1) + second reference (channel 2)
TERMINAL_STATUSES = {"succeeded", "failed", "crashed"}


# ── small HTTP helper (stdlib only) ─────────────────────────────────────────
def _request(method, url, payload=None, timeout=120):
    """Issue an HTTP request; return ``(status_code, parsed_body)``."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            return resp.status, (json.loads(body) if body else None)
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = body
        return e.code, parsed


def _detail(body):
    """Best-effort extraction of a FastAPI error detail string."""
    if isinstance(body, dict):
        return body.get("detail", body)
    return body


def _banner(step, msg):
    from yeast_lifespan_machine.utils import cli
    box = f"{'='*72}\n[{step}] {msg}\n{'='*72}"
    print("\n" + cli.colorize(box, cli.GREEN), flush=True)


def _confirm(header, assume_yes, detail=None):
    """Announce the next step (green banner + optional detail) and wait to proceed.

    ``detail`` is extra explanatory text (a paragraph or a pre-formatted table)
    shown between the banner and the prompt. Auto-proceeds (no blocking) when
    ``--yes`` was given or stdin is not a TTY (e.g. piped / CI), so the demo never
    hangs in automation. Entering n/no/q cancels the whole demo cleanly.
    """
    from yeast_lifespan_machine.utils import cli
    print("\n" + cli.boxed(header, cli.GREEN))
    if detail:
        print()
        print(detail)
    if assume_yes or not sys.stdin.isatty():
        print("    (proceeding)")
        return
    try:
        resp = input("\n    Proceed? [Y/n] ").strip().lower()
    except EOFError:
        return
    if resp in ("n", "no", "q", "quit"):
        print("Cancelled by user. No further steps will run.")
        raise SystemExit(0)


# ── steps ───────────────────────────────────────────────────────────────────
def experiment_exists(name):
    status, _ = _request("GET", f"{MAIN_API}/api/experiment_setup/experiments/{name}")
    return status == 200


def create_experiment(name, num_timepoints, interval_minutes):
    chip_name = f"DV{random.randint(0, 999):03d}"
    payload = {
        "name": name,
        "scope_name": SCOPE_NAME,
        "chip_name": chip_name,
        "num_channels": NUM_MF_CHANNELS,
        "num_timepoints": num_timepoints,
        "interval_minutes": interval_minutes,
        "num_z_slices": 1,
        "include_fluorescence": False,
        "owner_email": OWNER,
        "chip_date_made": datetime.date.today().isoformat(),
    }
    _banner("1/7", f"Creating experiment {name!r} on scope {SCOPE_NAME} (chip {chip_name})")
    status, body = _request(
        "POST", f"{MAIN_API}/api/experiment_setup/experiments/standard", payload
    )
    if status != 200:
        raise SystemExit(f"Failed to create experiment ({status}): {_detail(body)}")
    print(
        f"  created: {body['num_positions']} positions, "
        f"{body['num_timepoints']} timepoints, {body['num_imaging_channels']} imaging channel(s)"
    )


def metadata_rows():
    """The per-channel metadata the demo enters (one row per microfluidic channel)."""
    today = datetime.date.today().isoformat()
    return [
        {
            "channel": ch,
            "strain": "Strain A",
            "Genotype": "WT",
            "media_recipe_name": "SC",
            "media_date_made": today,
            "media_creators_initials": "DU",
        }
        for ch in range(1, NUM_MF_CHANNELS + 1)
    ]


def metadata_detail(rows):
    """Explanatory text + aligned table of the metadata to be entered."""
    from yeast_lifespan_machine.utils import cli
    tbl = cli.table(
        ["Channel", "Strain", "Genotype", "Media", "Date made", "Creator"],
        [[r["channel"], r["strain"], r["Genotype"], r["media_recipe_name"],
          r["media_date_made"], r["media_creators_initials"]] for r in rows],
    )
    return ("The following metadata will be recorded, one row per microfluidic "
            "channel:\n\n" + tbl)


def enter_metadata(name, rows=None):
    rows = rows if rows is not None else metadata_rows()
    _banner("2/7", f"Entering metadata for {NUM_MF_CHANNELS} channels (Strain A / WT / SC)")
    status, body = _request(
        "POST",
        f"{MAIN_API}/api/experiment_setup/experiments/{name}/metadata",
        {"rows": rows, "overwrite_genotypes": False},
    )
    if status != 200:
        raise SystemExit(f"Failed to enter metadata ({status}): {_detail(body)}")
    if isinstance(body, dict) and body.get("warnings"):
        for w in body["warnings"]:
            print(f"  note: {w}")
    print(f"  metadata entered for {NUM_MF_CHANNELS} channels")


def acquire(name, headless, assume_yes=False):
    _banner("3/7", f"Acquiring {name!r} with mocked hardware (driving experiment.py)")
    print("Note: the first boot of the mocked scope can be slow on Apple Silicon\n"
          "(and on any fresh machine) as the imaging/hardware libraries are loaded\n"
          "and initialized for the first time. Subsequent runs are faster.")
    # Preset the mocked-hardware + DB env so lifespan_machine_scope's import-time
    # mocks are active in the child (no re-exec needed). Storage defaults to
    # data/acq_demo and data/raw_tifs (the pipeline's raw input) via config.py.
    env = dict(os.environ)
    env.setdefault("MOCK_YLM_HARDWARE", "True")
    env.setdefault("YLM_ACQ_SCOPE", SCOPE_NAME)
    env.setdefault("DJANGO_SETTINGS_MODULE", "ylm.settings")
    env.setdefault("NO_IAP", "1")
    env.setdefault("YLM_DB_HOST", "127.0.0.1")
    env.setdefault("YLM_DB_PORT", "3306")
    env.setdefault("YLM_DB_USER", "root")
    env.setdefault("YLM_DB_PASSWORD", "ylm_local")
    env.setdefault("YLM_DB_NAME", "experiments")
    if headless:
        env["MOCK_YLM_DISPLAY"] = "True"
    cmd = [
        sys.executable, "-m", "yeast_lifespan_machine.acquisition.experiment",
        "--demo-acquire", "--experiment-name", name,
    ]
    if headless:
        cmd.append("--headless")
    if assume_yes:
        cmd.append("--yes")
    # Inherit stdin/stdout/stderr so acquisition logs stream live and the
    # per-step prompts in experiment.py can read from the same terminal.
    result = subprocess.run(cmd, env=env)
    if result.returncode == 130:
        raise SystemExit("Demo cancelled during acquisition.")
    if result.returncode != 0:
        raise SystemExit(f"Acquisition failed (exit code {result.returncode}).")
    print("  acquisition complete")


def _run_pipeline_step(step_label, endpoint, name, poll_interval, timeout, extra_payload=None):
    payload = {"experiment_name": name}
    if extra_payload:
        payload.update(extra_payload)
    status, body = _request("POST", f"{PIPELINE_API}{endpoint}", payload)
    if status != 200:
        raise SystemExit(f"Failed to start {endpoint} ({status}): {_detail(body)}")
    run_id = body["run_id"]
    print(f"  started {body['kind']} run {run_id}")

    # Stream the log incrementally. The status endpoint returns a *tail* window,
    # so anchor on the last line we printed to print only new lines (and tolerate
    # the window sliding past us on very chatty phases).
    last_line = None
    deadline = time.monotonic() + timeout
    while True:
        status, body = _request("GET", f"{PIPELINE_API}/runs/{run_id}?log_tail=500")
        if status != 200:
            raise SystemExit(f"Failed to poll run {run_id} ({status}): {_detail(body)}")
        tail = body.get("log_tail") or []
        if last_line is not None and last_line in tail:
            new_lines = tail[len(tail) - 1 - tail[::-1].index(last_line) + 1:]
        else:
            new_lines = tail
        for line in new_lines:
            print(f"    {line}")
        if tail:
            last_line = tail[-1]
        run_status = body.get("status")
        if run_status in TERMINAL_STATUSES:
            if run_status != "succeeded":
                raise SystemExit(f"{step_label} run {run_id} ended with status {run_status!r}.")
            print(f"  {step_label} succeeded")
            return
        if time.monotonic() > deadline:
            raise SystemExit(f"{step_label} run {run_id} timed out after {timeout}s.")
        time.sleep(poll_interval)


def process(name, poll_interval, timeout):
    _banner("4/7", f"Processing {name!r} (pipeline-api /process)")
    _run_pipeline_step("Processing", "/process", name, poll_interval, timeout)


def cv_process(name, poll_interval, timeout):
    _banner("5/7", f"CV processing {name!r} (pipeline-api /cv)")
    # demo=True limits CV to the first few catchers so this CPU-bound step
    # finishes quickly (see run_cv_pipeline.py --demo).
    _run_pipeline_step("CV processing", "/cv", name, poll_interval, timeout,
                       extra_payload={"demo": True})


def image_statistics(name, poll_interval, timeout):
    _banner("6/7", f"Image statistics for {name!r} (pipeline-api /image_statistics)")
    # demo=True caps the number of catchers measured so this step finishes
    # quickly (see timelapse_img_statistics.py --limit). Writes a parquet of
    # per-timepoint intensity/size/foci stats to data/image_statistics/.
    _run_pipeline_step("Image statistics", "/image_statistics", name, poll_interval,
                       timeout, extra_payload={"demo": True})


def show_results(name):
    _banner("7/7", "Where to see the processed results")
    # Try to find a catcher id for a concrete viewer link.
    catcher_id = None
    status, body = _request("GET", f"{MAIN_API}/api/summary/{name}/catchers")
    if status == 200 and isinstance(body, list) and body:
        catcher_id = body[0].get("id")

    api_q = urllib.parse.quote(MAIN_API, safe="")
    print(f"\nSummary (per-position overview):")
    print(f"  {FRONTEND}/summary.html?experiment_name={name}")
    print('  -> toggle the "Catcher IDs" button to see the identified catchers; each is clickable.')

    print(f"\nCatcher viewer (single catcher time-lapse):")
    if catcher_id is not None:
        print(f"  {FRONTEND}/viewer.html?api={api_q}&catcher_id={catcher_id}")
    else:
        print(f"  {FRONTEND}/viewer.html?api={api_q}&catcher_id=<catcher_id>")
        print("  (no catchers were reported for this experiment yet)")

    print(f"\nSurvival analysis:")
    print(f"  {FRONTEND}/survival.html")
    print("  -> this experiment should be selectable IF lifespans were detected. They were not:")
    print("     the mock images are synthetic and contain no yeast, so no lifespans exist.")

    from yeast_lifespan_machine.utils import config
    stats_parquet = os.path.join(config.image_statistics_dir(), f"{name}.parquet")
    print(f"\nImage statistics (per-catcher, per-timepoint):")
    print(f"  {stats_parquet}")
    print("  -> a parquet of intensity/size/foci statistics; load with")
    print("     yeast_lifespan_machine.analysis.analysis_utils.parquet_stored_data"
          ".read_parquet_experiment(...).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment-name", default=None,
                        help="Experiment name (default: <YYYYMMDD>_DEMO_EXPERIMENT).")
    parser.add_argument("--num-timepoints", type=int, default=5,
                        help="Number of timepoints for the demo run (default: 5; min 2, as "
                             "downstream stacking requires more than one timepoint).")
    parser.add_argument("--interval-minutes", type=int, default=0,
                        help="Minutes between timepoints (default: 0 = image back-to-back, "
                             "as fast as the mocked hardware allows).")
    parser.add_argument("--headless", action="store_true",
                        help="Force the mocked (no-window) display for acquisition.")
    parser.add_argument("--skip-acquire", action="store_true",
                        help="Skip the acquisition step (e.g. re-process an existing run).")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Don't prompt before each step; proceed automatically.")
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--pipeline-timeout", type=float, default=7200.0,
                        help="Max seconds to wait for each pipeline step (default: 7200). "
                             "CV inference is slow on CPU; this is a safety net, not a target.")
    args = parser.parse_args(argv)

    name = args.experiment_name or f"{datetime.date.today():%Y%m%d}_DEMO_EXPERIMENT"

    # The processing pipeline assembles per-catcher time stacks, which needs more
    # than one timepoint; a single-timepoint run fails downstream.
    num_timepoints = max(2, args.num_timepoints)
    if num_timepoints != args.num_timepoints:
        print(f"note: bumping --num-timepoints to {num_timepoints} "
              f"(processing requires at least 2 timepoints).")

    print(f"YLM demo pipeline -> experiment {name!r}")
    print(f"  main-api:     {MAIN_API}")
    print(f"  pipeline-api: {PIPELINE_API}")
    print(f"  frontend:     {FRONTEND}")
    print(f"""
This will demonstrate the full Yeast Lifespan Machine workflow against the local
stack, one step at a time (you'll be asked before each one):

  1. Configure   - create experiment {name!r} on the mocked DEMO_YLM scope
                   ({NUM_MF_CHANNELS} channels, {num_timepoints} timepoints, no inter-timepoint delay)
  2. Metadata    - record per-channel strain / genotype / media
  3. Acquire     - run acquisition on mocked hardware (set origin + second
                   reference, explore the device, run the timelapse)
  4. Process     - run the image-processing pipeline
  5. CV process  - run the computer-vision pipeline (slow on CPU)
  6. Statistics  - compute per-catcher time-lapse image statistics (parquet)
  7. Results     - print links to view the processed data

Nothing runs until you confirm each step (use --yes to skip the prompts).""")
    _confirm("Start the demo?", args.yes)

    if experiment_exists(name):
        print(f"\nExperiment {name!r} already exists -- skipping configure + metadata "
              f"(re-run with a new --experiment-name for a fresh one).")
    else:
        _confirm(f"Step 1/7 - Configure: create experiment {name!r} on scope "
                 f"{SCOPE_NAME} ({num_timepoints} timepoints, {NUM_MF_CHANNELS} channels).",
                 args.yes)
        create_experiment(name, num_timepoints, args.interval_minutes)
        md_rows = metadata_rows()
        _confirm("Step 2/7 - Metadata: record per-channel strain / genotype / media.",
                 args.yes, detail=metadata_detail(md_rows))
        enter_metadata(name, md_rows)

    if args.skip_acquire:
        print("\nSkipping acquisition (--skip-acquire).")
    else:
        _confirm("Step 3/7 - Acquire: run the acquisition on mocked hardware. "
                 "You'll be prompted again before each acquisition sub-step.", args.yes)
        acquire(name, args.headless, args.yes)

    _confirm("Step 4/7 - Process: run the image-processing pipeline and wait for it "
             "to finish.", args.yes)
    process(name, args.poll_interval, args.pipeline_timeout)

    _confirm("Step 5/7 - CV process: run the computer-vision pipeline and wait. "
             "This runs deep-learning models and is slow on CPU.", args.yes)
    cv_process(name, args.poll_interval, args.pipeline_timeout)

    _confirm("Step 6/7 - Image statistics: compute per-catcher, per-timepoint "
             "image statistics and write them to a parquet file.", args.yes)
    image_statistics(name, args.poll_interval, args.pipeline_timeout)

    show_results(name)


if __name__ == "__main__":
    main()
