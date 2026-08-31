#!/usr/bin/env bash
# One-shot demo of the YLM workflow: configure -> acquire -> process.
#
# Prepares a local Python venv (uv if available, else python -m venv), then runs
# the demo orchestrator (yeast_lifespan_machine.interfaces.demo_pipeline) which:
#   1. creates an experiment on the mocked DEMO_YLM scope (experiment-setup API),
#   2. enters per-channel metadata (same API),
#   3. acquires it with mocked hardware by driving acquisition/experiment.py,
#   4. runs processing + CV processing (pipeline API) and prints result links.
#
# Requires the local publication stack to be up (./run_publication.sh). The
# acquisition uses the real napari display when a windowing session is available
# and falls back to a headless mocked display otherwise (force with --headless).
#
# Usage:
#   ./bin/run_demo_pipeline.sh                 # full demo (real display if available)
#   ./bin/run_demo_pipeline.sh --headless      # force the mocked (no-window) display
#   ./bin/run_demo_pipeline.sh --yes           # don't prompt before each step
#   (any other flags are forwarded to the orchestrator, e.g. --num-timepoints 5)
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
YLM_REPO="$( dirname "$SCRIPT_DIR" )"
cd "$YLM_REPO"
export PYTHONPATH="$YLM_REPO:${PYTHONPATH:-}"

VENV_DIR="$YLM_REPO/.venv"
PY="$VENV_DIR/bin/python"

# Assume-yes if -y/--yes is anywhere in the args (also forwarded to the orchestrator).
ASSUME_YES=0
for a in "$@"; do
  case "$a" in -y|--yes) ASSUME_YES=1 ;; esac
done

# ── pretty prompts ───────────────────────────────────────────────────────────
BOLD=""; CYAN=""; RESET=""
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != "dumb" ]; then
  BOLD=$'\033[1m'; CYAN=$'\033[36m'; RESET=$'\033[0m'
fi

box() {  # draw a bold/cyan '#' box around the message
  local msg="$1" width=72 hr
  hr=$(printf '#%.0s' $(seq 1 "$width"))
  printf '%s%s\n' "$BOLD$CYAN" "$hr"
  printf '%s\n' "$msg" | fold -s -w $((width - 4)) | while IFS= read -r line; do
    printf '# %-*s #\n' $((width - 4)) "$line"
  done
  printf '%s%s\n' "$hr" "$RESET"
}

confirm() {  # show the box, then proceed / cancel (auto-proceed if --yes or non-tty)
  echo
  box "$1"
  if [ "$ASSUME_YES" -eq 1 ] || [ ! -t 0 ]; then
    echo "    (proceeding)"
    return 0
  fi
  printf '    Proceed? [Y/n] '
  read -r reply
  case "$reply" in
    n|N|no|NO|q|Q|quit) echo "Cancelled by user."; exit 0 ;;
  esac
}

# ── Create the venv + install deps once ──────────────────────────────────────
if [ ! -x "$PY" ]; then
  confirm "SETUP - Create a Python virtual environment at .venv and install the demo dependencies (including a pinned napari). This downloads packages and can take a few minutes; it only happens on the first run."
  echo "Creating virtual environment at $VENV_DIR ..." >&2
  # tk_acquisition.txt = acquisition deps + napari[pyqt5] (pinned), so the demo
  # can show the real napari live display. It falls back to a headless mocked
  # display automatically if no windowing session is available (or --headless).
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
    uv pip install --python "$PY" -r requirements/tk_acquisition.txt
    uv pip install --python "$PY" -e .
  else
    python3 -m venv "$VENV_DIR"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r requirements/tk_acquisition.txt
    "$PY" -m pip install -e .
  fi
else
  echo "Using existing virtual environment at $VENV_DIR" >&2
fi

# ── CV model weights ─────────────────────────────────────────────────────────
# The demo's CV step needs the model weights in data/cv_weights (mounted into
# the pipeline-api container). Fetch them from the Zenodo record if missing.
confirm "SETUP - Download the CV model weights from Zenodo into data/cv_weights (only the files that are missing). These are large (~350 MB total); needed for the computer-vision step."
echo "Fetching CV model weights (if needed)..." >&2
# --yes: this step was already confirmed above, so don't prompt again inside
# fetch_artifacts.py.
"$PY" bin/fetch_artifacts.py --yes || \
  echo "WARNING: CV weights not available; the CV step of the demo will fail." >&2

# ── Run the demo orchestrator ────────────────────────────────────────────────
exec "$PY" -m yeast_lifespan_machine.interfaces.demo_pipeline "$@"
