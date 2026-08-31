#!/usr/bin/env bash
# Bash launcher for the YLM acquisition GUI
# (yeast_lifespan_machine.interfaces.main_acquisition_gui).
#
# This is the Linux/macOS counterpart to bin/run.cmd (the Windows launcher). It
# relies on the local database (YLM_DB_PASSWORD)/config.json and can drive the
# fully mocked instrument, so the GUI can be run off a real instrument.
#
# Usage:
#   ./bin/run.sh                                    # real HW + DB (Windows-only in practice)
#   ./bin/run.sh --mock_hardware                    # mocked HW, DB scope "MOCKED_HARDWARE"
#   ./bin/run.sh --mock_hardware --mock_experiment  # fully offline, no database
#   ./bin/run.sh --mock_hardware --real_display     # mocked HW, REAL napari display
#   ./bin/run.sh --mock_experiment                  # real HW + mocked experiment (Windows)
#
# --real_display keeps the real napari display while hardware is mocked (needs a
# windowing session). It is a run.sh-only flag, not passed to Python.
set -uo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
YLM_REPO="$( dirname "$SCRIPT_DIR" )"
export PYTHONPATH="$YLM_REPO:${PYTHONPATH:-}"

mock_hardware=0
mock_experiment=0
real_display=0
pyargs=()
for a in "$@"; do
  case "$a" in
    --mock_hardware)   mock_hardware=1;   pyargs+=("$a");;
    --mock_experiment) mock_experiment=1; pyargs+=("$a");;
    # run.sh-only: keep the real napari display while mocking hardware. The
    # display is env-driven, so this flag is NOT forwarded to Python.
    --real_display)    real_display=1;;
    *) pyargs+=("$a");;
  esac
done

# The MOCK_YLM_* flags are read at import time (hardware_control/lifespan_machine_scope.py),
# so they must be exported before Python starts. The display is mocked
# independently of the hardware; by default --mock_hardware also mocks the
# display (headless-friendly), unless --real_display is given.
if [ "$mock_hardware" -eq 1 ]; then
  export MOCK_YLM_HARDWARE=True
  # Mocked hardware is DB-backed against the seeded demo scope (see
  # database/ylm/maintenance/seed_demo_scope.py), matching the web demo.
  export YLM_ACQ_SCOPE="${YLM_ACQ_SCOPE:-DEMO_YLM}"
  # The demo scope's DB storage path is a container path (/usr/src/data/...).
  # Override it to a host-writable dir under the repo's data/ folder (the same
  # tree mounted into the containers) so the GUI can write snaps/state locally.
  export YLM_ACQ_STORAGE="${YLM_ACQ_STORAGE:-$YLM_REPO/data/acq_demo}"
  # Network storage = the pipeline's raw-tif input, so acquired images feed
  # straight into processing.
  export YLM_ACQ_NET_STORAGE="${YLM_ACQ_NET_STORAGE:-$YLM_REPO/data/raw_tifs}"
  mkdir -p "$YLM_ACQ_STORAGE" "$YLM_ACQ_NET_STORAGE"
  if [ "$real_display" -eq 1 ]; then
    echo "Using the real napari display (needs a windowing session)." >&2
  else
    export MOCK_YLM_DISPLAY=True
  fi
fi

# The database is used unless BOTH mocks are on. Point the ORM at the local
# publication MySQL (same as docker-compose.publication.yml) so the GUI can reach
# the DEMO_YLM scope + experiments. Any pre-set value is respected (e.g. a real
# instrument pointing elsewhere).
if ! { [ "$mock_hardware" -eq 1 ] && [ "$mock_experiment" -eq 1 ]; }; then
  export DJANGO_SETTINGS_MODULE="${DJANGO_SETTINGS_MODULE:-ylm.settings}"
  export NO_IAP="${NO_IAP:-1}"
  export YLM_DB_HOST="${YLM_DB_HOST:-127.0.0.1}"
  export YLM_DB_PORT="${YLM_DB_PORT:-3306}"
  export YLM_DB_USER="${YLM_DB_USER:-root}"
  export YLM_DB_PASSWORD="${YLM_DB_PASSWORD:-ylm_local}"
  export YLM_DB_NAME="${YLM_DB_NAME:-experiments}"
fi

exec python -m yeast_lifespan_machine.interfaces.main_acquisition_gui "${pyargs[@]}"
