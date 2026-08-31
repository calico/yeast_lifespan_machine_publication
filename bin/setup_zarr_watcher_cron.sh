#!/bin/bash
# Setup cron job for zarr watcher manager
#
# This script helps you set up a cron job that automatically launches
# zarr_watcher processes for new experiments.
#
# Usage:
#   ./bin/setup_zarr_watcher_cron.sh [BUCKET] [GCP_CREDS_PATH]
#
# Example:
#   ./bin/setup_zarr_watcher_cron.sh example-ylm-zarr-bucket /path/to/creds.json

set -e

# Default values
BUCKET="${1:-example-ylm-zarr-bucket}"
INTERVAL="*/5 * * * *"  # Every 5 minutes
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
GCP_CREDS="${2:-${GOOGLE_APPLICATION_CREDENTIALS:-}}"

# Watcher state/log location: <PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states
# (read from config.json; resolve repo-relative values against REPO_DIR since the
# cron job runs with `cd $REPO_DIR`).
RESULTS_DIR="$(jq -r '.PROCESSOR_PIPELINE_RESULTS_DIR' "$REPO_DIR/yeast_lifespan_machine/config.json")"
case "$RESULTS_DIR" in /*) ;; *) RESULTS_DIR="$REPO_DIR/${RESULTS_DIR#./}" ;; esac
WATCHER_STATES="$RESULTS_DIR/zarr_watcher_states"

# Check if we're in a conda environment
if [ -z "$CONDA_PREFIX" ]; then
    echo "Error: No conda environment detected"
    echo "Please activate your conda environment first:"
    echo "  conda activate zarr-test"
    exit 1
fi

echo "Setting up zarr watcher manager cron job..."
echo ""
echo "Configuration:"
echo "  Bucket: $BUCKET"
echo "  Interval: $INTERVAL"
echo "  Repository: $REPO_DIR"
echo "  Python: $PYTHON_EXEC"
echo "  GCP Credentials: $GCP_CREDS"
echo ""

# Verify credentials file exists
if [ ! -f "$GCP_CREDS" ]; then
    echo "WARNING: GCP credentials file not found at $GCP_CREDS"
    echo "The watcher will fail to access GCS without valid credentials."
    echo ""
    read -p "Do you want to continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Cancelled"
        exit 0
    fi
fi

# Build the cron command with GOOGLE_APPLICATION_CREDENTIALS
CRON_CMD="cd $REPO_DIR && GOOGLE_APPLICATION_CREDENTIALS=$GCP_CREDS $PYTHON_EXEC -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket $BUCKET >> ~/.zarr_watcher_manager.log 2>&1"

# Check if cron job already exists
if crontab -l 2>/dev/null | grep -q "zarr_watcher_manager"; then
    echo "Warning: Existing zarr_watcher_manager cron job found"
    echo ""
    echo "Current cron jobs:"
    crontab -l | grep "zarr_watcher_manager" || true
    echo ""
    read -p "Do you want to replace it? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Cancelled"
        exit 0
    fi
    # Remove old cron job
    crontab -l | grep -v "zarr_watcher_manager" | crontab -
fi

# Add new cron job
(crontab -l 2>/dev/null; echo "$INTERVAL $CRON_CMD") | crontab -

echo ""
echo "Cron job installed successfully!"
echo ""
echo "The manager will run every 5 minutes and:"
echo "  1. Check for new experiments (last 96 hours)"
echo "  2. Launch watchers for experiments without active watchers"
echo "  3. Clean up dead watcher processes"
echo ""
echo "IMPORTANT: Make sure your GCP credentials file exists at:"
echo "  $GCP_CREDS"
echo ""
echo "Files will be written to:"
echo "  Manager log: ~/.zarr_watcher_manager.log"
echo "  Manager state: $WATCHER_STATES/manager_state.json"
echo "  Watcher logs: $WATCHER_STATES/logs/<experiment>.{stdout,stderr}.log"
echo "  Watcher states: $WATCHER_STATES/logs/<experiment>.watcher_state.json"
echo ""
echo "Useful commands:"
echo "  # View current cron jobs"
echo "  crontab -l"
echo ""
echo "  # Check manager status"
echo "  python -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket $BUCKET --status"
echo ""
echo "  # Kill a specific watcher"
echo "  python -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket $BUCKET --kill <experiment_name>"
echo ""
echo "  # Kill all watchers"
echo "  python -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket $BUCKET --kill-all"
echo ""
echo "  # View manager log"
echo "  tail -f ~/.zarr_watcher_manager.log"
echo ""
echo "  # View a specific watcher's log"
echo "  tail -f $WATCHER_STATES/logs/<experiment>.stdout.log"
echo ""
echo "  # Remove cron job"
echo "  crontab -l | grep -v zarr_watcher_manager | crontab -"
echo ""
