"""
Automatically launch zarr_watcher processes for new experiments.

This script is designed to run periodically (e.g., via cron) to detect new
experiments that have started and launch a watcher process for each one.

Usage
-----

**Manual run**::

    python -m yeast_lifespan_machine.utils.zarr.watcher_manager \\
        --bucket bucket \\
        --check-interval 300

**Cron job** (every 5 minutes)::

    */5 * * * * cd /path/to/yeast_lifespan_machine && GOOGLE_APPLICATION_CREDENTIALS=/path/to/gcp-creds.json python -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket bucket

State Management
----------------
The manager maintains a state file at
``<PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/manager_state.json``
(``PROCESSOR_PIPELINE_RESULTS_DIR`` comes from ``config.json``) that tracks:
- Which experiments have active watchers
- Process IDs (PIDs) of running watchers
- When watchers were started

Watcher logs and state files are written to:
- Logs: ``<PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/logs/<experiment>.{stdout,stderr}.log``
- State: ``<PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/logs/<experiment>.watcher_state.json``

This prevents launching duplicate watchers for the same experiment.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import yeast_lifespan_machine as ylm
from django import db as django_db
from django.utils import timezone as django_timezone

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class WatcherState:
    """State of a running watcher process."""
    experiment_name: str
    pid: int
    zarr_path: str
    started_at: str  # ISO format timestamp
    bucket: str
    level_chunks: str
    status: str = "running"  # running | completed | failed
    completed_at: Optional[str] = None  # ISO format timestamp


class WatcherManager:
    """Manages zarr_watcher processes for experiments."""

    def __init__(
        self,
        bucket: str,
        state_file: Optional[str] = None,
        log_dir: Optional[str] = None,
        level_chunks: str = "8:1,None,None,256,256",
        python_executable: Optional[str] = None,
        repo_path: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        bucket : str
            GCS bucket name for zarr stores (e.g., "bucket").
        state_file : str, optional
            Path to state file. Defaults to
            <PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/manager_state.json
        log_dir : str, optional
            Directory for watcher logs. Defaults to
            <PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/logs
        level_chunks : str
            Chunk specification for watcher, 5D (T,C,Z,Y,X) per level
            (default: "8:1,None,None,256,256").
        python_executable : str, optional
            Path to Python executable. Defaults to sys.executable.
        repo_path : str, optional
            If given, prepended to the watcher subprocess PYTHONPATH. Defaults
            to None — the subprocess inherits this process's environment.
        """
        self.bucket = bucket
        self.level_chunks = level_chunks
        self.python_executable = python_executable or sys.executable
        # Optional: prepended to the watcher subprocess PYTHONPATH. Defaults to
        # None — the subprocess inherits this process's environment, which is
        # sufficient when the package is installed / already importable.
        self.repo_path = repo_path

        # Default directories: <PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states
        from yeast_lifespan_machine.utils import config  # delayed import
        results_dir = config.CONFIG.get("PROCESSOR_PIPELINE_RESULTS_DIR", "./data/processed_data")
        default_base = Path(results_dir) / "zarr_watcher_states"

        if state_file is None:
            self.state_file = default_base / "manager_state.json"
        else:
            self.state_file = Path(state_file)

        if log_dir is None:
            self.log_dir = default_base / "logs"
        else:
            self.log_dir = Path(log_dir)

        # Create directories if they don't exist
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.watchers: Dict[str, WatcherState] = {}
        self._load_state()

    def _load_state(self):
        """Load watcher state from disk."""
        if not self.state_file.exists():
            logger.info("No state file found, starting fresh")
            return

        try:
            with open(self.state_file, 'r') as f:
                data = json.load(f)

            for exp_name, state_dict in data.items():
                self.watchers[exp_name] = WatcherState(**state_dict)

            logger.info("Loaded state for %d watchers", len(self.watchers))
        except Exception as e:
            logger.error("Error loading state file: %s", e)

    def _save_state(self):
        """Save watcher state to disk."""
        try:
            data = {name: asdict(state) for name, state in self.watchers.items()}
            with open(self.state_file, 'w') as f:
                json.dump(data, f, indent=2)
            logger.debug("Saved state for %d watchers", len(self.watchers))
        except Exception as e:
            logger.error("Error saving state file: %s", e)

    def _is_process_alive(self, pid: int) -> bool:
        """Check if a process with given PID is still running."""
        try:
            os.kill(pid, 0)  # Signal 0 just checks if process exists
            return True
        except (OSError, ProcessLookupError):
            return False

    def _check_watcher_state_file(self, experiment_name: str) -> Optional[dict]:
        """Read the watcher's state file to get its completion status.

        Parameters
        ----------
        experiment_name : str
            Experiment name

        Returns
        -------
        dict or None
            State dict with 'status' and optionally 'completed_at', or None if file doesn't exist
        """
        state_file = self.log_dir / f"{experiment_name}.watcher_state.json"
        if not state_file.exists():
            return None

        try:
            with open(state_file) as f:
                data = json.load(f)
            return {
                "status": data.get("status", "running"),
                "completed_at": data.get("completed_at"),
            }
        except Exception as e:
            logger.warning("Failed to read watcher state file %s: %s", state_file, e)
            return None

    def get_new_experiments(self, lookback_hours: float = 96.0) -> list[str]:
        """Query database for experiments that started recently.

        Looks for ExperimentStatusUpdate messages containing "Experiment Started".

        Parameters
        ----------
        lookback_hours : float
            How far back to look for new experiments (default: 96 hours).

        Returns
        -------
        list of str
            Experiment names that have started.
        """
        django_db.close_old_connections()

        cutoff = django_timezone.now() - timedelta(hours=lookback_hours)

        # Query for "Experiment Started" messages
        updates = ylm.db.models.ExperimentStatusUpdate.objects.filter(
            timestamp__gte=cutoff,
            message__icontains="Experiment Started"
        ).values_list("experiment__name", "timestamp").order_by("-timestamp")

        # Get unique experiment names (most recent first)
        seen = set()
        new_experiments = []
        for exp_name, timestamp in updates:
            if exp_name not in seen:
                seen.add(exp_name)
                new_experiments.append(exp_name)

        return new_experiments

    def cleanup_dead_watchers(self):
        """Remove watchers whose processes are no longer running."""
        dead_watchers = []

        for exp_name, state in self.watchers.items():
            if not self._is_process_alive(state.pid):
                logger.info(
                    "Watcher for %s (PID %d) is no longer running",
                    exp_name, state.pid
                )
                dead_watchers.append(exp_name)

        for exp_name in dead_watchers:
            del self.watchers[exp_name]

        if dead_watchers:
            self._save_state()

    def launch_watcher(self, experiment_name: str) -> bool:
        """Launch a watcher process for an experiment.

        Parameters
        ----------
        experiment_name : str
            Name of the experiment to watch.

        Returns
        -------
        bool
            True if watcher was launched successfully.
        """
        # Check watcher state file first (source of truth for completion)
        watcher_state = self._check_watcher_state_file(experiment_name)
        if watcher_state and watcher_state["status"] == "completed":
            # Update manager state if needed
            if experiment_name not in self.watchers or self.watchers[experiment_name].status != "completed":
                logger.info(
                    "Watcher for %s already completed (from state file), updating manager state",
                    experiment_name
                )
                # Keep existing state but mark as completed
                if experiment_name in self.watchers:
                    self.watchers[experiment_name].status = "completed"
                    self.watchers[experiment_name].completed_at = watcher_state["completed_at"]
                    self.save_state()
            logger.info(
                "Watcher for %s already completed at %s, skipping",
                experiment_name, watcher_state.get("completed_at", "unknown")
            )
            return False

        # Check if watcher already exists in manager state
        if experiment_name in self.watchers:
            state = self.watchers[experiment_name]

            # If manager thinks it's completed, skip (already handled above via state file check)
            if state.status == "completed":
                return False

            # If watcher is running and process is alive, skip
            if state.status == "running" and self._is_process_alive(state.pid):
                logger.info(
                    "Watcher for %s already running (PID %d)",
                    experiment_name, state.pid
                )
                return False

            # If watcher died or failed, relaunch
            if not self._is_process_alive(state.pid):
                logger.info(
                    "Watcher for %s (PID %d) is dead (status=%s), relaunching",
                    experiment_name, state.pid, state.status
                )

        # Build zarr path
        zarr_path = f"gs://{self.bucket}/{experiment_name}.ome.zarr"

        # Build state file path
        state_file = self.log_dir / f"{experiment_name}.watcher_state.json"

        # Build command
        cmd = [
            self.python_executable,
            "-m", "yeast_lifespan_machine.utils.zarr.watcher",
            "--experiment", experiment_name,
            "--zarr-path", zarr_path,
            "--state-file", str(state_file),
            "--level-chunks", self.level_chunks,
        ]

        # Launch process in background
        try:
            # Redirect stdout/stderr to log files
            stdout_log = self.log_dir / f"{experiment_name}.stdout.log"
            stderr_log = self.log_dir / f"{experiment_name}.stderr.log"

            # Inherit current environment and ensure GOOGLE_APPLICATION_CREDENTIALS is set
            env = os.environ.copy()
            if 'GOOGLE_APPLICATION_CREDENTIALS' not in env:
                logger.warning(
                    "GOOGLE_APPLICATION_CREDENTIALS not set in environment. "
                    "Watcher may fail to access GCS."
                )

            # Optionally prepend a repo path to PYTHONPATH (only if configured;
            # otherwise the inherited environment already makes the package
            # importable).
            if self.repo_path:
                if env.get('PYTHONPATH'):
                    env['PYTHONPATH'] = f"{self.repo_path}:{env['PYTHONPATH']}"
                else:
                    env['PYTHONPATH'] = self.repo_path

            with open(stdout_log, 'a') as stdout_f, open(stderr_log, 'a') as stderr_f:
                # Write header to log
                timestamp = django_timezone.now().isoformat()
                stdout_f.write(f"\n{'='*60}\n")
                stdout_f.write(f"Watcher started at {timestamp}\n")
                stdout_f.write(f"Command: {' '.join(cmd)}\n")
                gcp_creds = env.get('GOOGLE_APPLICATION_CREDENTIALS', 'NOT SET')
                stdout_f.write(f"GOOGLE_APPLICATION_CREDENTIALS: {gcp_creds}\n")
                stdout_f.write(f"PYTHONPATH: {env.get('PYTHONPATH', 'NOT SET')}\n")
                stdout_f.write(f"State file: {state_file}\n")
                stdout_f.write(f"{'='*60}\n\n")
                stdout_f.flush()

                proc = subprocess.Popen(
                    cmd,
                    stdout=stdout_f,
                    stderr=stderr_f,
                    env=env,  # Pass environment to subprocess
                    start_new_session=True,  # Detach from parent
                )

            # Store state
            self.watchers[experiment_name] = WatcherState(
                experiment_name=experiment_name,
                pid=proc.pid,
                zarr_path=zarr_path,
                started_at=django_timezone.now().isoformat(),
                bucket=self.bucket,
                level_chunks=self.level_chunks,
            )
            self._save_state()

            logger.info(
                "Launched watcher for %s (PID %d)\n  Logs: %s, %s",
                experiment_name, proc.pid, stdout_log, stderr_log
            )
            return True

        except Exception as e:
            logger.error("Error launching watcher for %s: %s", experiment_name, e)
            return False

    def run_once(self, lookback_hours: float = 96.0):
        """Run one iteration of the manager.

        1. Cleanup dead watchers
        2. Query for new experiments
        3. Launch watchers for experiments without active watchers

        Parameters
        ----------
        lookback_hours : float
            How far back to look for new experiments (default: 96 hours).
        """
        logger.info("Running watcher manager check...")

        # Cleanup dead watchers
        self.cleanup_dead_watchers()

        # Get new experiments
        try:
            new_experiments = self.get_new_experiments(lookback_hours=lookback_hours)
            logger.info("Found %d experiments started in last %.1f hours",
                       len(new_experiments), lookback_hours)
        except Exception as e:
            logger.error("Error querying for new experiments: %s", e)
            return

        # Launch watchers for new experiments
        launched = 0
        for exp_name in new_experiments:
            if self.launch_watcher(exp_name):
                launched += 1

        logger.info(
            "Manager check complete: %d active watchers, %d newly launched",
            len(self.watchers), launched
        )

    def status(self):
        """Print status of all watchers."""
        print(f"\nWatcher Manager Status")
        print(f"Bucket: {self.bucket}")
        print(f"State file: {self.state_file}")
        print(f"Log directory: {self.log_dir}")
        print(f"{'='*80}")

        if not self.watchers:
            print("No active watchers")
            return

        print(f"\n{len(self.watchers)} Active Watchers:")
        print(f"{'Experiment':<40} {'PID':<8} {'Started':<20} {'Alive'}")
        print(f"{'-'*80}")

        for exp_name, state in sorted(self.watchers.items()):
            alive = "✓" if self._is_process_alive(state.pid) else "✗ (DEAD)"
            started = datetime.fromisoformat(state.started_at).strftime("%Y-%m-%d %H:%M")
            print(f"{exp_name:<40} {state.pid:<8} {started:<20} {alive}")

    def kill_watcher(self, experiment_name: str) -> bool:
        """Kill a specific watcher process.

        Parameters
        ----------
        experiment_name : str
            Name of the experiment whose watcher to kill.

        Returns
        -------
        bool
            True if watcher was killed successfully.
        """
        if experiment_name not in self.watchers:
            logger.error("No watcher found for %s", experiment_name)
            return False

        state = self.watchers[experiment_name]

        if not self._is_process_alive(state.pid):
            logger.info("Watcher for %s (PID %d) is already dead", experiment_name, state.pid)
            del self.watchers[experiment_name]
            self._save_state()
            return True

        try:
            import signal
            os.kill(state.pid, signal.SIGTERM)
            logger.info("Sent SIGTERM to watcher for %s (PID %d)", experiment_name, state.pid)

            # Wait up to 5 seconds for graceful shutdown
            for _ in range(50):
                if not self._is_process_alive(state.pid):
                    logger.info("Watcher for %s stopped gracefully", experiment_name)
                    break
                time.sleep(0.1)
            else:
                # Force kill if still alive
                logger.warning("Watcher for %s did not stop, sending SIGKILL", experiment_name)
                os.kill(state.pid, signal.SIGKILL)
                time.sleep(0.5)

            del self.watchers[experiment_name]
            self._save_state()
            return True

        except Exception as e:
            logger.error("Error killing watcher for %s: %s", experiment_name, e)
            return False

    def kill_all_watchers(self) -> int:
        """Kill all active watcher processes.

        Returns
        -------
        int
            Number of watchers killed.
        """
        experiments = list(self.watchers.keys())
        killed = 0

        for exp_name in experiments:
            if self.kill_watcher(exp_name):
                killed += 1

        return killed


def main():
    parser = argparse.ArgumentParser(
        description="Manage zarr_watcher processes for experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bucket", "-b",
        required=True,
        help="GCS bucket name for zarr stores (e.g., my-zarr-bucket)",
    )
    parser.add_argument(
        "--level-chunks",
        default="8:1,None,None,256,256",
        help="Chunk specification for watchers, 5D T,C,Z,Y,X (default: 8:1,None,None,256,256)",
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=96.0,
        help="Look for experiments started in last N hours (default: 96)",
    )
    parser.add_argument(
        "--check-interval",
        type=int,
        default=0,
        help="Run continuously, checking every N seconds (0 = run once and exit)",
    )
    parser.add_argument(
        "--state-file",
        help="Path to state file (default: "
        "<PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/manager_state.json)",
    )
    parser.add_argument(
        "--log-dir",
        help="Directory for watcher logs (default: "
        "<PROCESSOR_PIPELINE_RESULTS_DIR>/zarr_watcher_states/logs)",
    )
    parser.add_argument(
        "--repo-path",
        default=None,
        help="Optional path to prepend to the watcher subprocess PYTHONPATH "
        "(default: none; the subprocess inherits this process's environment).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print status of active watchers and exit",
    )
    parser.add_argument(
        "--kill",
        metavar="EXPERIMENT",
        help="Kill watcher for specific experiment and exit",
    )
    parser.add_argument(
        "--kill-all",
        action="store_true",
        help="Kill all active watchers and exit",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Initialize Django
    ylm.db.connect()

    # Create manager
    manager = WatcherManager(
        bucket=args.bucket,
        state_file=args.state_file,
        log_dir=args.log_dir,
        level_chunks=args.level_chunks,
        repo_path=args.repo_path,
    )

    # Status mode
    if args.status:
        manager.status()
        return

    # Kill specific watcher
    if args.kill:
        success = manager.kill_watcher(args.kill)
        sys.exit(0 if success else 1)

    # Kill all watchers
    if args.kill_all:
        killed = manager.kill_all_watchers()
        print(f"Killed {killed} watcher(s)")
        sys.exit(0)

    # Run mode
    if args.check_interval > 0:
        logger.info("Running in continuous mode (check every %d seconds)", args.check_interval)
        try:
            while True:
                manager.run_once(lookback_hours=args.lookback_hours)
                time.sleep(args.check_interval)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
    else:
        logger.info("Running in single-shot mode")
        manager.run_once(lookback_hours=args.lookback_hours)


if __name__ == "__main__":
    main()
