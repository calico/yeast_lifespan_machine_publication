"""File-based registry for pipeline runs launched by the pipeline API.

Each run gets a directory under ``data/runs/{run_id}/`` holding:

- ``meta.json``  — run metadata (kind, experiment, argv, pid, started_at, ...)
- ``run.log``    — combined stdout/stderr of the pipeline subprocess
- ``exit_code``  — written by the wrapper shell when the subprocess finishes

Runs are launched as detached subprocesses (``start_new_session=True``) wrapped
in ``bash -c '<cmd> > run.log 2>&1; echo $? > exit_code'`` so the exit status is
recoverable even if the API process restarts. Status is derived from the
presence of ``exit_code`` and, failing that, whether the recorded pid is alive.

The subprocess runs with ``cwd`` set to the run directory, which also contains
the pipelines' cwd-relative scratch files (``{exp}.{p}.reference.json``,
``list_of_jpgs.txt``, ...), keeping runs isolated from each other.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Repo root: .../yeast_lifespan_machine/apis/services/run_registry.py
#   parents[0]=services parents[1]=apis parents[2]=package parents[3]=repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("YLM_DATA_DIR", str(_REPO_ROOT / "data")))
RUNS_DIR = Path(os.environ.get("YLM_RUNS_DIR", str(DATA_DIR / "runs")))

_META = "meta.json"
_LOG = "run.log"
_EXIT = "exit_code"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def _write_meta(run_dir: Path, meta: dict) -> None:
    (run_dir / _META).write_text(json.dumps(meta, indent=2))


def _read_meta(run_id: str) -> Optional[dict]:
    meta_path = _run_dir(run_id) / _META
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text())


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    return True


def launch(kind: str, argv: list[str], meta: Optional[dict] = None) -> dict:
    """Launch ``argv`` as a tracked detached run and return its record.

    Args:
        kind: "process" or "cv" (free-form label).
        argv: the command to run (e.g. [sys.executable, "-m", "...", ...]).
        meta: extra fields to store in meta.json (experiment_name, params, ...).
    """
    run_id = f"{kind}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir = _run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "run_id": run_id,
        "kind": kind,
        "argv": argv,
        "status": "running",
        "pid": None,
        "started_at": _now(),
        **(meta or {}),
    }
    _write_meta(run_dir, record)

    # Wrap so the exit code is persisted regardless of how the child exits.
    wrapped = f"{shlex.join(argv)} > {_LOG} 2>&1; echo $? > {_EXIT}"
    proc = subprocess.Popen(
        ["bash", "-c", wrapped],
        cwd=str(run_dir),
        start_new_session=True,
    )
    record["pid"] = proc.pid
    _write_meta(run_dir, record)
    return record


def _tail(path: Path, n: int) -> list[str]:
    if not path.exists():
        return []
    # Small run logs — reading fully is fine.
    lines = path.read_text(errors="replace").splitlines()
    return lines[-n:] if n and n > 0 else lines


def status(run_id: str, log_tail: int = 40) -> Optional[dict]:
    """Return the current status record for ``run_id`` (or None if unknown)."""
    meta = _read_meta(run_id)
    if meta is None:
        return None
    run_dir = _run_dir(run_id)
    exit_path = run_dir / _EXIT

    result = dict(meta)
    if exit_path.exists():
        try:
            code = int(exit_path.read_text().strip())
        except ValueError:
            code = None
        result["exit_code"] = code
        result["status"] = "succeeded" if code == 0 else "failed"
        result["ended_at"] = datetime.fromtimestamp(
            exit_path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
    elif _pid_alive(meta.get("pid")):
        result["status"] = "running"
    else:
        # Started, no exit_code file, pid not alive → died without recording.
        result["status"] = "crashed"

    result["log_tail"] = _tail(run_dir / _LOG, log_tail)
    return result


def read_log(run_id: str, tail: Optional[int] = None) -> Optional[str]:
    """Return the run log (optionally just the last ``tail`` lines)."""
    if _read_meta(run_id) is None:
        return None
    log_path = _run_dir(run_id) / _LOG
    if not log_path.exists():
        return ""
    if tail:
        return "\n".join(_tail(log_path, tail))
    return log_path.read_text(errors="replace")


def list_runs(log_tail: int = 0) -> list[dict]:
    """Return status records for all known runs, newest first."""
    if not RUNS_DIR.exists():
        return []
    runs = []
    for meta_path in RUNS_DIR.glob(f"*/{_META}"):
        rec = status(meta_path.parent.name, log_tail=log_tail)
        if rec is not None:
            runs.append(rec)
    runs.sort(key=lambda r: r.get("started_at", ""), reverse=True)
    return runs
