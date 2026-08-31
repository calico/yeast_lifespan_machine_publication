"""Cross-process bridge for the current (mocked) stage position.

The mocked ASI stage and the mocked PCO camera live in different objects (and
usually different subprocesses), so the camera has no in-memory handle on where
the stage is. We bridge them with a tiny JSON file, mirroring the pattern the
mocked pressure regulator already uses for ``_pressures.json``
(see ``hardware_control/microfluidics_regulator.py``).

The stage mock writes the position in **microns** on every move; the camera mock
reads it when synthesizing a frame. All I/O is best-effort: a missing/oustale
file simply means the camera falls back to its legacy behaviour.
"""

import os
import json
import logging
import tempfile

log = logging.getLogger(__name__)

# Repo-root relative by default, matching the ``_pressures.json`` convention.
STAGE_POS_FILE = os.environ.get('MOCK_YLM_STAGE_POS_FILE', '_stage_position.json')


def write_position(x_um, y_um, z_um=0.0, path=STAGE_POS_FILE):
    """Persist the current stage position (microns), atomically so the camera
    never reads a half-written file. Best-effort; never raises."""
    try:
        data = json.dumps({'x': float(x_um), 'y': float(y_um), 'z': float(z_um)})
        directory = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(dir=directory, prefix='.stagepos', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w') as f:
                f.write(data)
            os.replace(tmp, path)  # atomic on the same filesystem
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception as e:  # pragma: no cover - never break the serial mock
        log.debug('Could not write stage position to %s: %s', path, e)


def read_position(path=STAGE_POS_FILE):
    """Return ``(x_um, y_um, z_um)`` or ``None`` if unavailable/unreadable."""
    try:
        with open(path) as f:
            d = json.load(f)
        return float(d['x']), float(d['y']), float(d.get('z', 0.0))
    except Exception:
        return None
