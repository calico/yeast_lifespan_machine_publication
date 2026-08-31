"""Render fake camera frames from a DXF drawing of the device.

The mocked PCO camera normally returns a random crop of the *astronaut* sample
image, which bears no relation to the stage position. This module lets it instead
render the sub-region of the real device CAD drawing (``resources/device.dxf``)
that the camera is currently looking at, so mock acquisitions visually track
stage movement.

Design notes
------------
* DXF drawing units are microns and share the stage origin, so a stage position
  ``(x, y)`` in microns maps directly onto DXF coordinates (see the env knobs
  below to tweak scale/offset).
* The camera is *centered* on the stage coordinates. The field of view spans
  ``n_pixels * PIXEL_SIZE_UM`` microns (default 0.16125 um/px -> ~330 um at
  2048 px).
* The device geometry is almost entirely whole-device INSERT blocks (some
  containing thousands of ACIS ``REGION`` solids that the matplotlib backend
  cannot draw and takes minutes to even attempt). Rendering DXF entities per
  frame is therefore unusable. Instead we **pre-bake** the drawing once into flat
  polylines (INSERTs exploded, ACIS solids dropped) plus a per-polyline bounding
  box, cache that to disk, and per frame rasterise only the polylines that
  intersect the FOV with Pillow (~10-30 ms/frame). Startup then just unpickles
  the cache (sub-second) and needs neither ``ezdxf`` nor the DXF file.
* Everything is best-effort: if the geometry is unavailable (no cache and no
  ``ezdxf``/DXF, or no stage position written yet), ``render_fov`` returns
  ``None`` and the caller falls back to the legacy astronaut image.

Environment overrides
---------------------
* ``MOCK_YLM_DXF``               - path to the DXF (default: resources/device.dxf)
* ``MOCK_YLM_PIXEL_SIZE``        - microns per pixel (default 6.45/40 = 0.16125)
* ``MOCK_YLM_DXF_UNITS_PER_UM``  - DXF units per micron (default 1.0)
* ``MOCK_YLM_DXF_OFFSET_UM``     - "x,y" micron offset CAD<->stage (default 0,0)
* ``MOCK_YLM_CAMERA_ROTATION``   - camera rotation in degrees (default 0)
* ``MOCK_YLM_DXF_FEATURE_LEVEL`` - feature/background contrast, uint16 (default 50000)
* ``MOCK_YLM_DXF_INVERT``        - dark features on bright field (default on; brightfield)
* ``MOCK_YLM_DXF_BACKGROUND_LEVEL`` - background level for inverted mode (default 52000)
* ``MOCK_YLM_DXF_NOISE``         - uniform additive noise 0..N (default 10000)
* ``MOCK_YLM_DXF_LINE_THICKEN``  - stroke width in pixels (default 3)
"""

import os
import pickle
import hashlib
import logging
import tempfile

import numpy as np

log = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DXF = os.path.normpath(os.path.join(_HERE, os.pardir, 'resources', 'device.dxf'))

DXF_PATH = os.environ.get('MOCK_YLM_DXF', _DEFAULT_DXF)
PIXEL_SIZE_UM = float(os.environ.get('MOCK_YLM_PIXEL_SIZE', 6.45 / 40))  # 0.16125
DXF_UNITS_PER_UM = float(os.environ.get('MOCK_YLM_DXF_UNITS_PER_UM', 1.0))
CAMERA_ROTATION_DEG = float(os.environ.get('MOCK_YLM_CAMERA_ROTATION', 0))

# Contrast (uint16) between features and background. In inverted (brightfield)
# mode features are drawn this far *below* the background; otherwise this far
# *above* black. ~10x the additive-noise mean so features read clearly.
FEATURE_LEVEL = int(os.environ.get('MOCK_YLM_DXF_FEATURE_LEVEL', 50000))
# Brightfield look: dark features on a bright field (default). Set to 0/false for
# the inverse (bright features on black).
INVERT = os.environ.get('MOCK_YLM_DXF_INVERT', '1').lower() not in ('0', 'false', 'no')
# Background (uint16) for inverted mode. Kept below uint16 max so background +
# noise cannot overflow.
BACKGROUND_LEVEL = int(os.environ.get('MOCK_YLM_DXF_BACKGROUND_LEVEL', 52000))
# Uniform additive sensor noise (0..NOISE_MAX), applied here so a bright
# background does not overflow (the caller adds none for the DXF path).
NOISE_MAX = max(0, int(os.environ.get('MOCK_YLM_DXF_NOISE', 10000)))
# Stroke width in pixels; CAD strokes are ~1 px at 40x and hard to see otherwise.
LINE_WIDTH_PX = max(1, int(os.environ.get('MOCK_YLM_DXF_LINE_THICKEN', 9)))

# ACIS solids the drawing tooling cannot rasterise: they render nothing but are
# pathologically slow to process. Dropped when flattening the drawing.
_SKIP_TYPES = frozenset({'REGION', '3DSOLID', 'BODY', 'SURFACE', 'ACAD_PROXY_ENTITY'})
# Bump when the cached geometry format/contents change, to invalidate old caches.
_CACHE_VER = 4


def _parse_offset():
    raw = os.environ.get('MOCK_YLM_DXF_OFFSET_UM', '0,0')
    try:
        x, y = (float(v) for v in raw.split(','))
        return x, y
    except Exception:
        return 0.0, 0.0


OFFSET_UM = _parse_offset()


class DxfScene:
    def __init__(self, path=DXF_PATH):
        self.path = path
        self.enabled = False
        # Flat polyline geometry (device microns) + per-polyline bounding boxes.
        self._pts = None      # (M, 2) float32, all polyline vertices concatenated
        self._offs = None     # (K + 1,) int64 offsets into _pts
        self._bx0 = self._by0 = self._bx1 = self._by1 = None  # (K,) float32
        try:
            self._load()
            self.enabled = self._offs is not None and len(self._offs) > 1
        except Exception as e:
            log.warning('DXF mock scene disabled (%s): %s', path, e)

    # -- loading / geometry cache --------------------------------------------
    def _file_sig(self):
        """Content hash of the DXF, so a cached bake stays valid across
        machines/checkouts (mtime would not) and rebuilds only if the DXF
        actually changes."""
        h = hashlib.sha1()
        with open(self.path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    def _cache_paths(self):
        # Prefer next to the DXF (survives restarts, can be committed for an
        # instant first start); fall back to a temp copy if that dir is
        # read-only (e.g. a read-only image layer).
        key = hashlib.sha1(os.path.abspath(self.path).encode()).hexdigest()[:16]
        return [
            self.path + '.geomcache.pkl',
            os.path.join(tempfile.gettempdir(), f'ylm_dxf_geom_{key}.pkl'),
        ]

    def _load(self):
        sig = self._file_sig()
        if self._load_cache(sig):
            return
        self._bake(sig)

    def _load_cache(self, sig):
        for cache in self._cache_paths():
            if not os.path.exists(cache):
                continue
            try:
                with open(cache, 'rb') as f:
                    d = pickle.load(f)
                if d.get('sig') == sig and d.get('ver') == _CACHE_VER:
                    self._pts = d['pts']
                    self._offs = d['offs']
                    self._bx0, self._by0 = d['bx0'], d['by0']
                    self._bx1, self._by1 = d['bx1'], d['by1']
                    return True
            except Exception:
                pass
        return False

    def _iter_primitives(self, entities):
        """Recursively expand INSERTs into WCS primitives, dropping ACIS solids
        the drawing tooling cannot handle."""
        for e in entities:
            t = e.dxftype()
            if t in _SKIP_TYPES:
                continue
            if t == 'INSERT':
                try:
                    yield from self._iter_primitives(e.virtual_entities())
                except Exception:
                    pass
            else:
                yield e

    def _bake(self, sig):
        """One-time: flatten the DXF to polylines + bboxes and cache to disk."""
        import ezdxf  # only needed to build the cache, never to load it
        from ezdxf import disassemble
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        log.warning('Baking DXF geometry cache for %s (one-time)...', self.path)
        doc = ezdxf.readfile(self.path)
        msp = doc.modelspace()

        chunks, offs, bx0, by0, bx1, by1 = [], [0], [], [], [], []
        total = 0
        for prim in disassemble.to_primitives(self._iter_primitives(msp)):
            try:
                verts = prim.vertices()
            except Exception:
                continue
            arr = np.asarray([(v.x, v.y) for v in verts], dtype=np.float32)
            if arr.shape[0] < 2 or not np.isfinite(arr).all():
                continue
            chunks.append(arr)
            total += arr.shape[0]
            offs.append(total)
            bx0.append(arr[:, 0].min()); by0.append(arr[:, 1].min())
            bx1.append(arr[:, 0].max()); by1.append(arr[:, 1].max())

        self._pts = (np.vstack(chunks) if chunks
                     else np.empty((0, 2), dtype=np.float32))
        self._offs = np.asarray(offs, dtype=np.int64)
        self._bx0 = np.asarray(bx0, dtype=np.float32)
        self._by0 = np.asarray(by0, dtype=np.float32)
        self._bx1 = np.asarray(bx1, dtype=np.float32)
        self._by1 = np.asarray(by1, dtype=np.float32)

        payload = {'sig': sig, 'ver': _CACHE_VER, 'pts': self._pts,
                   'offs': self._offs, 'bx0': self._bx0, 'by0': self._by0,
                   'bx1': self._bx1, 'by1': self._by1}
        for cache in self._cache_paths():
            try:
                with open(cache, 'wb') as f:
                    pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                break
            except Exception as e:  # pragma: no cover
                log.warning('Could not write DXF geometry cache %s: %s', cache, e)

    # -- rendering ------------------------------------------------------------
    def render_fov(self, h_px, w_px):
        """Return a ``(h_px, w_px)`` uint16 view of the device at the current
        stage position, or ``None`` to signal the caller to fall back."""
        if not self.enabled:
            return None
        from .mocked_stage_bridge import read_position
        pos = read_position()
        if pos is None:
            return None
        from PIL import Image, ImageDraw

        cx = (pos[0] + OFFSET_UM[0]) * DXF_UNITS_PER_UM
        cy = (pos[1] + OFFSET_UM[1]) * DXF_UNITS_PER_UM
        hw = (w_px * PIXEL_SIZE_UM * DXF_UNITS_PER_UM) / 2.0
        hh = (h_px * PIXEL_SIZE_UM * DXF_UNITS_PER_UM) / 2.0
        x0, x1, y0, y1 = cx - hw, cx + hw, cy - hh, cy + hh

        # Vectorised bbox filter: which polylines intersect the FOV.
        keep = ~((self._bx1 < x0) | (self._bx0 > x1)
                 | (self._by1 < y0) | (self._by0 > y1))
        idxs = np.nonzero(keep)[0]

        img = Image.new('L', (w_px, h_px), 0)
        if idxs.size:
            draw = ImageDraw.Draw(img)
            sx = w_px / (x1 - x0)
            sy = h_px / (y1 - y0)
            pts = self._pts
            offs = self._offs
            for i in idxs:
                seg = pts[offs[i]:offs[i + 1]]
                xs = (seg[:, 0] - x0) * sx
                ys = (y1 - seg[:, 1]) * sy  # image row 0 = top (max y)
                coords = list(zip(xs.tolist(), ys.tolist()))
                draw.line(coords, fill=255, width=LINE_WIDTH_PX, joint='curve')

        # PIL 'L' gives 0..255 feature coverage (anti-aliased edges kept).
        coverage = np.asarray(img, dtype=np.float32) / 255.0
        if INVERT:
            base = BACKGROUND_LEVEL - coverage * FEATURE_LEVEL  # dark on bright
        else:
            base = coverage * FEATURE_LEVEL                     # bright on black
        if NOISE_MAX:
            base = base + np.random.randint(0, NOISE_MAX + 1, size=base.shape)
        gray = np.clip(base, 0, 65535).astype(np.uint16)
        k = int(round(CAMERA_ROTATION_DEG / 90.0)) % 4
        if k:
            gray = np.ascontiguousarray(np.rot90(gray, k))
        return gray


_SCENE = None


def get_scene():
    """Lazily build (and cache) the module-level scene singleton."""
    global _SCENE
    if _SCENE is None:
        _SCENE = DxfScene()
    return _SCENE


def cache_is_ready(path=DXF_PATH):
    """True if a usable on-disk geometry cache already exists for ``path``.

    Lets callers show a "preparing..." message only when a (slow) first-run bake
    is actually about to happen.
    """
    try:
        scene = DxfScene.__new__(DxfScene)
        scene.path = path
        return any(os.path.exists(c) for c in scene._cache_paths())
    except Exception:
        return False


def prepare_scene():
    """Eagerly build/load the scene, baking the geometry cache if needed.

    The first frame render otherwise triggers a one-time DXF bake that can take
    tens of seconds — long enough to time out the first acquisition action on a
    fresh machine. Call this during setup (before any timed hardware task) so the
    bake, and its on-disk cache, happens up front. Best-effort; returns the scene.
    """
    return get_scene()
