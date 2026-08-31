"""Helpers wrapping yeast_lifespan_machine's ImageStore for the process package.

Depends on three underscore-prefixed names from
``yeast_lifespan_machine.utils.image_store`` — ``_img_relative_path``,
``TiffImageStore._find_bucket`` and ``TiffImageStore._cached_bucket``.
If YLM renames or removes these, pin the YLM version or upstream public
wrappers.

The new ImageStore is 7-D ``(M, P_per_M, T, Z, C, Y, X)``. tetrad_processor
keeps using flat ``pos_idx`` everywhere; callers split with
``m, p = divmod(pos_idx, POSITIONS_PER_CHANNEL)`` at the indexing site.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import numpy as np

from yeast_lifespan_machine.utils.image_store import (
    POSITIONS_PER_CHANNEL,
    ImageStore,
    TiffImageStore,
    _img_relative_path,
)


class _ExperimentConfigStub:
    """Quacks like ``ylm.db.models.ExperimentConfig`` for ``TiffImageStore``.

    Lets the multiprocessing pipeline pre-fetch the DB-derived bits in the
    parent process and pass them to workers without pickling a Django model.
    """

    def __init__(
        self,
        experiment_shape=None,
        channel_names=None,
        img_to_bool=None,
        camera_rotation=None,
        pixel_size=None,
        scope_name=None,
    ):
        if experiment_shape is not None:
            num_p, num_z, num_c, num_t = experiment_shape
        else:
            num_p = num_z = num_c = num_t = None
        self.num_positions = num_p
        self.num_z_planes = num_z
        self.num_channels = num_c
        self.num_timepoints = num_t
        self._channel_names = channel_names
        self._img_to_bool = img_to_bool
        self.scope = SimpleNamespace(
            camera_rotation=camera_rotation,
            pixel_size=pixel_size,
            name=scope_name,
        )

    def get_img_to_bool(self):
        if self._img_to_bool is None:
            raise RuntimeError(
                "img_to_bool not provided to _ExperimentConfigStub; "
                "pass it explicitly or use a real ExperimentConfig."
            )
        return self._img_to_bool

    def get_img_names(self):
        if self._channel_names is None:
            raise RuntimeError(
                "channel_names not provided to _ExperimentConfigStub; "
                "pass them explicitly or use a real ExperimentConfig."
            )
        return self._channel_names


def open_store(
    experiment_name: str,
    *,
    bucket: str | None = None,
    experiment_shape=None,
    channel_names=None,
    img_to_bool=None,
    camera_rotation=None,
    raw_dir: str | None = None,
    source: str = "tiff",
    **kw: Any,
) -> ImageStore:
    """Construct a local-only ImageStore matching the old ImageLoader call sites.

    Defaults to ``source="tiff"`` because the pipeline reads raw per-image
    TIFFs; the zarr backend doesn't expose ``img_to_bool`` or ``channel_names``
    that downstream callers depend on.

    The public release reads images from the local raw directory only, so this
    disables both the SSH LAN probe (``ssh_host=None``) and the GCS fallback.
    ``bucket`` is accepted for signature compatibility with the old call sites
    but is ignored (no cloud access).
    """
    # Build the stub only when we have enough pre-fetched bits to satisfy
    # everything TiffImageStore might lazily ask for. Otherwise fall back to
    # a real DB query so partial pre-fetches don't trip later attribute access.
    if (
        experiment_shape is not None
        and channel_names is not None
        and img_to_bool is not None
    ):
        experiment_config = _ExperimentConfigStub(
            experiment_shape=experiment_shape,
            channel_names=channel_names,
            img_to_bool=img_to_bool,
            camera_rotation=camera_rotation,
        )
    else:
        experiment_config = None

    store = ImageStore.from_experiment(
        experiment_name,
        source=source,
        raw_dir=raw_dir,
        gcs_buckets=None,
        ssh_host=None,
        experiment_config=experiment_config,
        **kw,
    )
    # Force local-only reads. TiffImageStore.__init__ does
    # ``gcs_buckets = gcs_buckets or _default_raw_buckets()``, so a passed ``[]``
    # is overridden by the default bucket list — clear it after construction so
    # the ``if self.gcs_buckets:`` guard in ``_load_single`` never probes GCS.
    if isinstance(store, TiffImageStore):
        store.gcs_buckets = []
        store._cached_bucket = None
    return store


def _as_index_list(idx, dim_size):
    if isinstance(idx, slice):
        return list(range(*idx.indices(dim_size)))
    if isinstance(idx, (int, np.integer)):
        return [int(idx)]
    return [int(i) for i in idx]


def local_paths_for(
    experiment_name: str,
    raw_dir: str,
    pos_idx,
    t_idx,
    z_idx,
    c_idx,
    *,
    channel_names,
    img_to_bool=None,
) -> np.ndarray:
    """Return an object-array of absolute TIFF paths.

    Replaces the legacy ``loader.local_paths[pos_idx, t_idx, z_idx, c_idx]``
    and ``ImagePaths(...)[...]`` lookups. Output shape matches the lengths
    of each (possibly-slice) index, in PTZC order. Entries for images that
    are not expected (per ``img_to_bool``, if supplied) are ``None``.
    """
    # Derive the true per-dimension sizes so that full slices (``slice(None)``,
    # from omitted indexes) expand to the real extents rather than a huge
    # placeholder. ``img_to_bool`` is (P, Z, C, T); fall back to channel_names /
    # a large default only for dims it doesn't cover.
    if img_to_bool is not None:
        p_size, z_size, c_size, t_size = img_to_bool.shape
    else:
        p_size = t_size = z_size = 10_000
        c_size = len(channel_names)

    p_list = _as_index_list(pos_idx, p_size)
    t_list = _as_index_list(t_idx, t_size)
    z_list = _as_index_list(z_idx, z_size)
    c_list = _as_index_list(c_idx, c_size)

    out = np.empty((len(p_list), len(t_list), len(z_list), len(c_list)), dtype=object)
    for pi, p in enumerate(p_list):
        for ti, t in enumerate(t_list):
            for zi, z in enumerate(z_list):
                for ci, c in enumerate(c_list):
                    if img_to_bool is not None and not img_to_bool[p, z, c, t]:
                        out[pi, ti, zi, ci] = None
                        continue
                    c_name = channel_names[c][1]
                    rel = _img_relative_path(experiment_name, p, t, z, c_name)
                    out[pi, ti, zi, ci] = os.path.join(raw_dir, rel)
    return out


def discover_bucket(
    experiment_name: str,
    *,
    channel_names=None,
    img_to_bool=None,
    experiment_shape=None,
    camera_rotation=None,
) -> str | None:
    """Return the GCS bucket name holding ``experiment_name``'s raw images.

    Replaces the old cloud ``ImageLoader`` bucket lookup by probing the
    configured raw buckets for image (0, 0, 0, 0). Uses
    ``TiffImageStore._find_bucket`` / ``_cached_bucket`` directly.
    """
    store = open_store(
        experiment_name,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
        camera_rotation=camera_rotation,
    )
    assert isinstance(store, TiffImageStore)
    first_channel = store.channel_names[0][1]
    rel = _img_relative_path(experiment_name, 0, 0, 0, first_channel)
    store._find_bucket(rel)
    return store._cached_bucket
