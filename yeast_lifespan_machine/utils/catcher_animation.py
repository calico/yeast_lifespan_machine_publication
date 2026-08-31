"""
Utilities for creating animations from ProcessedCatcher image stacks.

Handles multi-channel catchers with mixed BF and fluorescence channels,
where fluorescence may be imaged at lower temporal frequency than BF.
Fluorescence frames are forward-filled to match the BF timeline.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from yeast_lifespan_machine.analysis.processor_pipeline.utilities import convert_to_eight_bit
from yeast_lifespan_machine.utils import stack_utils, jupyter_utils

logger = logging.getLogger(__name__)

def ffill(arr):
    mask = np.isnan(arr)
    b = np.arange(len(arr))
    idx = np.where(~mask, b, 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return arr[idx]

def _forward_fill_indices(arr: np.ndarray) -> np.ndarray:
    """Build an index array that forward-fills fluorescence frames to match BF.
    """
    b = np.where(
    np.isin(
            np.arange(arr.shape[0]),
            np.where(arr)
        ),
        # if in arr, keep the index, else nan
        np.arange(arr.shape[0]),
        np.nan
    )
    ## replace first nan with 0
    b[0] = 0
    ## forward fill nans
    return ffill(b).astype(int)


def forward_fill_unimaged_frames(
    stack_tzcyx: np.ndarray,
    imaged_zct: np.ndarray,
) -> np.ndarray:
    """Forward-fill frames where a channel was not imaged.

    For each channel, timepoints where the channel was not imaged are replaced
    with the most recent timepoint where it was imaged. Preserves the input
    (T, Z, C, Y, X) shape and dtype — no z-projection, no 8-bit conversion.

    Args:
        stack_tzcyx: 5D stack (T, Z, C, Y, X).
        imaged_zct: Bool array (Z, C, T) marking imaged frames, e.g. from
            ``ProcessedCatcher.get_imaged_frames()``.

    Returns:
        A (T, Z, C, Y, X) array with sparse channels forward-filled. The input
        is returned unchanged when no channel needs filling.
    """
    n_c = stack_tzcyx.shape[2]
    imaged_ct = imaged_zct.any(axis=0)  # collapse Z → (C, T)

    needs_fill = [
        c for c in range(n_c)
        if imaged_ct[c].any() and not imaged_ct[c].all()
    ]
    if not needs_fill:
        return stack_tzcyx

    out = stack_tzcyx.copy()
    for c in needs_fill:
        fill = _forward_fill_indices(imaged_ct[c])  # (T,)
        out[:, :, c, :, :] = stack_tzcyx[fill, :, c, :, :]
    return out

def prepare_animation_stack(
    catcher,
    bf_z_index: int = None,
    fluorescence_z_method: str = "max",
    display_ranges: Optional[dict[str, tuple[int, int]]] = None,
    stack_tzcyx=None,
) -> np.ndarray:
    """Prepare a montaged TYX animation stack from a ProcessedCatcher.

    Args:
        catcher: A ProcessedCatcher ORM instance (must have .tif and .experiment).
        bf_z_index: Which z-slice to use for BF. Default -1 (last slice).
        fluorescence_z_method: How to combine z-slices for fluorescence channels.
            "max" for maximum projection (default), or an int for a specific slice.
        display_ranges: Optional dict mapping channel name to (min, max) for
            8-bit conversion. E.g. {"GFP": (200, 1000)}. Channels not listed
            use the full 16-bit range.

    Returns:
        3D numpy array (T, Y, X) suitable for create_animation_with_frame_index.
    """
    display_ranges = display_ranges or {}
    print(f"Display ranges: {display_ranges}")
    # Load stack and get channel info
    if stack_tzcyx is None:
        try:
            stack_tzcyx = catcher.load()
        except Exception:
            stack_tzcyx = catcher.load(tif=False)
    n_t, n_z, n_c, n_y, n_x = stack_tzcyx.shape

    channel_names = catcher.experiment.img_types  # ordered list of channel names
    assert len(channel_names) == n_c, (
        f"Channel count mismatch: {len(channel_names)} names vs {n_c} in stack"
    )

    imaged_frames = catcher.get_imaged_frames()
    cidxs_in_stack = np.where(imaged_frames.any(0).any(-1))[0]
    channel_names = [channel_names[i] for i in cidxs_in_stack]
    imaged_frames = imaged_frames[:, cidxs_in_stack, :]
    imaged_ct = imaged_frames.any(0)


    # Find BF channel (always imaged every frame)
    bf_idx = None
    for i, name in enumerate(channel_names):
        if name == "BF":
            bf_idx = i
            break

    if bf_idx is None:
        raise ValueError(f"No BF channel found. Channels: {channel_names}")

    n_bf_frames = int(imaged_ct[bf_idx].sum())
    logger.info(
        "Catcher %s: %d channels (%s), %d BF frames",
        catcher.id, n_c, ", ".join(channel_names), n_bf_frames,
    )

    # Process each channel
    processed_channels = []
    for c_idx, ch_name in enumerate(channel_names):
        ch_tzyx = stack_tzcyx[:, :, c_idx, :, :]  # (T, Z, Y, X)

        if ch_name == "BF":
            # Select z-slice for BF
            if bf_z_index is None:
                ## select the middle z-slice by default
                bf_z_index = n_z // 2
            z_idx = bf_z_index
            ch_tyx = ch_tzyx[:, z_idx, :, :]
        else:
            # Project fluorescence along z
            if isinstance(fluorescence_z_method, int):
                ch_tyx = ch_tzyx[:, fluorescence_z_method, :, :]
            else:
                ch_tyx = ch_tzyx.max(axis=1)

            # Forward-fill fluorescence to match BF timeline
            fill_indices = _forward_fill_indices(imaged_ct[c_idx])
            ch_tyx = ch_tyx[fill_indices]

        # Convert to 8-bit (default to data min/max if not specified)
        dmin, dmax = display_ranges.get(ch_name, (None, None))
        ch_tcyx = ch_tyx[:, None, :, :]  # add channel dim for convert_to_eight_bit
        if dmin is None:
            dmin = int(ch_tcyx.min())
        if dmax is None:
            dmax = int(ch_tcyx.max())
        ch_tcyx = convert_to_eight_bit(ch_tcyx, dmin, dmax)
        processed_channels.append(ch_tcyx)

    # Stack channels: (T, C, Y, X)
    stack_tcyx = np.concatenate(processed_channels, axis=1)

    # Montage: expects 5D (T, C/Z, C/Z, Y, X)
    stack_tzcyx_out = stack_tcyx[:, :, None, :, :]
    stack_tyx = stack_utils.montage_stack(stack_tzcyx_out)

    return stack_tyx


async def prepare_animation_stack_async(
    session,
    catcher_id: int,
    bf_z_index: Optional[int] = None,
    fluorescence_z_method: str = "max",
    display_ranges: Optional[dict[str, tuple[int, int]]] = None,
    stack_tzcyx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Async port of `prepare_animation_stack`.

    Same algorithm and return shape (T, Y, X). Replaces the Django
    ProcessedCatcher coupling with async SA queries + the viewer_service
    image loaders:
    - `catcher.load(...)` → `viewer_service._load_catcher_image`
      (cached, already applies `forward_fill_unimaged_frames`).
    - `catcher.experiment.img_types` → join through ExperimentImagingChannel.
    - `catcher.get_imaged_frames()` → `viewer_service._get_imaged_frames`.

    The viewer_service imports are deferred so this util module stays
    standalone at import time (catcher_animation lives in utils/, viewer
    lives under apis/ — the runtime use only matters when the API calls in).

    Raises sqlalchemy.exc.NoResultFound if the catcher doesn't exist.
    """
    from sqlalchemy import select
    from sqlalchemy.exc import NoResultFound

    from yeast_lifespan_machine.apis.services.viewer_service import (
        _get_imaged_frames,
        _get_img_names,
        _load_catcher_image,
    )
    from yeast_lifespan_machine.database.sqlalchemy.models import ProcessedCatcher

    display_ranges = display_ranges or {}

    exp_id = (await session.execute(
        select(ProcessedCatcher.experiment_id)
        .where(ProcessedCatcher.id == catcher_id)
    )).scalar_one_or_none()
    if exp_id is None:
        raise NoResultFound(f"ProcessedCatcher id={catcher_id} not found")

    if stack_tzcyx is None:
        stack_tzcyx = await _load_catcher_image(session, catcher_id)
    n_t, n_z, n_c, n_y, n_x = stack_tzcyx.shape

    img_names_pairs = await _get_img_names(session, exp_id)
    # ordered by c_index, mirrors the Django property order
    channel_names = [name for _, name in img_names_pairs]
    assert len(channel_names) == n_c, (
        f"Channel count mismatch: {len(channel_names)} names vs {n_c} in stack"
    )

    imaged_frames = await _get_imaged_frames(session, catcher_id)
    if imaged_frames is None:
        raise ValueError(
            f"No imaged_frames available for catcher {catcher_id} — cannot "
            "build animation"
        )

    cidxs_in_stack = np.where(imaged_frames.any(0).any(-1))[0]
    channel_names = [channel_names[i] for i in cidxs_in_stack]
    imaged_frames = imaged_frames[:, cidxs_in_stack, :]
    imaged_ct = imaged_frames.any(0)

    bf_idx = None
    for i, name in enumerate(channel_names):
        if name == "BF":
            bf_idx = i
            break
    if bf_idx is None:
        raise ValueError(f"No BF channel found. Channels: {channel_names}")

    n_bf_frames = int(imaged_ct[bf_idx].sum())
    logger.info(
        "Catcher %s: %d channels (%s), %d BF frames",
        catcher_id, n_c, ", ".join(channel_names), n_bf_frames,
    )

    processed_channels = []
    for c_idx, ch_name in enumerate(channel_names):
        ch_tzyx = stack_tzcyx[:, :, c_idx, :, :]  # (T, Z, Y, X)

        if ch_name == "BF":
            z_idx = bf_z_index if bf_z_index is not None else n_z // 2
            ch_tyx = ch_tzyx[:, z_idx, :, :]
        else:
            if isinstance(fluorescence_z_method, int):
                ch_tyx = ch_tzyx[:, fluorescence_z_method, :, :]
            else:
                ch_tyx = ch_tzyx.max(axis=1)
            # Per-channel forward-fill — redundant if the loader already
            # applied forward_fill_unimaged_frames, but harmless (the index
            # array degenerates to identity for fully-imaged channels).
            fill_indices = _forward_fill_indices(imaged_ct[c_idx])
            ch_tyx = ch_tyx[fill_indices]

        dmin, dmax = display_ranges.get(ch_name, (None, None))
        ch_tcyx = ch_tyx[:, None, :, :]
        if dmin is None:
            dmin = int(ch_tcyx.min())
        if dmax is None:
            dmax = int(ch_tcyx.max())
        ch_tcyx = convert_to_eight_bit(ch_tcyx, dmin, dmax)
        processed_channels.append(ch_tcyx)

    stack_tcyx = np.concatenate(processed_channels, axis=1)
    stack_tzcyx_out = stack_tcyx[:, :, None, :, :]
    stack_tyx = stack_utils.montage_stack(stack_tzcyx_out)
    return stack_tyx


def animate_catcher(
    catcher_id: int,
    save_path: Optional[str] = None,
    interval: int = 125,
    bf_z_index: int = -1,
    fluorescence_z_method: str = "max",
    display_ranges: Optional[dict[str, tuple[int, int]]] = None,
):
    """Create an animation for a ProcessedCatcher and optionally save it.

    Args:
        catcher_id: ProcessedCatcher database ID.
        save_path: If provided, save the animation as a GIF to this path.
            Defaults to "{catcher_id}.gif" if save_path is True-ish string.
        interval: Frame interval in milliseconds (default 125).
        bf_z_index: Which z-slice to use for BF (default -1, last).
        fluorescence_z_method: "max" for max projection or int for z-slice index.
        display_ranges: Dict mapping channel name to (min, max) for 8-bit
            conversion. E.g. {"GFP": (200, 1000)}.

    Returns:
        matplotlib FuncAnimation object.
    """
    import yeast_lifespan_machine as ylm

    catcher = ylm.db.models.ProcessedCatcher.objects.get(id=catcher_id)
    stack_tyx = prepare_animation_stack(
        catcher,
        bf_z_index=bf_z_index,
        fluorescence_z_method=fluorescence_z_method,
        display_ranges=display_ranges,
    )

    anim = jupyter_utils.create_animation_with_frame_index(stack_tyx, interval=interval)

    if save_path:
        out = Path(save_path) if isinstance(save_path, str) else Path(f"{catcher_id}.gif")
        anim.save(str(out), writer="pillow")
        logger.info("Saved animation to %s", out)

    return anim
