"""
Service for /api/experiment_setup endpoints.

Async SQLAlchemy version. Pairs with apis/routers/experiment_setup.py.
"""

import json
import logging
from datetime import date, datetime
from typing import Optional

import numpy as np
from sqlalchemy import delete as sa_delete, select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy.helpers import string_to_array
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ChannelLayout,
    DeviceLayout,
    ExperimentConfig,
    ExperimentImagingChannel,
    ImagingChannel,
    Intervention,
    InterventionType,
    MicrofluidicChip,
    MicrofluidicsControllerConfig,
    Recipe,
    Scope,
)

logger = logging.getLogger(__name__)


# ── Public service functions ────────────────────────────────────

async def list_scopes(session: AsyncSession) -> list[dict]:
    """Return scope name + magnification + positions_per_channel for every scope."""
    # Avoid importing acquisition.position_constants at module load — it pulls
    # in heavy hardware/imaging deps that aren't needed for unrelated services.
    from yeast_lifespan_machine.acquisition.position_constants import POSITION_OFFSETS

    rows = (await session.execute(
        select(Scope.name, Scope.mag).order_by(Scope.id)
    )).all()
    return [
        {
            "name": name,
            "magnification": mag,
            "positions_per_channel": len(POSITION_OFFSETS.get(mag, [])),
        }
        for name, mag in rows
    ]


async def list_imaging_channels(
    session: AsyncSession, scope_name: str
) -> list[dict]:
    """List imaging channels available for a specific scope.

    Mirrors the Django version's "green/red" name-substring shortcut.
    Raises NoResultFound when no scope matches.
    """
    lower = scope_name.lower()
    if "green" in lower:
        scope_filter = Scope.name.ilike("%green%")
    elif "red" in lower:
        scope_filter = Scope.name.ilike("%red%")
    else:
        scope_filter = Scope.name == scope_name

    scope_id = (await session.execute(
        select(Scope.id).where(scope_filter).limit(1)
    )).scalar_one_or_none()
    if scope_id is None:
        raise NoResultFound(f"Scope {scope_name!r} not found")

    rows = (await session.execute(
        select(
            ImagingChannel.name,
            ImagingChannel.description,
            ImagingChannel.settings,
        )
        .where(ImagingChannel.scope_id == scope_id)
    )).mappings().all()

    channels = []
    for r in rows:
        settings = None
        raw = r["settings"]
        if raw:
            try:
                settings = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                pass
        channels.append({
            "name": r["name"],
            # The Pydantic ImagingChannelInfo model exposes `wavelength` but
            # the SA model has no such column (Django's didn't either —
            # `getattr(channel, 'wavelength', None)` always returned None).
            "wavelength": None,
            "description": r["description"],
            "settings": settings,
        })
    return channels


async def list_recipes(session: AsyncSession) -> list[dict]:
    """Return [{name, pH}] for every recipe, ordered by name."""
    rows = (await session.execute(
        select(Recipe.name, Recipe.pH).order_by(Recipe.name)
    )).all()
    return [{"name": name, "pH": pH} for name, pH in rows]


async def list_experiments_with_details(
    session: AsyncSession,
    *,
    limit: int,
    offset: int,
    scope: Optional[str] = None,
    search: Optional[str] = None,
) -> list[dict]:
    """Return paginated experiment list rows shaped for ExperimentDetail.

    Follows the same field contract as the Django implementation: scope name
    + chip name/n_channels + counts + sorted imaging-channel names.
    """
    stmt = (
        select(
            ExperimentConfig.id,
            ExperimentConfig.name,
            ExperimentConfig.num_positions,
            ExperimentConfig.num_z_planes,
            ExperimentConfig.num_channels,
            ExperimentConfig.num_timepoints,
            ExperimentConfig.owner_email,
            ExperimentConfig.output_directory,
            ExperimentConfig.acquired,
            ExperimentConfig.processed,
            Scope.name.label("scope_name"),
            MicrofluidicChip.name.label("chip_name"),
            MicrofluidicChip.n_channels.label("chip_n_channels"),
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .outerjoin(
            MicrofluidicChip,
            ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id,
        )
    )
    if scope:
        stmt = stmt.where(Scope.name.ilike(f"%{scope}%"))
    if search:
        stmt = stmt.where(ExperimentConfig.name.ilike(f"%{search}%"))
    stmt = stmt.order_by(ExperimentConfig.id.desc()).offset(offset).limit(limit)

    rows = (await session.execute(stmt)).mappings().all()
    if not rows:
        return []

    exp_ids = [r["id"] for r in rows]
    img_names_by_exp = await _bulk_get_img_names(session, exp_ids)

    return [
        {
            "name": r["name"],
            "scope": r["scope_name"] or "Unknown",
            "chip": r["chip_name"] or "Unknown",
            "chip_n_channels": r["chip_n_channels"] or 0,
            "num_positions": r["num_positions"],
            "num_z_planes": r["num_z_planes"],
            "num_channels": r["num_channels"],
            "num_timepoints": r["num_timepoints"],
            "imaging_channels": [
                name for _c_idx, name in img_names_by_exp.get(r["id"], [])
            ],
            "owner_email": r["owner_email"],
            "output_directory": r["output_directory"],
            "acquired": r["acquired"],
            "processed": r["processed"],
        }
        for r in rows
    ]


async def get_experiment_detail(session: AsyncSession, name: str) -> dict:
    """Return full ExperimentDetail-shaped dict for one experiment.

    Raises NoResultFound when the experiment doesn't exist.
    """
    row = (await session.execute(
        select(
            ExperimentConfig.id,
            ExperimentConfig.name,
            ExperimentConfig.img_to_bool,
            ExperimentConfig.img_to_z_offset,
            ExperimentConfig.num_positions,
            ExperimentConfig.num_z_planes,
            ExperimentConfig.num_channels,
            ExperimentConfig.num_timepoints,
            ExperimentConfig.owner_email,
            ExperimentConfig.output_directory,
            ExperimentConfig.acquired,
            ExperimentConfig.processed,
            Scope.name.label("scope_name"),
            MicrofluidicChip.name.label("chip_name"),
            MicrofluidicChip.n_channels.label("chip_n_channels"),
            MicrofluidicChip.date_made.label("chip_date_made"),
            MicrofluidicChip.notes.label("chip_notes"),
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .outerjoin(
            MicrofluidicChip,
            ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    img_names = await _get_img_names(session, row["id"])

    z_range_um = None
    if row["img_to_z_offset"]:
        try:
            z_offsets = string_to_array(row["img_to_z_offset"])
            if z_offsets is not None and z_offsets.size > 0:
                z_range_um = float(np.max(z_offsets) - np.min(z_offsets))
        except Exception:
            pass

    chip_design = None
    if row["chip_notes"]:
        try:
            chip_design = json.loads(row["chip_notes"]).get("design")
        except (json.JSONDecodeError, AttributeError):
            pass

    fluorescence_mf_channels, skip_channels = _derive_mf_overrides(
        img_to_bool_text=row["img_to_bool"],
        chip_n_channels=row["chip_n_channels"],
        img_names=img_names,
    )

    return {
        "name": row["name"],
        "scope": row["scope_name"] or "Unknown",
        "chip": row["chip_name"] or "Unknown",
        "chip_n_channels": row["chip_n_channels"] or 0,
        "chip_date_made": (
            row["chip_date_made"].isoformat() if row["chip_date_made"] else None
        ),
        "chip_design": chip_design,
        "num_positions": row["num_positions"],
        "num_z_planes": row["num_z_planes"],
        "z_range_um": z_range_um,
        "num_channels": row["num_channels"],
        "num_timepoints": row["num_timepoints"],
        "imaging_channels": [name for _c_idx, name in img_names],
        "fluorescence_mf_channels": fluorescence_mf_channels,
        "skip_channels": skip_channels,
        "owner_email": row["owner_email"],
        "output_directory": row["output_directory"],
        "acquired": row["acquired"],
        "processed": row["processed"],
    }


async def get_experiment_schedule(session: AsyncSession, name: str) -> dict:
    """Return imaging-schedule heatmaps (M x T per imaging channel)."""
    row = (await session.execute(
        select(
            ExperimentConfig.id,
            ExperimentConfig.img_to_bool,
            MicrofluidicChip.n_channels.label("chip_n_channels"),
        )
        .select_from(ExperimentConfig)
        .outerjoin(
            MicrofluidicChip,
            ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    img_bool = string_to_array(row["img_to_bool"])  # (n_positions, Z, C, T)
    img_names = await _get_img_names(session, row["id"])
    n_positions, n_z, n_c, n_t = img_bool.shape

    chip_n_channels = row["chip_n_channels"] or 1
    n_p = n_positions // chip_n_channels if chip_n_channels else n_positions

    img_5d = img_bool.reshape(chip_n_channels, n_p, n_z, n_c, n_t)
    schedule_3d = img_5d.sum(axis=(1, 2))  # (M, C, T)

    channels = [
        {"name": ch_name, "heatmap": schedule_3d[:, c_idx, :].tolist()}
        for c_idx, ch_name in img_names
    ]
    return {
        "num_m": int(chip_n_channels),
        "num_t": int(n_t),
        "channels": channels,
    }


async def get_microfluidics_config(session: AsyncSession, name: str) -> dict:
    """Microfluidics controller configuration for an experiment's scope."""
    row = (await session.execute(
        select(
            MicrofluidicsControllerConfig.valve_named_states,
            MicrofluidicsControllerConfig.regulator_n_channels,
            MicrofluidicsControllerConfig.regulator_max_psi,
        )
        .select_from(ExperimentConfig)
        .join(Scope, ExperimentConfig.scope_id == Scope.id)
        .join(
            MicrofluidicsControllerConfig,
            MicrofluidicsControllerConfig.scope_id == Scope.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if row is None:
        # Distinguish "no experiment" from "experiment exists but scope has no
        # MFC config" — only the first is a 404 in the original code, but the
        # second wasn't reachable in practice (every scope has an MFC row).
        # Treat the joint absence as 404 to keep the contract simple.
        raise NoResultFound(f"Experiment {name!r} not found")

    return {
        "valve_named_states": json.loads(row["valve_named_states"]),
        "regulator_n_channels": row["regulator_n_channels"],
        "regulator_max_psi": row["regulator_max_psi"],
    }


async def list_interventions(session: AsyncSession, name: str) -> list[dict]:
    """Return all scheduled interventions for an experiment.

    The shape (id/type/time_minutes/details) matches InterventionItem; the
    `details` formatting mirrors the Django router exactly.
    """
    exp_id = (await session.execute(
        select(ExperimentConfig.id).where(ExperimentConfig.name == name)
    )).scalar_one_or_none()
    if exp_id is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    rows = (await session.execute(
        select(
            Intervention.id,
            Intervention.data,
            InterventionType.name.label("type_name"),
        )
        .select_from(Intervention)
        .outerjoin(
            InterventionType, Intervention.update_type_id == InterventionType.id
        )
        .where(Intervention.experiment_id == exp_id)
        .order_by(Intervention.id)
    )).mappings().all()

    items = []
    for r in rows:
        data = json.loads(r["data"])
        type_name = r["type_name"] or "unknown"
        time_min = int(data[0]) if data else 0
        if type_name == "change_valve":
            details = f"Valve → {data[1]}" if len(data) > 1 else ""
        elif type_name == "change_pressure":
            details = (
                f"Regulator {data[1]} → {data[2]} PSI" if len(data) > 2 else ""
            )
        else:
            details = str(data)
        items.append({
            "id": r["id"],
            "type": type_name,
            "time_minutes": time_min,
            "details": details,
        })
    return items


async def get_chip_design(session: AsyncSession, name: str) -> dict:
    """Return the chip's parsed `design` field (or None when unset).

    Caller computes is_switching from the returned design.
    """
    row = (await session.execute(
        select(MicrofluidicChip.notes.label("notes"))
        .select_from(ExperimentConfig)
        .outerjoin(
            MicrofluidicChip,
            ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    notes_raw = row["notes"]
    if not notes_raw:
        return {"design": None}
    try:
        notes = json.loads(notes_raw)
    except json.JSONDecodeError:
        notes = {}
    return {"design": notes.get("design")}


# ── Write endpoints ─────────────────────────────────────────────

async def prepare_experiment_for_update(
    session: AsyncSession,
    name: str,
    *,
    requested_chip_name: Optional[str],
    requested_chip_date_made: Optional[str],
    requested_n_channels: int,
) -> dict:
    """Pre-flight for PUT /experiments/{name}: validate state and swap chip.

    Mirrors the inline Django logic the PUT endpoint used to do before calling
    the builder:
      1. Fetch the experiment (404 on miss).
      2. Reject if already acquired (409 — `ValueError` for the router to map).
      3. Delete existing ExperimentImagingChannel links so the builder can
         recreate them cleanly.
      4. If a different chip is requested, find-or-create it and re-link it to
         the experiment.

    No commit; the caller's `builder.build()` flushes a single transaction.
    Returns the resolved chip's (name, n_channels, date_made) so the builder
    can `set_chip(...)` consistently.
    """
    exp = (await session.execute(
        select(ExperimentConfig)
        .where(ExperimentConfig.name == name)
        .limit(1)
    )).scalar_one_or_none()
    if exp is None:
        raise NoResultFound(f"Experiment {name!r} not found")
    if exp.acquired:
        raise ValueError(
            "Cannot edit an experiment that has already been acquired"
        )

    # Wipe existing imaging-channel links — the builder will recreate them.
    await session.execute(
        sa_delete(ExperimentImagingChannel)
        .where(ExperimentImagingChannel.experiment_id == exp.id)
    )

    # Resolve chip
    existing_chip: Optional[MicrofluidicChip] = None
    if exp.microfluidic_chip_id is not None:
        existing_chip = (await session.execute(
            select(MicrofluidicChip)
            .where(MicrofluidicChip.id == exp.microfluidic_chip_id)
            .limit(1)
        )).scalar_one_or_none()

    requested = (requested_chip_name or "").strip()
    if requested and (
        existing_chip is None or requested != existing_chip.name
    ):
        chip = (await session.execute(
            select(MicrofluidicChip)
            .where(MicrofluidicChip.name == requested)
            .limit(1)
        )).scalar_one_or_none()
        if chip is None:
            chip_date = (
                datetime.strptime(requested_chip_date_made, "%Y-%m-%d").date()
                if requested_chip_date_made
                else date.today()
            )
            chip = MicrofluidicChip(
                name=requested,
                n_channels=requested_n_channels,
                date_made=chip_date,
                wafer="",
                position="",
                notes="",
            )
            session.add(chip)
            await session.flush()
        exp.microfluidic_chip_id = chip.id
        await session.flush()
    else:
        chip = existing_chip

    if chip is None:
        raise ValueError(
            "Experiment has no microfluidic chip and no chip name was provided"
        )

    return {
        "name": chip.name,
        "n_channels": chip.n_channels,
        "date_made": chip.date_made,
    }


async def schedule_valve_change(
    session: AsyncSession,
    name: str,
    time_minutes: int,
    valve_state_name: str,
) -> dict:
    """Insert a `change_valve` Intervention row. Returns InterventionItem dict.

    Mirrors Django ExperimentConfig.schedule_valve_change(): validates the
    valve state name against the scope's MFC config, then deduplicates on
    (experiment, update_type, exact data string) — duplicate inserts are
    silently skipped (Django warned; in an HTTP context that's invisible
    anyway). Raises NoResultFound / ValueError on missing experiment / bad
    state name.
    """
    exp_row = (await session.execute(
        select(
            ExperimentConfig.id,
            MicrofluidicsControllerConfig.valve_named_states,
        )
        .select_from(ExperimentConfig)
        .join(Scope, ExperimentConfig.scope_id == Scope.id)
        .join(
            MicrofluidicsControllerConfig,
            MicrofluidicsControllerConfig.scope_id == Scope.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if exp_row is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    allowed = json.loads(exp_row["valve_named_states"])
    if valve_state_name not in allowed:
        raise ValueError(
            f"valve_state_name {valve_state_name!r} not in allowed states "
            f"{sorted(allowed)!r}"
        )

    type_id = await _get_intervention_type_id(session, "change_valve")
    data = json.dumps([time_minutes, valve_state_name])

    iv = await _get_or_create_intervention(
        session,
        experiment_id=exp_row["id"],
        update_type_id=type_id,
        data=data,
    )
    return {
        "id": iv.id,
        "type": "change_valve",
        "time_minutes": int(time_minutes),
        "details": f"Valve → {valve_state_name}",
    }


async def schedule_pressure_change(
    session: AsyncSession,
    name: str,
    time_minutes: int,
    regulator_idx: int,
    pressure_psi: float,
) -> dict:
    """Insert a `change_pressure` Intervention row. Returns InterventionItem dict.

    Mirrors Django ExperimentConfig.schedule_pressure_change(): validates
    regulator_idx in range and pressure within the regulator max PSI.
    """
    exp_row = (await session.execute(
        select(
            ExperimentConfig.id,
            MicrofluidicsControllerConfig.regulator_n_channels,
            MicrofluidicsControllerConfig.regulator_max_psi,
        )
        .select_from(ExperimentConfig)
        .join(Scope, ExperimentConfig.scope_id == Scope.id)
        .join(
            MicrofluidicsControllerConfig,
            MicrofluidicsControllerConfig.scope_id == Scope.id,
        )
        .where(ExperimentConfig.name == name)
    )).mappings().first()
    if exp_row is None:
        raise NoResultFound(f"Experiment {name!r} not found")

    n_channels = exp_row["regulator_n_channels"]
    max_psi = exp_row["regulator_max_psi"]
    if regulator_idx not in range(n_channels):
        raise ValueError(
            f"regulator_idx {regulator_idx} out of range [0, {n_channels})"
        )
    if not (0 <= pressure_psi <= max_psi):
        raise ValueError(
            f"pressure_psi {pressure_psi} out of range [0, {max_psi}]"
        )

    type_id = await _get_intervention_type_id(session, "change_pressure")
    data = json.dumps([time_minutes, regulator_idx, pressure_psi])

    iv = await _get_or_create_intervention(
        session,
        experiment_id=exp_row["id"],
        update_type_id=type_id,
        data=data,
    )
    return {
        "id": iv.id,
        "type": "change_pressure",
        "time_minutes": int(time_minutes),
        "details": f"Regulator {regulator_idx} → {pressure_psi} PSI",
    }


async def delete_intervention(
    session: AsyncSession, name: str, intervention_id: int
) -> None:
    """Delete an intervention by id, scoped to the named experiment.

    Raises NoResultFound("experiment") when the experiment doesn't exist,
    NoResultFound("intervention") when no matching intervention is found.
    Caller distinguishes by inspecting the exception args.
    """
    exp_id = (await session.execute(
        select(ExperimentConfig.id).where(ExperimentConfig.name == name)
    )).scalar_one_or_none()
    if exp_id is None:
        raise NoResultFound(("experiment", name))

    iv = (await session.execute(
        select(Intervention)
        .where(Intervention.id == intervention_id)
        .where(Intervention.experiment_id == exp_id)
        .limit(1)
    )).scalar_one_or_none()
    if iv is None:
        raise NoResultFound(("intervention", intervention_id))

    await session.delete(iv)
    await session.commit()


async def set_chip_design(
    session: AsyncSession, name: str, design: str
) -> dict:
    """Set `design` inside the experiment's chip.notes JSON. Returns {design}.

    Raises NoResultFound when the experiment doesn't exist; ValueError when
    the experiment has no microfluidic chip.
    """
    chip = (await session.execute(
        select(MicrofluidicChip)
        .select_from(ExperimentConfig)
        .join(
            MicrofluidicChip,
            ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id,
        )
        .where(ExperimentConfig.name == name)
    )).scalar_one_or_none()

    if chip is None:
        # Distinguish "no experiment" vs "experiment has no chip" by re-querying.
        exp_exists = (await session.execute(
            select(ExperimentConfig.id).where(ExperimentConfig.name == name)
        )).scalar_one_or_none()
        if exp_exists is None:
            raise NoResultFound(f"Experiment {name!r} not found")
        raise ValueError("Experiment has no microfluidic chip")

    try:
        notes = json.loads(chip.notes) if chip.notes else {}
    except json.JSONDecodeError:
        notes = {}
    notes["design"] = design
    chip.notes = json.dumps(notes)
    await session.commit()
    return {"design": design}


async def _get_intervention_type_id(session: AsyncSession, type_name: str) -> int:
    """Look up an InterventionType id by name; raise if not found.

    The two types we care about (`change_valve`, `change_pressure`) are
    seeded rows that have always existed — missing means a misconfigured DB.
    """
    type_id = (await session.execute(
        select(InterventionType.id).where(InterventionType.name == type_name)
    )).scalar_one_or_none()
    if type_id is None:
        raise NoResultFound(f"InterventionType {type_name!r} not found")
    return type_id


async def _get_or_create_intervention(
    session: AsyncSession,
    *,
    experiment_id: int,
    update_type_id: int,
    data: str,
) -> Intervention:
    """get_or_create on (experiment, update_type, data string) — same uniqueness
    contract as the Django version. Duplicates are returned, not re-inserted."""
    iv = (await session.execute(
        select(Intervention)
        .where(Intervention.experiment_id == experiment_id)
        .where(Intervention.update_type_id == update_type_id)
        .where(Intervention.data == data)
        .limit(1)
    )).scalar_one_or_none()
    if iv is not None:
        return iv
    iv = Intervention(
        experiment_id=experiment_id,
        update_type_id=update_type_id,
        data=data,
    )
    session.add(iv)
    await session.commit()
    await session.refresh(iv)
    return iv


# ── Internal helpers ────────────────────────────────────────────

async def _get_img_names(
    session: AsyncSession, experiment_id: int
) -> list[tuple[int, Optional[str]]]:
    """Return [(c_index, channel_name)] for an experiment, ordered by c_index."""
    rows = (await session.execute(
        select(ExperimentImagingChannel.c_index, ImagingChannel.name)
        .select_from(ExperimentImagingChannel)
        .outerjoin(
            ImagingChannel,
            ExperimentImagingChannel.imaging_channel_id == ImagingChannel.id,
        )
        .where(ExperimentImagingChannel.experiment_id == experiment_id)
        .order_by(ExperimentImagingChannel.c_index)
    )).all()
    return [(c_index, name) for c_index, name in rows]


async def _bulk_get_img_names(
    session: AsyncSession, experiment_ids: list[int]
) -> dict[int, list[tuple[int, Optional[str]]]]:
    """Same as `_get_img_names` but batched across many experiments."""
    if not experiment_ids:
        return {}
    rows = (await session.execute(
        select(
            ExperimentImagingChannel.experiment_id,
            ExperimentImagingChannel.c_index,
            ImagingChannel.name,
        )
        .select_from(ExperimentImagingChannel)
        .outerjoin(
            ImagingChannel,
            ExperimentImagingChannel.imaging_channel_id == ImagingChannel.id,
        )
        .where(ExperimentImagingChannel.experiment_id.in_(experiment_ids))
        .order_by(
            ExperimentImagingChannel.experiment_id,
            ExperimentImagingChannel.c_index,
        )
    )).all()
    grouped: dict[int, list[tuple[int, Optional[str]]]] = {}
    for exp_id, c_index, name in rows:
        grouped.setdefault(exp_id, []).append((c_index, name))
    return grouped


def _derive_mf_overrides(
    *,
    img_to_bool_text: str,
    chip_n_channels: Optional[int],
    img_names: list[tuple[int, Optional[str]]],
) -> tuple[Optional[dict[str, list[int]]], Optional[list[int]]]:
    """Reproduce the Django get_experiment endpoint's per-fluorescence override
    derivation: which MF channels are imaged for each fluo channel (only
    emitted if it differs from BF), plus globally-skipped MF channels."""
    if not img_to_bool_text or not chip_n_channels:
        return None, None
    try:
        img_bool = string_to_array(img_to_bool_text)  # (n_positions, Z, C, T)
        n_pos, n_z, n_c, n_t = img_bool.shape
        m = chip_n_channels
        if m <= 0 or n_pos % m != 0:
            return None, None
        n_p = n_pos // m
        img_5d = img_bool.reshape(m, n_p, n_z, n_c, n_t)
        active_mc = img_5d.sum(axis=(1, 2, 4)) > 0  # (M, C)

        skipped = [i + 1 for i in range(m) if not active_mc[i].any()]
        skip_channels: Optional[list[int]] = skipped or None

        bf_active: Optional[set[int]] = None
        for c_idx, ch_name in img_names:
            if ch_name == "BF":
                bf_active = {i + 1 for i in range(m) if active_mc[i, c_idx]}
                break

        fluo_map: dict[str, list[int]] = {}
        for c_idx, ch_name in img_names:
            if ch_name == "BF" or ch_name is None:
                continue
            ch_active = {i + 1 for i in range(m) if active_mc[i, c_idx]}
            if ch_active and (bf_active is None or ch_active != bf_active):
                fluo_map[ch_name] = sorted(ch_active)

        fluorescence_mf_channels = fluo_map or None
        return fluorescence_mf_channels, skip_channels
    except Exception:
        return None, None
