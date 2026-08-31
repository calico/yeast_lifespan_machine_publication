"""
Router for YLM experiment configuration endpoints.

Provides endpoints for:
- Listing available scopes and imaging channels
- Creating / updating / deleting experiments
- Imaging schedule visualization
- Microfluidics interventions (valve & pressure changes)
- Metadata entry (strain, media, culture)
- Chip design management
- Recipe listing
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
import datetime

import pandas as pd
import numpy as np

from yeast_lifespan_machine.database.sqlalchemy import get_session

from ..models import (
    ScopeInfo,
    ImagingChannelInfo,
    StandardExperimentRequest,
    ExperimentResponse,
    ExperimentDetail,
    ErrorResponse,
    InterventionItem,
    MicrofluidicsInfo,
    PressureChangeRequest,
    ValveChangeRequest,
    MetadataEntryRequest,
    MetadataChannelInfo,
    ChipDesignRequest,
)
from ..services import experiment_setup_service


router = APIRouter(prefix="/api/experiment_setup", tags=["experiment_setup"])


@router.get("/scopes", response_model=List[ScopeInfo])
async def list_scopes(session: AsyncSession = Depends(get_session)):
    """
    List all available microscope scopes.

    Returns information about each scope including:
    - Name
    - Magnification
    - Number of positions per channel
    """
    try:
        rows = await experiment_setup_service.list_scopes(session)
        return [ScopeInfo(**r) for r in rows]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving scopes: {str(e)}")


@router.get("/scopes/{scope_name}/channels", response_model=List[ImagingChannelInfo])
async def list_imaging_channels(
    scope_name: str, session: AsyncSession = Depends(get_session)
):
    """
    List all imaging channels available for a specific scope.

    Args:
        scope_name: Name of the scope (e.g., 'YLM1-Green')

    Returns:
        List of imaging channels with their properties
    """
    try:
        rows = await experiment_setup_service.list_imaging_channels(session, scope_name)
        return [ImagingChannelInfo(**r) for r in rows]
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Scope '{scope_name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving channels: {str(e)}")


@router.post("/experiments/standard", response_model=ExperimentResponse)
async def create_standard_experiment(
    request: StandardExperimentRequest,
    session: AsyncSession = Depends(get_session),
):
    """
    Create a standard lifespan experiment.

    This is a simplified endpoint for creating typical lifespan experiments with:
    - Brightfield imaging at every timepoint
    - Optional fluorescence imaging (single or multiple channels) every N timepoints
    - Staggered fluorescence by microfluidic channel (optional)
    - Standard z-stack configuration

    Supports multiple fluorescence channels (e.g., BF + GFP + mCherry).
    """
    try:
        from yeast_lifespan_machine.utils.experiment_config_builder_async import (
            ExperimentConfigBuilderAsync,
        )

        chip_date = None
        if request.chip_date_made:
            chip_date = datetime.datetime.strptime(
                request.chip_date_made, "%Y-%m-%d"
            ).date()

        fluorescence_channels_to_add = _resolve_fluorescence_channels(request)

        builder = ExperimentConfigBuilderAsync().set_name(request.name)
        if request.owner_email:
            builder.set_owner(request.owner_email)

        await builder.set_scope(session, request.scope_name)
        builder.set_chip(
            request.chip_name,
            n_channels=request.num_channels,
            date_made=chip_date,
        )
        builder.set_timepoints(
            request.num_timepoints, interval_minutes=request.interval_minutes
        )
        builder.set_z_stack(
            num_slices=request.num_z_slices, range_um=request.z_range_um
        )

        await builder.add_imaging_channel(
            session, "BF", all_timepoints=True,
            image_mf_channels=request.bf_mf_channels or "all",
        )
        fluo_mf_map = request.fluorescence_mf_channels or {}
        for fluo_channel in fluorescence_channels_to_add:
            mf_channels = fluo_mf_map.get(fluo_channel, "all") or "all"
            await builder.add_imaging_channel(
                session, fluo_channel,
                every_n_timepoints=request.fluorescence_interval,
                stagger_by_channel=request.stagger_fluorescence,
                image_mf_channels=mf_channels,
            )

        if request.skip_positions:
            builder.skip_positions(request.skip_positions)
        if request.skip_channels:
            builder.skip_channels(request.skip_channels)

        summary = await builder.build(session, dry_run=request.dry_run)

        return ExperimentResponse(
            name=request.name,
            scope=summary["scope_name"],
            chip=summary["chip_name"],
            num_channels=request.num_channels,
            num_timepoints=request.num_timepoints,
            num_positions=summary["num_positions"],
            num_z_planes=summary["num_z_planes"],
            num_imaging_channels=summary["num_imaging_channels"],
            total_images=summary["total_images"],
            created=not request.dry_run,
            message=(
                "Dry-run mode: preview only"
                if request.dry_run
                else "Experiment created successfully"
            ),
        )

    except NoResultFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Validation error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating experiment: {str(e)}")


def _resolve_fluorescence_channels(request: StandardExperimentRequest) -> list[str]:
    """Pick the fluorescence channel list from the request, preserving the
    deprecated `fluorescence_channel` (single, str) backwards-compatibility."""
    if not request.include_fluorescence:
        return []
    if request.fluorescence_channels:
        return list(request.fluorescence_channels)
    if request.fluorescence_channel:
        return [request.fluorescence_channel]
    return ["GFP"]


@router.put("/experiments/{name}", response_model=ExperimentResponse)
async def update_experiment(
    name: str,
    request: StandardExperimentRequest,
    session: AsyncSession = Depends(get_session),
):
    """Rebuild an existing experiment's imaging configuration in place.

    Preserves metadata, status logs, interventions, and processing records.
    Only allowed before acquisition has started.
    The request name field is ignored — the URL name is used.
    """
    try:
        from yeast_lifespan_machine.utils.experiment_config_builder_async import (
            ExperimentConfigBuilderAsync,
        )

        chip = await experiment_setup_service.prepare_experiment_for_update(
            session, name,
            requested_chip_name=request.chip_name,
            requested_chip_date_made=request.chip_date_made,
            requested_n_channels=request.num_channels,
        )

        fluorescence_channels_to_add = _resolve_fluorescence_channels(request)

        builder = ExperimentConfigBuilderAsync().set_name(name)
        if request.owner_email:
            builder.set_owner(request.owner_email)

        await builder.set_scope(session, request.scope_name)
        builder.set_chip(
            chip["name"], n_channels=chip["n_channels"], date_made=chip["date_made"],
        )
        builder.set_timepoints(
            request.num_timepoints, interval_minutes=request.interval_minutes
        )
        builder.set_z_stack(
            num_slices=request.num_z_slices, range_um=request.z_range_um
        )

        await builder.add_imaging_channel(
            session, "BF", all_timepoints=True,
            image_mf_channels=request.bf_mf_channels or "all",
        )
        fluo_mf_map = request.fluorescence_mf_channels or {}
        for fluo_channel in fluorescence_channels_to_add:
            mf_channels = fluo_mf_map.get(fluo_channel, "all") or "all"
            await builder.add_imaging_channel(
                session, fluo_channel,
                every_n_timepoints=request.fluorescence_interval,
                stagger_by_channel=request.stagger_fluorescence,
                image_mf_channels=mf_channels,
            )

        if request.skip_positions:
            builder.skip_positions(request.skip_positions)
        if request.skip_channels:
            builder.skip_channels(request.skip_channels)

        summary = await builder.build(session, dry_run=request.dry_run)

        return ExperimentResponse(
            name=name,
            scope=summary["scope_name"],
            chip=summary["chip_name"],
            num_channels=request.num_channels,
            num_timepoints=request.num_timepoints,
            num_positions=summary["num_positions"],
            num_z_planes=summary["num_z_planes"],
            num_imaging_channels=summary["num_imaging_channels"],
            total_images=summary["total_images"],
            created=not request.dry_run,
            message=(
                "Dry-run mode: preview only"
                if request.dry_run
                else "Experiment updated successfully"
            ),
        )

    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except ValueError as e:
        # `prepare_experiment_for_update` raises ValueError for the "already
        # acquired" case (was a 409 in the original) and for the "no chip
        # specified, none on file" case (was a 500). Map both to 409 since
        # the message is the same client-actionable signal.
        if "already been acquired" in str(e):
            raise HTTPException(status_code=409, detail=str(e))
        raise HTTPException(status_code=400, detail=f"Validation error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating experiment: {str(e)}")


@router.get("/experiments", response_model=List[ExperimentDetail])
async def list_experiments(
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0),
    scope: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    session: AsyncSession = Depends(get_session),
):
    """List experiments with optional filtering."""
    try:
        rows = await experiment_setup_service.list_experiments_with_details(
            session, limit=limit, offset=offset, scope=scope, search=search,
        )
        return [ExperimentDetail(**r) for r in rows]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing experiments: {str(e)}")


@router.get("/experiments/{name}", response_model=ExperimentDetail)
async def get_experiment(name: str, session: AsyncSession = Depends(get_session)):
    """
    Get details of an existing experiment.

    Args:
        name: Experiment name

    Returns:
        Experiment details including configuration and metadata
    """
    try:
        row = await experiment_setup_service.get_experiment_detail(session, name)
        return ExperimentDetail(**row)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving experiment: {str(e)}")


@router.delete("/experiments/{name}")
async def delete_experiment(
    name: str,
    confirm: bool = Query(False, description="Confirmation required to delete"),
):
    """Delete an experiment configuration.

    Currently disabled: requires a Python-side cascade walk because Django's
    `on_delete=CASCADE` is emulated in the ORM rather than enforced as DB-level
    `ON DELETE CASCADE`. Tracked for a follow-up; punted from Phase 3d.
    """
    raise HTTPException(
        status_code=501,
        detail=(
            "DELETE temporarily disabled during SQLAlchemy migration: needs a "
            "transitive FK cascade since Django's CASCADE is Python-side only "
            "and the DB constraints reject the parent delete."
        ),
    )


# ── Schedule visualization ─────────────────────────────────────────


@router.get("/experiments/{name}/schedule")
async def get_experiment_schedule(
    name: str, session: AsyncSession = Depends(get_session)
):
    """Return the imaging schedule as heatmaps (MF channels x timepoints) per imaging channel."""
    try:
        return await experiment_setup_service.get_experiment_schedule(session, name)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


# ── Microfluidics interventions ────────────────────────────────────


@router.get("/experiments/{name}/microfluidics", response_model=MicrofluidicsInfo)
async def get_microfluidics_config(
    name: str, session: AsyncSession = Depends(get_session)
):
    """Get microfluidics controller configuration for an experiment's scope."""
    try:
        row = await experiment_setup_service.get_microfluidics_config(session, name)
        return MicrofluidicsInfo(**row)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.get("/experiments/{name}/interventions", response_model=List[InterventionItem])
async def list_interventions(
    name: str, session: AsyncSession = Depends(get_session)
):
    """List all scheduled interventions for an experiment."""
    try:
        rows = await experiment_setup_service.list_interventions(session, name)
        return [InterventionItem(**r) for r in rows]
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.post("/experiments/{name}/interventions/valve", response_model=InterventionItem)
async def schedule_valve_change(
    name: str,
    request: ValveChangeRequest,
    session: AsyncSession = Depends(get_session),
):
    """Schedule a valve state change for an experiment."""
    try:
        row = await experiment_setup_service.schedule_valve_change(
            session, name, request.time_minutes, request.valve_state_name,
        )
        return InterventionItem(**row)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.post("/experiments/{name}/interventions/pressure", response_model=InterventionItem)
async def schedule_pressure_change(
    name: str,
    request: PressureChangeRequest,
    session: AsyncSession = Depends(get_session),
):
    """Schedule a pressure regulator change for an experiment."""
    try:
        row = await experiment_setup_service.schedule_pressure_change(
            session,
            name,
            request.time_minutes,
            request.regulator_idx,
            request.pressure_psi,
        )
        return InterventionItem(**row)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.delete("/experiments/{name}/interventions/{intervention_id}")
async def delete_intervention(
    name: str,
    intervention_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Delete a scheduled intervention."""
    try:
        await experiment_setup_service.delete_intervention(
            session, name, intervention_id,
        )
        return {"message": f"Intervention {intervention_id} deleted"}
    except NoResultFound as e:
        kind = e.args[0][0] if e.args and isinstance(e.args[0], tuple) else None
        if kind == "intervention":
            raise HTTPException(
                status_code=404,
                detail=f"Intervention {intervention_id} not found",
            )
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


# ── Metadata ──────────────────────────────────────────────────────

SWITCHING_DESIGNS = ["MD008"]


@router.get("/experiments/{name}/metadata", response_model=list[MetadataChannelInfo])
async def get_metadata(name: str, session: AsyncSession = Depends(get_session)):
    """Get metadata (strain, media, culture) for all channels of an experiment."""
    try:

        from yeast_lifespan_machine.utils.metadata_entry.metadata_entry_async import check_metadata

        df = await check_metadata(session, name)
        rows = []
        for ch_num, row in df.iterrows():
            rows.append(MetadataChannelInfo(
                channel=int(ch_num),
                strain=row.get("strain"),
                media=row.get("media"),
                culture_id=int(row["culture_id"]) if row.get("culture_id") is not None and not np.isnan(row["culture_id"]) else None,
                culture_media=row.get("culture_media"),
                culture_od=float(row["culture_od"]) if row.get("culture_od") is not None and not np.isnan(row["culture_od"]) else None,
            ))
        return rows

    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except UserWarning:
        return []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.post("/experiments/{name}/metadata")
async def enter_metadata(
    name: str,
    request: MetadataEntryRequest,
    session: AsyncSession = Depends(get_session),
):
    """Enter metadata for an experiment's channels.

    Automatically uses enter_switch_experiment if the chip design is a
    switching design (e.g. MD008), otherwise uses enter_experiment_table.
    """
    try:

        from yeast_lifespan_machine.utils.metadata_entry.metadata_entry_async import (
            enter_experiment_table,
            enter_switch_experiment,
        )

        chip_design_row = await experiment_setup_service.get_chip_design(session, name)
        is_switching = (chip_design_row.get("design") or "") in SWITCHING_DESIGNS

        # Build DataFrame from request rows
        rows_dicts = [row.model_dump() for row in request.rows]
        df = pd.DataFrame(rows_dicts)

        if is_switching:
            # Rename columns to match enter_switch_experiment expectations
            # media_recipe_name -> media_a_recipe_name, etc.
            rename_map = {
                "media_recipe_name": "media_a_recipe_name",
                "media_date_made": "media_a_date_made",
                "media_creators_initials": "media_a_creators_initials",
                "media_measured_pH": "media_a_measured_pH",
            }
            df = df.rename(columns=rename_map)
            warnings = await enter_switch_experiment(
                session, df, name, overwrite_genotypes=request.overwrite_genotypes,
            )
        else:
            warnings = await enter_experiment_table(
                session, df, name, overwrite_genotypes=request.overwrite_genotypes,
            )

        result = {"ok": True, "message": f"Metadata entered for {len(request.rows)} channels"}
        if warnings:
            result["warnings"] = warnings
        return result

    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.get("/experiments/{name}/chip-design")
async def get_chip_design(name: str, session: AsyncSession = Depends(get_session)):
    """Get the chip design from the microfluidic chip's notes field."""
    try:
        row = await experiment_setup_service.get_chip_design(session, name)
        design = row["design"]
        return {
            "design": design,
            "is_switching": (design or "") in SWITCHING_DESIGNS,
        }
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")


@router.put("/experiments/{name}/chip-design")
async def set_chip_design(
    name: str,
    request: ChipDesignRequest,
    session: AsyncSession = Depends(get_session),
):
    """Set the design field in the microfluidic chip's notes JSON."""
    try:
        await experiment_setup_service.set_chip_design(session, name, request.design)
        return {
            "ok": True,
            "design": request.design,
            "is_switching": request.design in SWITCHING_DESIGNS,
        }
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment '{name}' not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.get("/recipes")
async def list_recipes(session: AsyncSession = Depends(get_session)):
    """List all available media recipes."""
    try:
        return await experiment_setup_service.list_recipes(session)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
