"""
Pydantic models for FastAPI request/response validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field
import datetime


class ScopeInfo(BaseModel):
    """Information about a microscope scope."""
    name: str
    magnification: int
    positions_per_channel: int


class ImagingChannelInfo(BaseModel):
    """Information about an imaging channel."""
    name: str
    wavelength: Optional[str] = None
    description: Optional[str] = None
    settings: Optional[dict] = None


class StandardExperimentRequest(BaseModel):
    """Request to create a standard lifespan experiment."""
    name: str = Field(..., description="Experiment name (YYYYMMDD_ExperimentName format)")
    scope_name: str = Field(..., description="Scope name (e.g., 'YLM1-Green')")
    chip_name: str = Field(..., description="Chip name (e.g., 'DV501')")
    num_channels: int = Field(24, description="Number of microfluidic channels", ge=1, le=24)
    num_timepoints: int = Field(396, description="Total number of timepoints", ge=1)
    interval_minutes: int = Field(15, description="Time interval between timepoints (minutes); 0 = image back-to-back with no delay", ge=0)
    num_z_slices: int = Field(5, description="Number of z-slices", ge=1)
    z_range_um: float = Field(8.0, description="Total z-range in micrometers", ge=0)

    # Fluorescence imaging (supports single or multiple channels)
    include_fluorescence: bool = Field(False, description="Whether to include fluorescence imaging")
    fluorescence_channel: Optional[str] = Field(None, description="Single fluorescence channel name (deprecated - use fluorescence_channels)")
    fluorescence_channels: Optional[List[str]] = Field(None, description="List of fluorescence channel names (e.g., ['GFP', 'mCherry'])")
    fluorescence_interval: int = Field(8, description="Image fluorescence every N timepoints", ge=1)
    stagger_fluorescence: bool = Field(True, description="Stagger fluorescence by microfluidic channel")

    # Optional parameters
    chip_date_made: Optional[str] = Field(None, description="Date chip was made (YYYY-MM-DD)")
    skip_positions: Optional[List[int]] = Field(None, description="Position indices to skip (0-indexed)")
    skip_channels: Optional[List[int]] = Field(None, description="Channel numbers to skip (1-indexed)")
    bf_mf_channels: Optional[List[int]] = Field(None, description="Microfluidic channels to image BF (1-indexed, default: all)")
    fluorescence_mf_channels: Optional[dict[str, List[int]]] = Field(None, description="Per-fluorescence-channel MF channels to image, e.g. {'GFP': [1,2,3], 'mCherry': [1,2]} (1-indexed, default: all)")
    owner_email: Optional[str] = Field(None, description="Email of experiment owner (only username part will be stored)")
    dry_run: bool = Field(False, description="Preview without saving to database")


class ExperimentResponse(BaseModel):
    """Response after creating an experiment."""
    name: str
    scope: str
    chip: str
    num_channels: int
    num_timepoints: int
    num_positions: int
    num_z_planes: int
    num_imaging_channels: int
    total_images: int
    created: bool = True
    message: str = "Experiment created successfully"


class ExperimentDetail(BaseModel):
    """Detailed information about an experiment."""
    name: str
    scope: str
    chip: str
    chip_n_channels: int
    chip_date_made: Optional[str] = None
    chip_design: Optional[str] = None
    num_positions: int
    num_z_planes: int
    z_range_um: Optional[float] = None
    num_channels: int
    num_timepoints: int
    imaging_channels: List[str]
    fluorescence_mf_channels: Optional[dict[str, List[int]]] = None
    skip_channels: Optional[List[int]] = None
    owner_email: Optional[str] = None
    output_directory: Optional[str] = None
    acquired: bool = False
    processed: bool = False


# ── Microfluidics interventions ────────────────────────────────────


class ValveChangeRequest(BaseModel):
    """Request to schedule a valve state change."""
    time_minutes: int = Field(..., ge=0, description="Time in minutes from experiment start")
    valve_state_name: str = Field(..., description="Named valve state to switch to")


class PressureChangeRequest(BaseModel):
    """Request to schedule a pressure regulator change."""
    time_minutes: int = Field(..., ge=0, description="Time in minutes from experiment start")
    regulator_idx: int = Field(..., ge=0, description="Regulator channel index (0-indexed)")
    pressure_psi: float = Field(..., ge=0, description="Target pressure in PSI")


class InterventionItem(BaseModel):
    """A scheduled intervention."""
    id: int
    type: str
    time_minutes: int
    details: str


class MicrofluidicsInfo(BaseModel):
    """Microfluidics controller configuration for a scope."""
    valve_named_states: dict[str, dict] = Field(default_factory=dict)
    regulator_n_channels: int = 0
    regulator_max_psi: float = 0.0


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None


# ── Metadata entry ────────────────────────────────────────────────


class MetadataRow(BaseModel):
    """One row of metadata for a single microfluidic channel."""
    channel: int = Field(..., ge=1, description="Microfluidic channel number (1-indexed)")
    strain: str = Field(..., description="Strain name")
    Genotype: str = Field("", description="Genotype string (yeast nomenclature)")

    # Media port A (required for standard experiments)
    media_recipe_name: str = Field(..., description="Media recipe name")
    media_date_made: str = Field(..., description="Date media was made (YYYY-MM-DD)")
    media_creators_initials: str = Field(..., description="Initials of media creator")
    media_measured_pH: Optional[float] = Field(None, description="Measured pH of media")

    # Media ports B and C (for switching experiments)
    media_b_recipe_name: Optional[str] = None
    media_b_date_made: Optional[str] = None
    media_b_creators_initials: Optional[str] = None
    media_b_measured_pH: Optional[float] = None

    media_c_recipe_name: Optional[str] = None
    media_c_date_made: Optional[str] = None
    media_c_creators_initials: Optional[str] = None
    media_c_measured_pH: Optional[float] = None

    # Switch timing (for switching experiments)
    switch_time_hours: Optional[float] = None

    # Culture info (optional)
    loaded_od: Optional[float] = None
    pregrowth_format: Optional[str] = None

    # Culture-specific media (optional, defaults to media A)
    culture_media_recipe_name: Optional[str] = None
    culture_media_date_made: Optional[str] = None
    culture_media_creators_initials: Optional[str] = None
    culture_media_measured_pH: Optional[float] = None


class MetadataEntryRequest(BaseModel):
    """Request to enter metadata for an experiment."""
    rows: List[MetadataRow] = Field(..., description="Metadata rows, one per channel")
    overwrite_genotypes: bool = Field(False, description="Overwrite existing genotype strings")


class MetadataChannelInfo(BaseModel):
    """Metadata for a single channel as returned by check_metadata."""
    channel: int
    strain: Optional[str] = None
    media: Optional[str] = None
    culture_id: Optional[int] = None
    culture_media: Optional[str] = None
    culture_od: Optional[float] = None


class ChipDesignRequest(BaseModel):
    """Request to set the design field in a chip's notes."""
    design: str = Field(..., description="Chip design identifier (e.g. 'MD008')")
