"""
Pydantic models for the viewer and experiment summary APIs.
"""

from typing import Optional

from pydantic import BaseModel


# -- Catcher viewer models -------------------------------------------------

class CatcherInfo(BaseModel):
    """Metadata for a single catcher's image stack."""
    catcher_id: int
    experiment_name: str
    catcher_name: str
    shape: list[int]  # [T, C, Z, Y, X]
    channel_names: list[str]
    max_brightness: int  # dtype max (255 or 65535)


class CatcherMetadata(BaseModel):
    """Descriptive metadata for a catcher (experiment, strain, media, etc.)."""
    experiment_name: str
    catcher_name: str
    position_number: Optional[int] = None
    channel_number: Optional[int] = None
    strain_name: Optional[str] = None
    genotype: Optional[str] = None
    media: Optional[str] = None
    date_created: Optional[str] = None
    processor_version: Optional[str] = None
    failed: bool = False


class PredictionInfo(BaseModel):
    """A single lifespan prediction for a catcher."""
    prediction_id: int
    frame_start: int
    frame_stop: int
    event_type: str  # 'Death', 'Washout', 'Washout/Death'
    score: float
    z: int
    cv_model_id: Optional[int] = None
    age_at_frame: list[float]
    age_at_frame_diff: list[float]



# -- Experiment summary models ---------------------------------------------

class ExperimentSummaryItem(BaseModel):
    """Single row in the experiment table."""
    name: str
    acquired: bool
    processed: bool
    qc_performed: bool
    instrument: Optional[str] = None
    owner_email: Optional[str] = None
    # True once channel-layout metadata (media/strain per channel) has been
    # entered on the setup page — required before processing can be triggered.
    has_metadata: bool = False


class StatusMessage(BaseModel):
    """An experiment status update message."""
    id: int
    timestamp: str
    message: Optional[str] = None
    last_file_written: Optional[str] = None


class PredictedAge(BaseModel):
    """A predicted age overlay entry."""
    x: int
    y: int
    age: int
    color: str


class CatcherLocation(BaseModel):
    """A catcher ID and its position for overlay."""
    x: int
    y: int
    id: int


class ExperimentChannelInfo(BaseModel):
    """Channel names and z-slice count for an experiment."""
    channel_names: list[str]
    n_z_slices: int
    n_positions: int
    n_timepoints: int
    n_microfluidic_channels: Optional[int] = None


class ImageCacheStats(BaseModel):
    """Current image cache statistics."""
    catcher_cache_size: int
    experiment_loader_cache_size: int
