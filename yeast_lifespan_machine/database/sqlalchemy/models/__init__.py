"""SQLAlchemy 2.x models mirroring the Django ylm app schema.

These must be kept in sync by hand with the Django models
(`database/ylm/models.py`), which are the schema source of truth. The
startup-time schema-parity check (YLM_SA_SCHEMA_CHECK=1) will surface column
drift on next boot.

Table names match Django defaults: `ylm_<lowercase_modelname>`. One quirk
verified against the live dev DB: the `Media` model maps to `ylm_media`
(not `ylm_medium` as the older repo dump.sql shows).
"""

from yeast_lifespan_machine.database.sqlalchemy.models.annotation import (
    AnnotationNote,
    Annotator,
    FlagForAnnotation,
    ManualAnnotation,
    ManualAnnotationType,
    ManualSegmentation,
    ManualSegmentationType,
)
from yeast_lifespan_machine.database.sqlalchemy.models.biology import (
    Culture,
    FluorescentMarker,
    Ingredient,
    Media,
    Mutation,
    Recipe,
    RecipeIngredient,
    Strain,
    StrainFluorescentMaker,
    StrainMutation,
)
from yeast_lifespan_machine.database.sqlalchemy.models.device import (
    ChannelLayout,
    DeviceLayout,
    MediaPort,
    MicrofluidicChip,
    MicrofluidicsControllerConfig,
)
from yeast_lifespan_machine.database.sqlalchemy.models.experiment import (
    ExperimentConfig,
    ExperimentImagingChannel,
    ExperimentStatusUpdate,
    Intervention,
    InterventionType,
)
from yeast_lifespan_machine.database.sqlalchemy.models.measurement import (
    Measurement,
    MeasurementType,
)
from yeast_lifespan_machine.database.sqlalchemy.models.predictions import (
    BuddingEventPrediction,
    DeathWashoutPredictions,
    LifespanPrediction,
    ModeOfDeathPrediction,
)
from yeast_lifespan_machine.database.sqlalchemy.models.processing import (
    CatcherProcessingData,
    CatcherProcessingVersion,
    ComputerVisionModel,
    JPGMontage,
    ProcessedCatcher,
    Segmentation,
)
from yeast_lifespan_machine.database.sqlalchemy.models.scope import (
    ImagingChannel,
    ImagingChannelType,
    Scope,
)

__all__ = [
    # annotation
    "AnnotationNote",
    "Annotator",
    "FlagForAnnotation",
    "ManualAnnotation",
    "ManualAnnotationType",
    "ManualSegmentation",
    "ManualSegmentationType",
    # biology
    "Culture",
    "FluorescentMarker",
    "Ingredient",
    "Media",
    "Mutation",
    "Recipe",
    "RecipeIngredient",
    "Strain",
    "StrainFluorescentMaker",
    "StrainMutation",
    # device
    "ChannelLayout",
    "DeviceLayout",
    "MediaPort",
    "MicrofluidicChip",
    "MicrofluidicsControllerConfig",
    # experiment
    "ExperimentConfig",
    "ExperimentImagingChannel",
    "ExperimentStatusUpdate",
    "Intervention",
    "InterventionType",
    # measurement
    "Measurement",
    "MeasurementType",
    # predictions
    "BuddingEventPrediction",
    "DeathWashoutPredictions",
    "LifespanPrediction",
    "ModeOfDeathPrediction",
    # processing
    "CatcherProcessingData",
    "CatcherProcessingVersion",
    "ComputerVisionModel",
    "JPGMontage",
    "ProcessedCatcher",
    "Segmentation",
    # scope
    "ImagingChannel",
    "ImagingChannelType",
    "Scope",
]
