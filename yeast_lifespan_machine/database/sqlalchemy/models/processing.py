from datetime import date
from typing import Optional

from sqlalchemy import Boolean, Date, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class ComputerVisionModel(Base):
    __tablename__ = "ylm_computervisionmodel"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    version: Mapped[float] = mapped_column(Float, default=0.0)
    code_location: Mapped[str] = mapped_column(String(256), default="")
    weights: Mapped[str] = mapped_column(Text, default="")
    date: Mapped[date] = mapped_column(Date)
    description: Mapped[str] = mapped_column(Text, default="")


class CatcherProcessingVersion(Base):
    __tablename__ = "ylm_catcherprocessingversion"
    __table_args__ = (UniqueConstraint("experiment_id", "description"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("ylm_experimentconfig.id"))
    description: Mapped[str] = mapped_column(String(256), default="DEFAULTS")
    arguments: Mapped[str] = mapped_column(String(2048), default="")


class CatcherProcessingData(Base):
    __tablename__ = "ylm_catcherprocessingdata"
    __table_args__ = (UniqueConstraint("version_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("ylm_catcherprocessingversion.id"))
    position: Mapped[int] = mapped_column(Integer)
    data: Mapped[str] = mapped_column(String(16092), default="")


class ProcessedCatcher(Base):
    __tablename__ = "ylm_processedcatcher"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    processed_tif: Mapped[str] = mapped_column(String(1024), default="")
    processed_jpg: Mapped[str] = mapped_column(String(1024), default="")
    experiment_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_experimentconfig.id")
    )
    channel_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_channellayout.id"))
    position_number: Mapped[Optional[int]] = mapped_column(Integer)
    version: Mapped[str] = mapped_column(String(128), default="")
    date_created: Mapped[Optional[date]] = mapped_column(Date)
    failed: Mapped[bool] = mapped_column(Boolean, default=False)
    processor_version_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_catcherprocessingversion.id")
    )
    processor_data_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_catcherprocessingdata.id")
    )


class JPGMontage(Base):
    __tablename__ = "ylm_jpgmontage"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    path: Mapped[str] = mapped_column(String(1024), default="")
    img_type_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_imagingchannel.id"))
    z_plane: Mapped[Optional[int]] = mapped_column(Integer)


class Segmentation(Base):
    __tablename__ = "ylm_segmentation"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    cv_model_used_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_computervisionmodel.id")
    )
    path: Mapped[str] = mapped_column(String(1024), default="")
