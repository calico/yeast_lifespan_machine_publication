from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class ExperimentConfig(Base):
    __tablename__ = "ylm_experimentconfig"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Compressed numpy arrays stored as base64 ASCII text. Decode in services
    # via database.ylm.models.string_to_array — do NOT use a TypeDecorator.
    img_to_bool: Mapped[str] = mapped_column(Text)
    img_to_z_offset: Mapped[str] = mapped_column(Text)
    img_to_time_offset: Mapped[str] = mapped_column(Text)
    img_to_time_offset_actual: Mapped[str] = mapped_column(Text, default="")
    num_positions: Mapped[int] = mapped_column(Integer, default=0)
    num_z_planes: Mapped[int] = mapped_column(Integer, default=0)
    num_channels: Mapped[int] = mapped_column(Integer, default=0)
    num_timepoints: Mapped[int] = mapped_column(Integer, default=0)
    microfluidic_chip_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_microfluidicchip.id")
    )
    scope_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_scope.id"))
    owner_email: Mapped[str] = mapped_column(String(2048))
    name: Mapped[str] = mapped_column(
        String(255), unique=True, default="YYYYMMDD_ExperimentName"
    )
    description: Mapped[str] = mapped_column(Text)
    output_directory: Mapped[str] = mapped_column(String(2048))
    version: Mapped[int] = mapped_column(Integer)
    acquired: Mapped[bool] = mapped_column(Boolean, default=False)
    processed: Mapped[bool] = mapped_column(Boolean, default=False)
    qc_performed: Mapped[bool] = mapped_column(Boolean, default=False)
    interrupted_but_process_anyway: Mapped[bool] = mapped_column(Boolean, default=False)
    force_process: Mapped[bool] = mapped_column(Boolean, default=False)
    event_thread: Mapped[Optional[str]] = mapped_column(String(255), default="")


class ExperimentImagingChannel(Base):
    __tablename__ = "ylm_experimentimagingchannel"
    __table_args__ = (UniqueConstraint("experiment_id", "c_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    c_index: Mapped[int] = mapped_column(Integer)
    imaging_channel_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_imagingchannel.id")
    )
    experiment_id: Mapped[int] = mapped_column(ForeignKey("ylm_experimentconfig.id"))


class ExperimentStatusUpdate(Base):
    __tablename__ = "ylm_experimentstatusupdate"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("ylm_experimentconfig.id"))
    status: Mapped[str] = mapped_column(String(2048))
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    message: Mapped[str] = mapped_column(String(2048))
    last_file_written: Mapped[str] = mapped_column(String(2048))


class InterventionType(Base):
    __tablename__ = "ylm_interventiontype"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(2048))
    description: Mapped[str] = mapped_column(Text, default="")


class Intervention(Base):
    __tablename__ = "ylm_intervention"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("ylm_experimentconfig.id"))
    update_type_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_interventiontype.id")
    )
    data: Mapped[str] = mapped_column(Text)
