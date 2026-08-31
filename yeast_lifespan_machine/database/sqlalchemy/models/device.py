from datetime import date
from typing import Optional

from sqlalchemy import Boolean, Date, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class MicrofluidicChip(Base):
    __tablename__ = "ylm_microfluidicchip"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True)
    date_made: Mapped[date] = mapped_column(Date)
    wafer: Mapped[str] = mapped_column(String(2048))
    n_channels: Mapped[int] = mapped_column(Integer, default=24)
    position: Mapped[str] = mapped_column(String(2048))
    notes: Mapped[str] = mapped_column(Text)


class DeviceLayout(Base):
    __tablename__ = "ylm_devicelayout"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Django OneToOneField → enforced as unique=True at the column level
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey("ylm_experimentconfig.id"), unique=True
    )


class ChannelLayout(Base):
    __tablename__ = "ylm_channellayout"
    __table_args__ = (UniqueConstraint("device_layout_id", "channel_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_number: Mapped[int] = mapped_column(Integer)
    device_layout_id: Mapped[int] = mapped_column(ForeignKey("ylm_devicelayout.id"))
    strain_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_strain.id"))
    failed: Mapped[bool] = mapped_column(Boolean, default=False)
    culture_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_culture.id"))


class MediaPort(Base):
    __tablename__ = "ylm_mediaport"

    id: Mapped[int] = mapped_column(primary_key=True)
    port_letter: Mapped[str] = mapped_column(String(1))
    media_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_media.id"))
    channel_layout_id: Mapped[int] = mapped_column(ForeignKey("ylm_channellayout.id"))


class MicrofluidicsControllerConfig(Base):
    __tablename__ = "ylm_microfluidicscontrollerconfig"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Django OneToOneField with unique=True
    scope_id: Mapped[int] = mapped_column(ForeignKey("ylm_scope.id"), unique=True)
    type: Mapped[str] = mapped_column(String(128), default="calico")
    valve_controller_port: Mapped[str] = mapped_column(String(128), default="")
    valve_names: Mapped[str] = mapped_column(Text, default="{}")
    valve_named_states: Mapped[str] = mapped_column(Text, default="{}")
    regulator_named_states: Mapped[str] = mapped_column(Text, default="{}")
    regulator_port: Mapped[str] = mapped_column(String(128), default="")
    regulator_max_psi: Mapped[float] = mapped_column(Float, default=30.0)
    regulator_n_channels: Mapped[int] = mapped_column(Integer, default=2)
    additional_configuration: Mapped[str] = mapped_column(Text, default="")
