from typing import Optional

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class Scope(Base):
    __tablename__ = "ylm_scope"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, default="~")
    com_ports_asi: Mapped[str] = mapped_column(String(2048), default="")
    idp_num_buffers: Mapped[int] = mapped_column(Integer)
    idp_buffer_shape: Mapped[str] = mapped_column(String(2048))
    idp_camera_child_process: Mapped[str] = mapped_column(String(2048))
    idp_exposure_time_microsecond: Mapped[float] = mapped_column(Float)
    idp_display_flip_lr: Mapped[bool] = mapped_column(Boolean)
    ao_card_name: Mapped[str] = mapped_column(String(2048), default="")
    ao_card_type: Mapped[str] = mapped_column(String(2048), default="")
    ao_card_rate: Mapped[float] = mapped_column(Float, default=0)
    do_card_name: Mapped[str] = mapped_column(String(2048), default="")
    do_card_type: Mapped[str] = mapped_column(String(2048), default="")
    do_card_rate: Mapped[float] = mapped_column(Float, default=0)
    do_card_clock_name: Mapped[str] = mapped_column(String(2048), default="")
    tl_ttl: Mapped[str] = mapped_column(String(2048), default="")
    camera_ttl: Mapped[str] = mapped_column(String(2048), default="")
    verbose: Mapped[bool] = mapped_column(Boolean)
    pixel_size: Mapped[float] = mapped_column(Float, default=0.16125)
    mag: Mapped[int] = mapped_column(Integer, default=40)
    local_storage_path: Mapped[str] = mapped_column(String(1024), default="")
    network_storage_mount_point: Mapped[str] = mapped_column(String(1024), default="Z:")
    log_path: Mapped[str] = mapped_column(String(1024), default="D:")
    camera_rotation: Mapped[int] = mapped_column(Integer, default=0)
    ip_address: Mapped[str] = mapped_column(String(32), default="")
    additional_configuration: Mapped[str] = mapped_column(Text, default="")
    webhook_url: Mapped[str] = mapped_column(String(255), default="")


class ImagingChannelType(Base):
    __tablename__ = "ylm_imagingchanneltype"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, default="~")
    type: Mapped[Optional[str]] = mapped_column(String(128), default="~")
    excitation_wavelength: Mapped[Optional[int]] = mapped_column(Integer)
    emission_wavelength: Mapped[Optional[int]] = mapped_column(Integer)


class ImagingChannel(Base):
    __tablename__ = "ylm_imagingchannel"
    __table_args__ = (UniqueConstraint("scope_id", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="~")
    scope_id: Mapped[int] = mapped_column(ForeignKey("ylm_scope.id"))
    description: Mapped[str] = mapped_column(Text, default="")
    type_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_imagingchanneltype.id"))
    settings: Mapped[str] = mapped_column(Text, default="")
