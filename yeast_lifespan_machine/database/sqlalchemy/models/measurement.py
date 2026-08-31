from typing import Optional

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class MeasurementType(Base):
    __tablename__ = "ylm_measurementtype"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text)


class Measurement(Base):
    __tablename__ = "ylm_measurement"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    type_id: Mapped[int] = mapped_column(ForeignKey("ylm_measurementtype.id"))
    data: Mapped[Optional[str]] = mapped_column(Text)
