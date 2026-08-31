from datetime import date
from typing import Optional

from sqlalchemy import Boolean, Date, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class Annotator(Base):
    __tablename__ = "ylm_annotator"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, default="")
    trusted: Mapped[bool] = mapped_column(Boolean, default=False)


class ManualAnnotationType(Base):
    __tablename__ = "ylm_manualannotationtype"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text)


class AnnotationNote(Base):
    __tablename__ = "ylm_annotationnote"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text)


class ManualSegmentationType(Base):
    __tablename__ = "ylm_manualsegmentationtype"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text)


class ManualAnnotation(Base):
    __tablename__ = "ylm_manualannotation"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    type_id: Mapped[int] = mapped_column(ForeignKey("ylm_manualannotationtype.id"))
    data: Mapped[str] = mapped_column(Text)
    confidence_scores: Mapped[str] = mapped_column(Text, default="")
    time_taken: Mapped[str] = mapped_column(Text, default="")
    frame_counts: Mapped[str] = mapped_column(Text, default="")
    date: Mapped[date] = mapped_column(Date)
    annotator_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_annotator.id"))
    note_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_annotationnote.id"))


class ManualSegmentation(Base):
    __tablename__ = "ylm_manualsegmentation"

    id: Mapped[int] = mapped_column(primary_key=True)
    slice: Mapped[int] = mapped_column(Integer)
    channel: Mapped[int] = mapped_column(Integer)
    frame: Mapped[int] = mapped_column(Integer)
    data: Mapped[str] = mapped_column(Text)
    manualannotation_id: Mapped[int] = mapped_column(ForeignKey("ylm_manualannotation.id"))
    type_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_manualsegmentationtype.id"))


class FlagForAnnotation(Base):
    __tablename__ = "ylm_flagforannotation"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    annotator_id: Mapped[int] = mapped_column(ForeignKey("ylm_annotator.id"))
