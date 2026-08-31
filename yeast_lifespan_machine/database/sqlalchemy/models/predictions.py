from typing import Optional

from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class LifespanPrediction(Base):
    __tablename__ = "ylm_lifespanprediction"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    image_used_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_jpgmontage.id"))
    frame_start: Mapped[Optional[int]] = mapped_column(Integer)
    frame_stop: Mapped[Optional[int]] = mapped_column(Integer)
    bud_cnt: Mapped[Optional[int]] = mapped_column(Integer)
    score: Mapped[Optional[float]] = mapped_column(Float)
    event_type: Mapped[str] = mapped_column(String(8), default="")
    age_at_frame: Mapped[str] = mapped_column(Text, default="")
    cv_model_used_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_computervisionmodel.id")
    )
    z: Mapped[int] = mapped_column(Integer, default=0)
    c: Mapped[int] = mapped_column(Integer, default=0)


class BuddingEventPrediction(Base):
    __tablename__ = "ylm_buddingeventprediction"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    image_used_id: Mapped[int] = mapped_column(ForeignKey("ylm_jpgmontage.id"))
    bud_cnt: Mapped[str] = mapped_column(Text, default="")
    score: Mapped[float] = mapped_column(Float, default=0.0)
    count_qc: Mapped[float] = mapped_column(Float, default=0.0)
    predicted_by_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_computervisionmodel.id")
    )


class DeathWashoutPredictions(Base):
    __tablename__ = "ylm_deathwashoutpredictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    catcher_id: Mapped[int] = mapped_column(ForeignKey("ylm_processedcatcher.id"))
    image_used_id: Mapped[int] = mapped_column(ForeignKey("ylm_jpgmontage.id"))
    x_peaks: Mapped[str] = mapped_column(Text, default="")
    w_peaks: Mapped[str] = mapped_column(Text, default="")
    raw_file: Mapped[str] = mapped_column(Text, default="")
    predicted_by_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_computervisionmodel.id")
    )


class ModeOfDeathPrediction(Base):
    __tablename__ = "ylm_modeofdeathprediction"

    id: Mapped[int] = mapped_column(primary_key=True)
    lifespanprediction_id: Mapped[int] = mapped_column(
        ForeignKey("ylm_lifespanprediction.id")
    )
    cv_model_used_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ylm_computervisionmodel.id")
    )
    mode2_probability: Mapped[Optional[float]] = mapped_column(Float)
    predicted_class: Mapped[str] = mapped_column(String(8))
