"""Pydantic request/response models for the acquisition API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ActionResponse(BaseModel):
    """Generic result of a control action."""

    ok: bool = True
    detail: Optional[str] = None
    path: Optional[str] = None


class StackRequest(BaseModel):
    """Z-stack parameters (replaces the tkinter z-stack prompt)."""

    num_slices: int = Field(5, ge=1, le=101, description="Number of z slices.")
    width_microns: float = Field(
        4.0, gt=0, le=500, description="Total stack width in microns."
    )


class ContrastRequest(BaseModel):
    """Live-view contrast settings (raw camera units, uint16)."""

    auto: bool = Field(True, description="Auto per-frame min/max stretch.")
    min: Optional[float] = Field(None, description="Manual black point (when auto=false).")
    max: Optional[float] = Field(None, description="Manual white point (when auto=false).")


class ExperimentInfo(BaseModel):
    """One selectable experiment for this instrument."""

    name: str
    active: bool = False


class SelectExperimentRequest(BaseModel):
    name: str = Field(..., description="Experiment config name to load.")


class SetReferenceRequest(BaseModel):
    refine: bool = Field(
        True, description="Refine the marker by image registration (as on hardware)."
    )


class ExploreRequest(BaseModel):
    force: bool = Field(
        False, description="Overwrite an existing device map without prompting."
    )


class LoadDeviceMapRequest(BaseModel):
    path: str = Field(..., description="Path to a device-map pickle to load.")


class ChannelRef(BaseModel):
    channel: int = Field(..., ge=0, description="Microfluidic channel index.")


class PositionRef(BaseModel):
    channel: int = Field(..., ge=0, description="Microfluidic channel index.")
    position: int = Field(..., ge=0, description="Imaging position index within the channel.")


class JogRequest(BaseModel):
    axis: str = Field(..., pattern="^[xyz]$", description="Stage axis to move.")
    step: int = Field(1, ge=0, le=2, description="Step size index: 0 small, 1 med, 2 large.")
    direction: int = Field(1, description="+1 or -1.")


class SelectChannelRequest(BaseModel):
    name: str = Field(..., description="Imaging channel name.")


class ValueRequest(BaseModel):
    value: float = Field(..., description="New value.")


class ServoRequest(BaseModel):
    enable: bool


class PressureRequest(BaseModel):
    channel: int = Field(..., ge=0, description="Regulator channel index.")
    psi: float = Field(..., ge=0, description="Target pressure (psi).")


class ResumeRequest(BaseModel):
    clear_fault: bool = Field(
        False,
        description=(
            "Set true to clear an active safety fault and resume. The UI sets "
            "this only after the operator confirms the issue is resolved."
        ),
    )
