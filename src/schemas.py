"""Request and response contracts for the frame-quality API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ImagePredictionRequest(BaseModel):
    image_base64: str = Field(min_length=16, description="Base64 image or data URL")


class ProbabilityItem(BaseModel):
    label: int
    quality: str
    probability: float


class SignalItem(BaseModel):
    group: str
    deviation: float | None = None
    share: float | None = None


class PredictionResponse(BaseModel):
    label: int
    quality: str
    confidence: float
    probabilities: dict[str, float]
    top_classes: list[ProbabilityItem]
    signals: list[SignalItem]
    diagnostics: dict[str, float]


class ModelInfoResponse(BaseModel):
    best_model: str
    metrics: dict
    group_importance: list[dict]
    examples: list[dict]
    class_names: dict[str, str]
