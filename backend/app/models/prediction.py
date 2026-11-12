from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    cuda_available: bool
    device: str
    loaded_model_ids: list[str] = Field(default_factory=list)


class AvailableModel(BaseModel):
    id: str
    name: str
    architecture: str
    input_size: list[int]
    decision_threshold: float = Field(ge=0, le=1)
    dataset: str
    model_loaded: bool


class Probabilities(BaseModel):
    real: float = Field(ge=0, le=1)
    fake: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    history_id: str | None = None
    filename: str | None = None
    analyzed_at: str | None = None
    model_id: str
    model_name: str
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities
    decision_threshold: float = Field(ge=0, le=1)
    explanation_url: str
    processing_time_ms: float = Field(ge=0)


class HistoryRecord(BaseModel):
    id: str
    filename: str
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities
    model_id: str
    model_name: str
    decision_threshold: float = Field(ge=0, le=1)
    processing_time_ms: float = Field(ge=0)
    analyzed_at: str
    explanation_url: str | None = None
    explanation_available: bool


class HistoryListResponse(BaseModel):
    items: list[HistoryRecord]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ModelInfoResponse(BaseModel):
    architecture: str
    input_size: list[int]
    classes: list[str]
    model_loaded: bool
    device: str
    dataset: str
    dataset_revision: str | None = None
    decision_threshold: float | None = Field(default=None, ge=0, le=1)
    default_model_id: str = "model_a"
    models: list[AvailableModel] = Field(default_factory=list)
