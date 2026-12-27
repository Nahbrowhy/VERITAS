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


class LiveCameraFrameResponse(BaseModel):
    model_id: str
    model_name: str
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities
    decision_threshold: float = Field(ge=0, le=1)
    processing_time_ms: float = Field(ge=0)
    analyzed_at: str
    analysis_type: Literal["sampled_frame_live"] = "sampled_frame_live"


class VideoFramePrediction(BaseModel):
    timestamp_seconds: float = Field(ge=0)
    frame_index: int = Field(ge=0)
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities


class VideoAggregationSignals(BaseModel):
    mean_fake_probability: float = Field(ge=0, le=1)
    median_fake_probability: float = Field(ge=0, le=1)
    maximum_fake_probability: float = Field(ge=0, le=1)
    suspicious_frame_proportion: float = Field(ge=0, le=1)
    suspicious_frame_count: int = Field(ge=0)


class VideoGradCAMFrame(BaseModel):
    timestamp_seconds: float = Field(ge=0)
    frame_index: int = Field(ge=0)
    prediction: Literal["REAL", "FAKE"]
    fake_probability: float = Field(ge=0, le=1)
    explanation_url: str


class VideoPredictionResponse(BaseModel):
    history_id: str | None = None
    filename: str | None = None
    analyzed_at: str | None = None
    model_id: str
    model_name: str
    prediction: Literal["REAL", "FAKE"]
    confidence: float = Field(ge=0, le=1)
    probabilities: Probabilities
    decision_threshold: float = Field(ge=0, le=1)
    aggregation_method: Literal["median_fake_probability"] = "median_fake_probability"
    aggregation_signals: VideoAggregationSignals
    frames_analyzed: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    frame_interval_seconds: float = Field(gt=0)
    fps: float = Field(gt=0)
    frame_predictions: list[VideoFramePrediction]
    suspicious_timestamps_seconds: list[float]
    gradcam_frames: list[VideoGradCAMFrame]
    explanation_url: str | None = None
    processing_time_ms: float = Field(ge=0)
    analysis_type: Literal["frame_based_video"] = "frame_based_video"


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
    media_type: Literal["image", "video"] = "image"
    frames_analyzed: int | None = None
    duration_seconds: float | None = None
    frame_interval_seconds: float | None = None
    aggregation_method: str | None = None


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
