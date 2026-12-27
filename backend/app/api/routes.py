from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.app.core.settings import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_VIDEO_CONTENT_TYPES,
    LIVE_FRAME_MAX_BYTES,
    MAX_GRADCAM_VIDEO_FRAMES,
    MAX_VIDEO_DURATION_SECONDS,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_UPLOAD_BYTES,
    MAX_UPLOAD_BYTES,
    VIDEO_FRAME_INTERVAL_SECONDS,
)
from backend.app.models.prediction import (
    HealthResponse,
    HistoryListResponse,
    HistoryRecord,
    ModelInfoResponse,
    PredictionResponse,
    LiveCameraFrameResponse,
    VideoPredictionResponse,
)
from backend.app.services.history_service import (
    HistoryRecordNotFoundError,
    HistoryService,
)
from backend.app.services.model_service import (
    InvalidImageError,
    InferenceError,
    ModelService,
    ModelUnavailableError,
    UnknownModelError,
)
from backend.app.services.video_service import (
    InvalidVideoError,
    VideoService,
)

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)


def get_model_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "model_service", None)
    if not isinstance(service, ModelService):
        raise HTTPException(status_code=503, detail="Model service is not initialized.")
    return service


def get_history_service(request: Request) -> HistoryService:
    service = getattr(request.app.state, "history_service", None)
    if not isinstance(service, HistoryService):
        raise HTTPException(status_code=503, detail="Prediction history is not initialized.")
    return service


def get_video_service(request: Request) -> VideoService:
    service = getattr(request.app.state, "video_service", None)
    if not isinstance(service, VideoService):
        raise HTTPException(status_code=503, detail="Video service is not initialized.")
    return service


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = get_model_service(request)
    return HealthResponse(
        model_loaded=service.model_loaded,
        cuda_available=service.device.type == "cuda",
        device=str(service.device),
        loaded_model_ids=service.loaded_model_ids,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> dict[str, object]:
    return get_model_service(request).model_info()


@router.get("/evaluation")
def evaluation(request: Request) -> dict[str, object]:
    return get_model_service(request).evaluation_info()


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    request: Request,
    search: str | None = Query(default=None, max_length=255),
    prediction: Literal["REAL", "FAKE"] | None = Query(default=None),
    model_id: Literal["model_a", "model_b"] | None = Query(default=None),
    sort: Literal["newest", "oldest"] = Query(default="newest"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> HistoryListResponse:
    return get_history_service(request).list(
        search=search,
        prediction=prediction,
        model_id=model_id,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.get("/history/{record_id}", response_model=HistoryRecord)
def get_history_record(request: Request, record_id: str) -> HistoryRecord:
    try:
        return get_history_service(request).get(record_id)
    except HistoryRecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Prediction history record not found.") from exc


@router.delete("/history/{record_id}", status_code=204)
def delete_history_record(request: Request, record_id: str) -> None:
    try:
        get_history_service(request).delete(record_id)
    except HistoryRecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Prediction history record not found.") from exc


@router.delete("/history")
def clear_history(request: Request) -> dict[str, int]:
    deleted_count = get_history_service(request).clear()
    return {"deleted_count": deleted_count}


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form(default="model_a"),
) -> PredictionResponse:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, or WebP image.",
        )
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload limit.",
        )
    service = get_model_service(request)
    try:
        response = await run_in_threadpool(
            service.predict,
            image_bytes,
            file.content_type or "",
            model_id,
        )
        history_record = await run_in_threadpool(
            get_history_service(request).create,
            response,
            file.filename,
        )
        return response.model_copy(
            update={
                "history_id": history_record.id,
                "filename": history_record.filename,
                "analyzed_at": history_record.analyzed_at,
            }
        )
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceError as exc:
        logger.exception("Inference failed for model %s", model_id, exc_info=exc)
        raise HTTPException(
            status_code=500,
            detail="Image inference or explanation generation failed.",
        ) from exc
    except OSError as exc:
        logger.exception("Could not save prediction history", exc_info=exc)
        raise HTTPException(
            status_code=500,
            detail="Prediction completed, but its history could not be saved.",
        ) from exc


@router.post("/predict-frame", response_model=LiveCameraFrameResponse)
async def predict_frame(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form(default="model_a"),
) -> LiveCameraFrameResponse:
    if file.content_type not in {"image/jpeg"}:
        raise HTTPException(
            status_code=415,
            detail="Live camera frames must be JPEG images.",
        )
    frame_bytes = await file.read(LIVE_FRAME_MAX_BYTES + 1)
    if len(frame_bytes) > LIVE_FRAME_MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Live camera frame exceeds the 2 MiB limit.",
        )

    try:
        with Image.open(io.BytesIO(frame_bytes)) as source:
            if source.format != "JPEG":
                raise InvalidImageError(
                    "The live camera frame format does not match its content type."
                )
            source.verify()
        with Image.open(io.BytesIO(frame_bytes)) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The live camera frame is not a readable JPEG.",
        ) from exc

    try:
        started = time.perf_counter()
        result = await run_in_threadpool(
            get_model_service(request).predict_pil_frame,
            original,
            model_id,
            include_gradcam=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction = "FAKE" if result.class_index == 1 else "REAL"
        threshold = get_model_service(request).get_decision_threshold(model_id)
        model = get_model_service(request).models[model_id]
        return LiveCameraFrameResponse(
            model_id=model_id,
            model_name=model.name,
            prediction=prediction,
            confidence=result.confidence,
            probabilities={
                "real": result.probabilities[0],
                "fake": result.probabilities[1],
            },
            decision_threshold=threshold,
            processing_time_ms=round(elapsed_ms, 2),
            analyzed_at=datetime.now(timezone.utc).isoformat(),
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceError as exc:
        logger.exception("Live frame inference failed for model %s", model_id, exc_info=exc)
        raise HTTPException(
            status_code=500,
            detail="Live camera frame inference failed.",
        ) from exc


@router.post("/predict-video", response_model=VideoPredictionResponse)
async def predict_video(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form(default="model_a"),
    frame_interval_seconds: float = Form(
        default=VIDEO_FRAME_INTERVAL_SECONDS,
        gt=0,
        le=10,
    ),
    max_frames: int = Form(default=MAX_VIDEO_FRAMES, ge=1, le=MAX_VIDEO_FRAMES),
    max_gradcam_frames: int = Form(
        default=MAX_GRADCAM_VIDEO_FRAMES,
        ge=0,
        le=MAX_GRADCAM_VIDEO_FRAMES,
    ),
) -> VideoPredictionResponse:
    if file.content_type not in ALLOWED_VIDEO_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload an MP4, MOV, AVI, or WebM video.",
        )

    video_bytes = await file.read(MAX_VIDEO_UPLOAD_BYTES + 1)
    if len(video_bytes) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Video exceeds the "
                f"{MAX_VIDEO_UPLOAD_BYTES // (1024 * 1024)} MiB upload limit."
            ),
        )

    try:
        response = await run_in_threadpool(
            get_video_service(request).predict_video,
            video_bytes,
            file.filename or "uploaded-video",
            file.content_type or "",
            model_id,
            frame_interval_seconds=frame_interval_seconds,
            max_duration_seconds=MAX_VIDEO_DURATION_SECONDS,
            max_frames=max_frames,
            max_gradcam_frames=max_gradcam_frames,
        )
        history_record = await run_in_threadpool(
            get_history_service(request).create,
            response,
            file.filename,
            media_type="video",
            frames_analyzed=response.frames_analyzed,
            duration_seconds=response.duration_seconds,
            frame_interval_seconds=response.frame_interval_seconds,
            aggregation_method=response.aggregation_method,
        )
        return response.model_copy(
            update={
                "history_id": history_record.id,
                "filename": history_record.filename,
                "analyzed_at": history_record.analyzed_at,
            }
        )
    except InvalidVideoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceError as exc:
        logger.exception("Video inference failed for model %s", model_id, exc_info=exc)
        raise HTTPException(
            status_code=500,
            detail="Video inference or selected-frame explanation generation failed.",
        ) from exc
    except OSError as exc:
        logger.exception("Could not save video prediction history", exc_info=exc)
        raise HTTPException(
            status_code=500,
            detail="Video prediction completed, but its history could not be saved.",
        ) from exc
