from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.core.settings import (
    ALLOWED_CONTENT_TYPES,
    MAX_UPLOAD_BYTES,
)
from backend.app.models.prediction import (
    HealthResponse,
    HistoryListResponse,
    HistoryRecord,
    ModelInfoResponse,
    PredictionResponse,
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
