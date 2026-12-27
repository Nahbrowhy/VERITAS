from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.settings import (
    CORS_ORIGINS,
    HISTORY_DATABASE_PATH,
    PREDICTIONS_DIR,
    RESULTS_DIR,
)
from backend.app.services.history_service import HistoryService
from backend.app.services.model_service import ModelService
from backend.app.services.video_service import VideoService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    app.state.model_service = ModelService()
    app.state.history_service = HistoryService(HISTORY_DATABASE_PATH, PREDICTIONS_DIR)
    app.state.video_service = VideoService(
        app.state.model_service,
        PREDICTIONS_DIR,
    )
    yield


app = FastAPI(
    title="VERITAS – Explainable Deepfake Detection System",
    description=(
        "VERITAS – Explainable Deepfake Detection System. Detect. Explain. Verify. "
        "An explainable deepfake detection platform that uses deep learning to "
        "identify manipulated facial images and provides visual explanations through "
        "Grad-CAM."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.include_router(router)
app.mount(
    "/results",
    StaticFiles(directory=str(RESULTS_DIR), check_dir=False),
    name="results",
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "VERITAS – Explainable Deepfake Detection System",
        "tagline": "Detect. Explain. Verify.",
        "docs": "/docs",
        "health": "/api/health",
    }
