from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODEL_CONFIG_PATHS = {
    "model_a": CONFIGS_DIR / "model_a_config.json",
    "model_b": CONFIGS_DIR / "model_b_config.json",
}
MODEL_CHECKPOINT_OVERRIDES = {
    "model_a": (
        Path(os.environ["DEEPFAKE_CHECKPOINT"]).resolve()
        if os.environ.get("DEEPFAKE_CHECKPOINT")
        else None
    ),
    "model_b": (
        Path(os.environ["DEEPFAKE_MODEL_B_CHECKPOINT"]).resolve()
        if os.environ.get("DEEPFAKE_MODEL_B_CHECKPOINT")
        else None
    ),
}
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
HISTORY_DATABASE_PATH = RESULTS_DIR / "prediction_history.sqlite3"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}
MAX_VIDEO_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_VIDEO_CONTENT_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/webm",
}
MAX_VIDEO_DURATION_SECONDS = 300.0
VIDEO_FRAME_INTERVAL_SECONDS = 1.0
MAX_VIDEO_FRAMES = 120
MAX_GRADCAM_VIDEO_FRAMES = 6
LIVE_FRAME_MAX_BYTES = 2 * 1024 * 1024
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "DEEPFAKE_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
