from __future__ import annotations

import math
import statistics
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.app.models.prediction import (
    Probabilities,
    VideoAggregationSignals,
    VideoFramePrediction,
    VideoGradCAMFrame,
    VideoPredictionResponse,
)
from backend.app.services.model_service import (
    InferenceError,
    ModelUnavailableError,
    ModelService,
    UnknownModelError,
)
from ml.explainability.gradcam import save_explanation_panel


class InvalidVideoError(Exception):
    pass


@dataclass(frozen=True)
class ExtractedVideo:
    fps: float
    duration_seconds: float
    frames: list[tuple[int, float, Image.Image]]


@dataclass(frozen=True)
class VideoAggregation:
    mean_fake_probability: float
    median_fake_probability: float
    maximum_fake_probability: float
    suspicious_frame_proportion: float
    suspicious_frame_count: int
    prediction: str


def calculate_video_aggregation(
    fake_probabilities: list[float],
    decision_threshold: float,
) -> VideoAggregation:
    if not fake_probabilities:
        raise ValueError("At least one frame probability is required.")
    if not 0 <= decision_threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in fake_probabilities):
        raise ValueError("Frame fake probabilities must be finite values between 0 and 1.")

    mean_value = float(sum(fake_probabilities) / len(fake_probabilities))
    median_value = float(statistics.median(fake_probabilities))
    maximum_value = float(max(fake_probabilities))
    suspicious_count = sum(
        1 for value in fake_probabilities if value >= decision_threshold
    )
    suspicious_proportion = suspicious_count / len(fake_probabilities)
    return VideoAggregation(
        mean_fake_probability=mean_value,
        median_fake_probability=median_value,
        maximum_fake_probability=maximum_value,
        suspicious_frame_proportion=suspicious_proportion,
        suspicious_frame_count=suspicious_count,
        prediction="FAKE" if median_value >= decision_threshold else "REAL",
    )


class VideoService:
    def __init__(
        self,
        model_service: ModelService,
        predictions_dir: Path,
    ) -> None:
        self.model_service = model_service
        self.predictions_dir = predictions_dir
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

    def extract_uniform_frames(
        self,
        video_bytes: bytes,
        *,
        filename_suffix: str,
        frame_interval_seconds: float,
        max_duration_seconds: float,
        max_frames: int,
    ) -> ExtractedVideo:
        if frame_interval_seconds <= 0:
            raise InvalidVideoError("Frame sampling interval must be greater than zero.")
        if max_frames < 1:
            raise InvalidVideoError("Maximum frame count must be at least 1.")

        suffix = filename_suffix if filename_suffix in {".mp4", ".mov", ".avi", ".webm"} else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(video_bytes)
            temporary_path = Path(temporary.name)

        capture = None
        try:
            capture = cv2.VideoCapture(str(temporary_path))
            if not capture.isOpened():
                raise InvalidVideoError("The uploaded file is not a readable supported video.")

            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not math.isfinite(fps) or fps <= 0:
                raise InvalidVideoError("The video has an invalid or unreadable frame rate.")
            if frame_count < 1 or width < 1 or height < 1:
                raise InvalidVideoError("The video contains no readable frame dimensions.")

            duration = float(frame_count) / fps
            if not math.isfinite(duration) or duration <= 0:
                raise InvalidVideoError("The video duration could not be determined.")
            if duration > max_duration_seconds:
                raise InvalidVideoError(
                    f"Video duration exceeds the {max_duration_seconds:.0f}-second limit."
                )

            timestamps: list[float] = []
            timestamp = 0.0
            while timestamp < duration and len(timestamps) < max_frames:
                timestamps.append(timestamp)
                timestamp += frame_interval_seconds
            if not timestamps:
                timestamps = [0.0]

            extracted: list[tuple[int, float, Image.Image]] = []
            seen_frame_indexes: set[int] = set()
            for timestamp in timestamps:
                frame_index = min(
                    max(0, int(round(timestamp * fps))),
                    frame_count - 1,
                )
                if frame_index in seen_frame_indexes:
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, bgr_frame = capture.read()
                if not success or bgr_frame is None or bgr_frame.size == 0:
                    continue
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                actual_timestamp = frame_index / fps
                extracted.append(
                    (
                        frame_index,
                        actual_timestamp,
                        Image.fromarray(rgb_frame, mode="RGB"),
                    )
                )
                seen_frame_indexes.add(frame_index)

            if not extracted:
                raise InvalidVideoError("The video has no readable frames.")
            return ExtractedVideo(
                fps=fps,
                duration_seconds=duration,
                frames=extracted,
            )
        except (cv2.error, OSError, ValueError) as exc:
            raise InvalidVideoError(f"The uploaded file could not be decoded: {exc}") from exc
        finally:
            if capture is not None:
                capture.release()
            temporary_path.unlink(missing_ok=True)

    def predict_video(
        self,
        video_bytes: bytes,
        filename: str,
        content_type: str,
        model_id: str,
        *,
        frame_interval_seconds: float,
        max_duration_seconds: float,
        max_frames: int,
        max_gradcam_frames: int,
    ) -> VideoPredictionResponse:
        del content_type
        started = time.perf_counter()
        suffix = Path(filename).suffix.lower() or ".mp4"
        extracted = self.extract_uniform_frames(
            video_bytes,
            filename_suffix=suffix,
            frame_interval_seconds=frame_interval_seconds,
            max_duration_seconds=max_duration_seconds,
            max_frames=max_frames,
        )
        threshold = self.model_service.get_decision_threshold(model_id)
        frame_predictions: list[VideoFramePrediction] = []
        inference_results: list[tuple[int, float, object]] = []

        for frame_index, timestamp, frame in extracted.frames:
            try:
                inference = self.model_service.predict_pil_frame(
                    frame,
                    model_id,
                    include_gradcam=False,
                )
            except (InferenceError, ModelUnavailableError, UnknownModelError):
                raise
            real_probability = inference.probabilities[0]
            fake_probability = inference.probabilities[1]
            prediction = "FAKE" if fake_probability >= threshold else "REAL"
            frame_predictions.append(
                VideoFramePrediction(
                    timestamp_seconds=round(timestamp, 3),
                    frame_index=frame_index,
                    prediction=prediction,
                    confidence=float(inference.confidence),
                    probabilities=Probabilities(
                        real=real_probability,
                        fake=fake_probability,
                    ),
                )
            )
            inference_results.append((frame_index, timestamp, frame))

        fake_probabilities = [
            frame.probabilities.fake for frame in frame_predictions
        ]
        aggregation = calculate_video_aggregation(
            fake_probabilities,
            threshold,
        )

        suspicious_timestamps = [
            frame.timestamp_seconds
            for frame in frame_predictions
            if frame.prediction == "FAKE"
        ]

        selected_frames = sorted(
            frame_predictions,
            key=lambda frame: frame.probabilities.fake,
            reverse=True,
        )[:max_gradcam_frames]
        gradcam_by_index = {
            frame.frame_index: frame for frame in selected_frames
        }
        original_frames = {
            frame_index: frame
            for frame_index, _timestamp, frame in inference_results
        }
        gradcam_frames: list[VideoGradCAMFrame] = []
        for frame_index, frame_prediction in gradcam_by_index.items():
            original = original_frames[frame_index]
            inference = self.model_service.predict_pil_frame(
                original,
                model_id,
                include_gradcam=True,
            )
            heatmap = inference.heatmap
            if heatmap is None:
                continue
            filename = f"{uuid.uuid4().hex}_gradcam.jpg"
            output_path = self.predictions_dir / filename
            save_explanation_panel(original, np.asarray(heatmap), output_path)
            gradcam_frames.append(
                VideoGradCAMFrame(
                    timestamp_seconds=frame_prediction.timestamp_seconds,
                    frame_index=frame_index,
                    prediction=frame_prediction.prediction,
                    fake_probability=frame_prediction.probabilities.fake,
                    explanation_url=f"/results/predictions/{filename}",
                )
            )

        elapsed_ms = (time.perf_counter() - started) * 1000
        aggregate_fake = aggregation.median_fake_probability
        aggregate_real = 1.0 - aggregate_fake
        loaded_name = self.model_service.configs[model_id]["name"]
        return VideoPredictionResponse(
            model_id=model_id,
            model_name=str(loaded_name),
            prediction=aggregation.prediction,
            confidence=max(aggregate_real, aggregate_fake),
            probabilities=Probabilities(real=aggregate_real, fake=aggregate_fake),
            decision_threshold=threshold,
            aggregation_method="median_fake_probability",
            aggregation_signals=VideoAggregationSignals(
                mean_fake_probability=aggregation.mean_fake_probability,
                median_fake_probability=aggregation.median_fake_probability,
                maximum_fake_probability=aggregation.maximum_fake_probability,
                suspicious_frame_proportion=aggregation.suspicious_frame_proportion,
                suspicious_frame_count=aggregation.suspicious_frame_count,
            ),
            frames_analyzed=len(frame_predictions),
            duration_seconds=round(extracted.duration_seconds, 3),
            frame_interval_seconds=frame_interval_seconds,
            fps=extracted.fps,
            frame_predictions=frame_predictions,
            suspicious_timestamps_seconds=suspicious_timestamps,
            gradcam_frames=gradcam_frames,
            explanation_url=(
                gradcam_frames[0].explanation_url if gradcam_frames else None
            ),
            processing_time_ms=round(elapsed_ms, 2),
        )
