import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.core.settings import PREDICTIONS_DIR
from backend.app.main import app
from backend.app.services.history_service import HistoryService
from backend.app.services.video_service import (
    InvalidVideoError,
    calculate_video_aggregation,
)


def create_test_video_bytes(
    *,
    frame_count: int = 20,
    width: int = 160,
    height: int = 120,
    fps: float = 10.0,
) -> tuple[bytes, str]:
    with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create a test AVI.")
        for index in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = index * 8 % 255
            frame[:, :, 1] = 80
            frame[:, :, 2] = 160
            writer.write(frame)
    finally:
        writer.release()
    return temporary_path.read_bytes(), str(temporary_path)


class VideoAggregationTests(unittest.TestCase):
    def test_aggregation_signals_are_calculated_independently(self) -> None:
        result = calculate_video_aggregation(
            [0.10, 0.20, 0.80, 0.90],
            0.5,
        )
        self.assertAlmostEqual(result.mean_fake_probability, 0.50)
        self.assertAlmostEqual(result.median_fake_probability, 0.50)
        self.assertAlmostEqual(result.maximum_fake_probability, 0.90)
        self.assertAlmostEqual(result.suspicious_frame_proportion, 0.50)
        self.assertEqual(result.suspicious_frame_count, 2)
        self.assertEqual(result.prediction, "FAKE")

    def test_aggregation_rejects_invalid_probabilities(self) -> None:
        with self.assertRaises(ValueError):
            calculate_video_aggregation([], 0.5)
        with self.assertRaises(ValueError):
            calculate_video_aggregation([1.2], 0.5)


class VideoAPITests(unittest.TestCase):
    def test_invalid_and_corrupted_video_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            history_service = HistoryService(
                Path(temporary_directory) / "history.sqlite3",
                PREDICTIONS_DIR,
            )
            with TestClient(app) as client:
                client.app.state.history_service = history_service

                unsupported = client.post(
                    "/api/predict-video",
                    files={"file": ("sample.txt", b"text", "text/plain")},
                )
                self.assertEqual(unsupported.status_code, 415)

                corrupted = client.post(
                    "/api/predict-video",
                    files={"file": ("corrupted.avi", b"not a video", "video/x-msvideo")},
                )
                self.assertEqual(corrupted.status_code, 400)
                self.assertIn("readable", corrupted.json()["detail"].lower())

    def test_both_models_accept_valid_video_and_store_history(self) -> None:
        video_bytes, temporary_video_path = create_test_video_bytes(
            frame_count=50,
            width=160,
            height=120,
        )
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                history_service = HistoryService(
                    Path(temporary_directory) / "history.sqlite3",
                    PREDICTIONS_DIR,
                )
                with TestClient(app) as client:
                    client.app.state.history_service = history_service
                    generated_gradcam_paths: list[Path] = []
                    for model_id in ("model_a", "model_b"):
                        with self.subTest(model_id=model_id):
                            response = client.post(
                                "/api/predict-video",
                                data={
                                    "model_id": model_id,
                                    "frame_interval_seconds": "1",
                                    "max_frames": "5",
                                    "max_gradcam_frames": "2",
                                },
                                files={
                                    "file": (
                                        "sample.avi",
                                        video_bytes,
                                        "video/x-msvideo",
                                    )
                                },
                            )
                            self.assertEqual(response.status_code, 200, response.text)
                            body = response.json()
                            self.assertEqual(body["model_id"], model_id)
                            self.assertEqual(body["analysis_type"], "frame_based_video")
                            self.assertEqual(body["frames_analyzed"], 5)
                            self.assertEqual(len(body["frame_predictions"]), 5)
                            self.assertEqual(
                                set(body["aggregation_signals"]),
                                {
                                    "mean_fake_probability",
                                    "median_fake_probability",
                                    "maximum_fake_probability",
                                    "suspicious_frame_proportion",
                                    "suspicious_frame_count",
                                },
                            )
                            self.assertEqual(
                                body["aggregation_method"],
                                "median_fake_probability",
                            )
                            self.assertTrue(body["history_id"])
                            self.assertEqual(body["filename"], "sample.avi")
                            self.assertLessEqual(len(body["gradcam_frames"]), 2)
                            for frame in body["gradcam_frames"]:
                                generated_gradcam_paths.append(
                                    PREDICTIONS_DIR / Path(frame["explanation_url"]).name
                                )

                    history = client.get("/api/history")
                    self.assertEqual(history.status_code, 200)
                    self.assertEqual(history.json()["total"], 2)
                    self.assertTrue(
                        all(
                            item["media_type"] == "video"
                            for item in history.json()["items"]
                        )
                    )
                    self.assertTrue(
                        all(
                            item["frames_analyzed"] == 5
                            for item in history.json()["items"]
                        )
                    )
                    clear_result = client.delete("/api/history")
                    self.assertEqual(clear_result.status_code, 200)
                    self.assertEqual(clear_result.json()["deleted_count"], 2)
                    self.assertTrue(
                        all(not path.exists() for path in generated_gradcam_paths)
                    )
        finally:
            Path(temporary_video_path).unlink(missing_ok=True)

    def test_video_no_readable_frames_is_reported_as_bad_request(self) -> None:
        video_bytes, temporary_video_path = create_test_video_bytes(frame_count=20)
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                history_service = HistoryService(
                    Path(temporary_directory) / "history.sqlite3",
                    PREDICTIONS_DIR,
                )
                with TestClient(app) as client:
                    client.app.state.history_service = history_service
                    with patch(
                        "backend.app.services.video_service.VideoService.extract_uniform_frames",
                        side_effect=InvalidVideoError(
                            "The video has no readable frames."
                        ),
                    ):
                        response = client.post(
                            "/api/predict-video",
                            files={
                                "file": (
                                    "no-frames.avi",
                                    video_bytes,
                                    "video/x-msvideo",
                                )
                            },
                        )
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("no readable frames", response.json()["detail"])
        finally:
            Path(temporary_video_path).unlink(missing_ok=True)

    def test_uniform_frame_extraction_is_configurable(self) -> None:
        video_bytes, temporary_video_path = create_test_video_bytes(
            frame_count=30,
            fps=10.0,
        )
        try:
            with TestClient(app) as client:
                video_service = client.app.state.video_service
                extracted = video_service.extract_uniform_frames(
                    video_bytes,
                    filename_suffix=".avi",
                    frame_interval_seconds=0.5,
                    max_duration_seconds=300,
                    max_frames=5,
                )
                self.assertEqual(extracted.fps, 10.0)
                self.assertEqual(len(extracted.frames), 5)
                timestamps = [timestamp for _index, timestamp, _frame in extracted.frames]
                self.assertEqual(timestamps, [0.0, 0.5, 1.0, 1.5, 2.0])
        finally:
            Path(temporary_video_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
