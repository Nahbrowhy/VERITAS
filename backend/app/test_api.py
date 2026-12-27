import io
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.settings import PREDICTIONS_DIR
from backend.app.main import app
from backend.app.models.prediction import PredictionResponse, Probabilities
from backend.app.services.history_service import HistoryService
from backend.app.services.model_service import (
    InferenceError,
    ModelService,
    ModelUnavailableError,
)


def jpeg_bytes() -> bytes:
    image = Image.new("RGB", (128, 128), color=(100, 120, 140))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class PredictionAPITests(unittest.TestCase):
    def test_live_camera_frame_predictions_for_both_models(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            history_service = HistoryService(
                Path(temporary_directory) / "history.sqlite3",
                PREDICTIONS_DIR,
            )
            with TestClient(app) as client:
                client.app.state.history_service = history_service
                for model_id in ("model_a", "model_b"):
                    with self.subTest(model_id=model_id):
                        response = client.post(
                            "/api/predict-frame",
                            data={"model_id": model_id},
                            files={
                                "file": (
                                    "camera-frame.jpg",
                                    jpeg_bytes(),
                                    "image/jpeg",
                                )
                            },
                        )
                        self.assertEqual(response.status_code, 200, response.text)
                        body = response.json()
                        self.assertEqual(body["model_id"], model_id)
                        self.assertEqual(
                            body["analysis_type"],
                            "sampled_frame_live",
                        )
                        self.assertIn(body["prediction"], ("REAL", "FAKE"))
                        self.assertAlmostEqual(
                            body["probabilities"]["real"]
                            + body["probabilities"]["fake"],
                            1.0,
                            places=5,
                        )
                        self.assertTrue(body["analyzed_at"])
                        self.assertGreater(body["processing_time_ms"], 0)

                corrupted = client.post(
                    "/api/predict-frame",
                    files={
                        "file": (
                            "camera-frame.jpg",
                            b"not a jpeg",
                            "image/jpeg",
                        )
                    },
                )
                self.assertEqual(corrupted.status_code, 400)

                unsupported = client.post(
                    "/api/predict-frame",
                    files={
                        "file": (
                            "camera-frame.png",
                            b"not used",
                            "image/png",
                        )
                    },
                )
                self.assertEqual(unsupported.status_code, 415)
                self.assertEqual(client.get("/api/history").json()["total"], 0)

    def test_history_delete_routes_allow_browser_preflight(self) -> None:
        client = TestClient(app)
        for path in ("/api/history", "/api/history/example-id"):
            with self.subTest(path=path):
                response = client.options(
                    path,
                    headers={
                        "Origin": "http://localhost:3000",
                        "Access-Control-Request-Method": "DELETE",
                    },
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.headers["access-control-allow-origin"],
                    "http://localhost:3000",
                )
                self.assertIn(
                    "DELETE",
                    response.headers["access-control-allow-methods"],
                )

    def test_both_model_predictions_and_validation_errors(self) -> None:
        generated_explanations: list[Path] = []
        history_directory = tempfile.TemporaryDirectory()
        try:
            with TestClient(app) as client:
                self.assertEqual(
                    client.get("/").json()["name"],
                    "VERITAS – Explainable Deepfake Detection System",
                )
                self.assertEqual(
                    client.get("/openapi.json").json()["info"]["title"],
                    "VERITAS – Explainable Deepfake Detection System",
                )
                history_service = HistoryService(
                    Path(history_directory.name) / "history.sqlite3",
                    PREDICTIONS_DIR,
                )
                client.app.state.history_service = history_service
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertTrue(health.json()["model_loaded"])
                self.assertEqual(
                    health.json()["loaded_model_ids"],
                    ["model_a", "model_b"],
                )

                info = client.get("/api/model-info")
                self.assertEqual(info.status_code, 200)
                self.assertEqual(info.json()["architecture"], "EfficientNet-B0")
                self.assertEqual(info.json()["dataset"], "DeepGuard")
                self.assertNotIn("test_metrics", info.json())
                self.assertNotIn("validation_metrics", info.json())
                model_options = {model["id"]: model for model in info.json()["models"]}
                self.assertEqual(set(model_options), {"model_a", "model_b"})
                self.assertTrue(model_options["model_a"]["model_loaded"])
                self.assertTrue(model_options["model_b"]["model_loaded"])
                self.assertEqual(model_options["model_a"]["decision_threshold"], 0.5)
                self.assertEqual(
                    model_options["model_b"]["decision_threshold"],
                    0.22618484497070312,
                )

                evaluation = client.get("/api/evaluation")
                self.assertEqual(evaluation.status_code, 200)
                evaluation_data = evaluation.json()
                self.assertIsNotNone(
                    evaluation_data["models"]["model_a"]["test_metrics"]
                )
                self.assertIsNone(
                    evaluation_data["models"]["model_b"]["test_metrics"]
                )
                self.assertEqual(
                    evaluation_data["datasets"]["df40_extracted_test_inventory"][
                        "total_files"
                    ],
                    3212,
                )
                self.assertFalse(
                    evaluation_data["explainability"]["quantitative_results_present"]
                )
                self.assertEqual(
                    len(
                        evaluation_data["models"]["model_a"][
                            "training_history"
                        ]
                    ),
                    6,
                )

                prediction_ids: dict[str, str] = {}
                for model_id, threshold, filename, stored_filename in (
                    ("model_a", 0.5, "../../baseline_sample.jpg", "baseline_sample.jpg"),
                    ("model_b", 0.22618484497070312, "combined_sample.jpg", "combined_sample.jpg"),
                ):
                    prediction = client.post(
                        "/api/predict",
                        data={"model_id": model_id},
                        files={"file": (filename, jpeg_bytes(), "image/jpeg")},
                    )
                    self.assertEqual(prediction.status_code, 200, prediction.text)
                    response = prediction.json()
                    self.assertEqual(response["model_id"], model_id)
                    self.assertTrue(response["history_id"])
                    self.assertEqual(response["filename"], stored_filename)
                    self.assertTrue(response["analyzed_at"])
                    prediction_ids[model_id] = response["history_id"]
                    self.assertTrue(response["model_name"])
                    self.assertAlmostEqual(response["decision_threshold"], threshold)
                    self.assertEqual(
                        response["prediction"],
                        "FAKE"
                        if response["probabilities"]["fake"] >= threshold
                        else "REAL",
                    )
                    self.assertAlmostEqual(
                        response["probabilities"]["real"]
                        + response["probabilities"]["fake"],
                        1.0,
                        places=5,
                    )
                    self.assertGreaterEqual(response["confidence"], 0.0)
                    self.assertGreater(response["processing_time_ms"], 0)
                    self.assertTrue(
                        response["explanation_url"].startswith("/results/predictions/")
                    )
                    filename = Path(urlparse(response["explanation_url"]).path).name
                    self.assertTrue(filename.endswith("_gradcam.jpg"))
                    generated_explanations.append(PREDICTIONS_DIR / filename)

                    visualization = client.get(response["explanation_url"])
                    self.assertEqual(visualization.status_code, 200)
                    self.assertEqual(visualization.headers["content-type"], "image/jpeg")

                history = client.get("/api/history", params={"search": "sample"})
                self.assertEqual(history.status_code, 200, history.text)
                self.assertEqual(history.json()["total"], 2)
                self.assertEqual(
                    {item["model_id"] for item in history.json()["items"]},
                    {"model_a", "model_b"},
                )
                self.assertEqual(
                    client.get(
                        "/api/history",
                        params={"prediction": "REAL"},
                    ).json()["total"]
                    + client.get(
                        "/api/history",
                        params={"prediction": "FAKE"},
                    ).json()["total"],
                    2,
                )
                self.assertEqual(
                    client.get(
                        "/api/history",
                        params={"model_id": "model_b"},
                    ).json()["items"][0]["id"],
                    prediction_ids["model_b"],
                )
                self.assertEqual(
                    client.get(
                        "/api/history",
                        params={"model_id": "model_a"},
                    ).json()["items"][0]["id"],
                    prediction_ids["model_a"],
                )
                newest_order = [
                    record["id"]
                    for record in client.get(
                        "/api/history",
                        params={"sort": "newest"},
                    ).json()["items"]
                ]
                oldest_order = [
                    record["id"]
                    for record in client.get(
                        "/api/history",
                        params={"sort": "oldest"},
                    ).json()["items"]
                ]
                self.assertEqual(oldest_order, list(reversed(newest_order)))
                self.assertEqual(
                    client.get(
                        "/api/history",
                        params={"limit": 1, "offset": 1},
                    ).json()["items"][0]["id"],
                    newest_order[1],
                )
                self.assertEqual(
                    client.get(
                        "/api/history",
                        params={"model_id": "invalid"},
                    ).status_code,
                    422,
                )

                restarted_history = HistoryService(
                    Path(history_directory.name) / "history.sqlite3",
                    PREDICTIONS_DIR,
                )
                self.assertEqual(restarted_history.list().total, 2)
                model_a_record = client.get(
                    f"/api/history/{prediction_ids['model_a']}"
                )
                self.assertEqual(model_a_record.status_code, 200)
                self.assertTrue(model_a_record.json()["explanation_available"])

                generated_explanations[0].unlink()
                unavailable_explanation = client.get(
                    f"/api/history/{prediction_ids['model_a']}"
                )
                self.assertEqual(unavailable_explanation.status_code, 200)
                self.assertFalse(unavailable_explanation.json()["explanation_available"])
                self.assertIsNone(unavailable_explanation.json()["explanation_url"])

                delete_one = client.delete(
                    f"/api/history/{prediction_ids['model_a']}"
                )
                self.assertEqual(delete_one.status_code, 204)
                self.assertEqual(
                    client.get(f"/api/history/{prediction_ids['model_a']}").status_code,
                    404,
                )
                clear_result = client.delete("/api/history")
                self.assertEqual(clear_result.status_code, 200)
                self.assertEqual(clear_result.json()["deleted_count"], 1)
                self.assertEqual(client.get("/api/history").json()["total"], 0)
                self.assertFalse(generated_explanations[1].exists())
                self.assertEqual(
                    client.delete("/api/history/not-a-uuid").status_code,
                    404,
                )

                unsupported = client.post(
                    "/api/predict",
                    files={"file": ("sample.txt", b"no image", "text/plain")},
                )
                self.assertEqual(unsupported.status_code, 415)

                invalid_image = client.post(
                    "/api/predict",
                    files={"file": ("sample.jpg", b"not a jpeg", "image/jpeg")},
                )
                self.assertEqual(invalid_image.status_code, 400)

                oversized = client.post(
                    "/api/predict",
                    files={
                        "file": (
                            "large.jpg",
                            b"x" * (10 * 1024 * 1024 + 1),
                            "image/jpeg",
                        )
                    },
                )
                self.assertEqual(oversized.status_code, 413)

                unknown_model = client.post(
                    "/api/predict",
                    data={"model_id": "not-a-model"},
                    files={"file": ("sample.jpg", jpeg_bytes(), "image/jpeg")},
                )
                self.assertEqual(unknown_model.status_code, 400)

                with patch.object(
                    client.app.state.model_service,
                    "predict",
                    side_effect=InferenceError("synthetic inference failure"),
                ):
                    failed_inference = client.post(
                        "/api/predict",
                        files={"file": ("sample.jpg", jpeg_bytes(), "image/jpeg")},
                    )
                self.assertEqual(failed_inference.status_code, 500)
                self.assertEqual(
                    failed_inference.json()["detail"],
                    "Image inference or explanation generation failed.",
                )

                previous_service = client.app.state.model_service
                with tempfile.TemporaryDirectory() as temporary_directory:
                    client.app.state.model_service = ModelService(
                        checkpoint_paths={
                            "model_a": Path(temporary_directory) / "missing_a.pt",
                            "model_b": Path(temporary_directory) / "missing_b.pt",
                        },
                        predictions_dir=Path(temporary_directory) / "predictions",
                    )
                    try:
                        unavailable = client.post(
                            "/api/predict",
                            files={
                                "file": (
                                    "sample.jpg",
                                    jpeg_bytes(),
                                    "image/jpeg",
                                )
                            },
                        )
                        self.assertEqual(unavailable.status_code, 503)
                        self.assertIn("checkpoint is missing", unavailable.json()["detail"])
                    finally:
                        client.app.state.model_service = previous_service
        finally:
            for generated_explanation in generated_explanations:
                generated_explanation.unlink(missing_ok=True)
            history_directory.cleanup()

    def test_missing_checkpoint_never_returns_a_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            service = ModelService(
                checkpoint_paths={
                    "model_a": Path(temporary_directory) / "missing_a.pt",
                    "model_b": Path(temporary_directory) / "missing_b.pt",
                },
                predictions_dir=Path(temporary_directory) / "predictions",
            )
            self.assertFalse(service.model_loaded)
            with self.assertRaises(ModelUnavailableError):
                service.predict(jpeg_bytes(), "image/jpeg", "model_a")

    def test_history_sanitizes_filenames_and_rejects_traversal_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            outside_file = root / "outside.jpg"
            outside_file.write_text("must remain", encoding="utf-8")
            service = HistoryService(
                root / "history.sqlite3",
                root / "predictions",
            )
            response = PredictionResponse(
                model_id="model_a",
                model_name="Model A",
                prediction="REAL",
                confidence=0.8,
                probabilities=Probabilities(real=0.8, fake=0.2),
                decision_threshold=0.5,
                explanation_url="/results/predictions/../../outside.jpg",
                processing_time_ms=12.5,
            )
            record = service.create(response, "..\\..\\private.jpg")
            self.assertEqual(record.filename, "private.jpg")
            self.assertFalse(record.explanation_available)
            service.delete(record.id)
            self.assertTrue(outside_file.is_file())


if __name__ == "__main__":
    unittest.main()
