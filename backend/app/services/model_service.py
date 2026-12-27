from __future__ import annotations

import csv
import io
import json
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision.models import efficientnet_b0

from ml.constants import CLASS_TO_INDEX
from backend.app.core.settings import (
    MODEL_CHECKPOINT_OVERRIDES,
    MODEL_CONFIG_PATHS,
    PROJECT_ROOT,
    PREDICTIONS_DIR,
)
from backend.app.models.prediction import PredictionResponse, Probabilities
from ml.explainability.gradcam import generate_gradcam, save_explanation_panel
from ml.training.data import build_preprocessing


CLASS_TO_IDX = CLASS_TO_INDEX


class ModelUnavailableError(Exception):
    pass


class UnknownModelError(Exception):
    pass


class InvalidImageError(Exception):
    pass


class InferenceError(Exception):
    pass


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    name: str
    model: nn.Module
    input_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    decision_threshold: float
    best_epoch: int | None
    best_validation_loss: float | None


@dataclass(frozen=True)
class FrameInference:
    class_index: int
    confidence: float
    probabilities: tuple[float, float]
    heatmap: object | None = None


class ModelService:
    def __init__(
        self,
        checkpoint_paths: Mapping[str, Path] | None = None,
        predictions_dir: Path = PREDICTIONS_DIR,
    ) -> None:
        self.predictions_dir = predictions_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.configs: dict[str, dict[str, object]] = {}
        self.models: dict[str, LoadedModel] = {}
        self.checkpoint_paths: dict[str, Path] = {}
        self._prediction_lock = threading.Lock()

        overrides = checkpoint_paths or {}
        unexpected_ids = set(overrides) - set(MODEL_CONFIG_PATHS)
        if unexpected_ids:
            raise ValueError(f"Unknown model ids in checkpoint overrides: {sorted(unexpected_ids)}")

        for model_id, config_path in MODEL_CONFIG_PATHS.items():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict) or config.get("id") != model_id:
                raise ValueError(f"Invalid model configuration: {config_path}")
            self.configs[model_id] = config
            checkpoint_path = overrides.get(
                model_id,
                MODEL_CHECKPOINT_OVERRIDES[model_id]
                or PROJECT_ROOT / str(config["checkpoint"]),
            )
            self.checkpoint_paths[model_id] = checkpoint_path.resolve()
            if checkpoint_path.is_file():
                self.models[model_id] = self._load_checkpoint(
                    model_id,
                    config,
                    self.checkpoint_paths[model_id],
                )

    @property
    def model_loaded(self) -> bool:
        return bool(self.models)

    @property
    def loaded_model_ids(self) -> list[str]:
        return list(self.models)

    def _load_checkpoint(
        self,
        model_id: str,
        config: dict[str, object],
        checkpoint_path: Path,
    ) -> LoadedModel:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Checkpoint must contain a dictionary: {checkpoint_path}")
        if checkpoint.get("architecture") != config.get("architecture"):
            raise ValueError(
                f"Checkpoint architecture does not match {model_id} configuration."
            )

        state_dict_key = str(config["state_dict_key"])
        mapping_key = str(config["class_mapping_key"])
        state_dict = checkpoint.get(state_dict_key)
        class_mapping = checkpoint.get(mapping_key)
        configured_mapping = config.get("class_to_idx")
        if not isinstance(state_dict, Mapping):
            raise ValueError(
                f"Checkpoint is missing its configured {state_dict_key!r} state dictionary."
            )
        if class_mapping != configured_mapping or configured_mapping != {
            "REAL": 0,
            "FAKE": 1,
        }:
            raise ValueError(f"{model_id} checkpoint class mapping must be REAL=0 and FAKE=1.")

        configured_size = tuple(int(value) for value in config["input_size"])
        checkpoint_size = checkpoint.get("input_size")
        if isinstance(checkpoint_size, int):
            checkpoint_size = (checkpoint_size, checkpoint_size)
        else:
            checkpoint_size = tuple(int(value) for value in checkpoint_size)
        if len(configured_size) != 2 or min(configured_size) < 1:
            raise ValueError(f"{model_id} input size is invalid.")
        if checkpoint_size != configured_size:
            raise ValueError(f"{model_id} checkpoint input size does not match its configuration.")

        normalization = config["normalization"]
        if not isinstance(normalization, dict):
            raise ValueError(f"{model_id} normalization configuration is invalid.")
        mean = tuple(float(value) for value in normalization["mean"])
        std = tuple(float(value) for value in normalization["std"])
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ValueError(f"{model_id} normalization values are invalid.")

        decision_threshold = float(config["decision_threshold"])
        if not 0 <= decision_threshold <= 1:
            raise ValueError(f"{model_id} decision threshold must be between 0 and 1.")
        if config.get("gradcam_target_layer") != "features[-1]":
            raise ValueError(f"Unsupported Grad-CAM target layer for {model_id}.")

        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(configured_mapping),
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device).eval()

        best_epoch_value = checkpoint.get("best_epoch", checkpoint.get("epoch"))
        best_loss_value = checkpoint.get(
            "best_validation_loss",
            checkpoint.get("best_val_loss"),
        )
        return LoadedModel(
            model_id=model_id,
            name=str(config["name"]),
            model=model,
            input_size=(configured_size[0], configured_size[1]),
            mean=(mean[0], mean[1], mean[2]),
            std=(std[0], std[1], std[2]),
            decision_threshold=decision_threshold,
            best_epoch=int(best_epoch_value) if best_epoch_value is not None else None,
            best_validation_loss=(
                float(best_loss_value) if best_loss_value is not None else None
            ),
        )

    def model_info(self) -> dict[str, object]:
        default_config = self.configs["model_a"]
        model_options = []
        for model_id, config in self.configs.items():
            model_options.append(
                {
                    "id": model_id,
                    "name": config["name"],
                    "architecture": "EfficientNet-B0",
                    "input_size": list(config["input_size"]),
                    "decision_threshold": config["decision_threshold"],
                    "dataset": config["dataset"],
                    "model_loaded": model_id in self.models,
                }
            )
        info: dict[str, object] = {
            "architecture": "EfficientNet-B0",
            "input_size": list(default_config["input_size"]),
            "classes": ["REAL", "FAKE"],
            "model_loaded": self.model_loaded,
            "device": str(self.device),
            "dataset": default_config["dataset"],
            "dataset_revision": default_config.get("dataset_revision"),
            "decision_threshold": default_config["decision_threshold"],
            "default_model_id": "model_a",
            "models": model_options,
        }
        return info

    def evaluation_info(self) -> dict[str, object]:
        model_reports: dict[str, object] = {}
        for model_id, config in self.configs.items():
            result_paths = config.get("results", {})
            if not isinstance(result_paths, dict):
                result_paths = {}
            loaded = self.models.get(model_id)
            threshold_path = self._result_path(config, "threshold")
            model_reports[model_id] = {
                "id": model_id,
                "name": config["name"],
                "architecture": "EfficientNet-B0",
                "dataset": config["dataset"],
                "input_size": list(config["input_size"]),
                "decision_threshold": config["decision_threshold"],
                "threshold_artifact": self._read_optional_json(threshold_path),
                "model_loaded": loaded is not None,
                "best_epoch": (
                    loaded.best_epoch
                    if loaded is not None
                    else config.get("best_epoch")
                ),
                "best_validation_loss": (
                    loaded.best_validation_loss
                    if loaded is not None
                    else config.get("best_validation_loss")
                ),
                "validation_metrics": self._read_optional_json(
                    self._result_path(config, "validation")
                ),
                "test_metrics": self._read_optional_json(
                    self._result_path(config, "test")
                ),
                "training_history": self._read_optional_csv(
                    self._result_path(config, "history")
                ),
                "config": config,
            }

        return {
            "models": model_reports,
            "datasets": {
                "deepguard_inventory": self._read_required_json(
                    PROJECT_ROOT / "data" / "audit" / "dataset_inventory.json"
                ),
                "deepguard_split_summary": self._read_required_json(
                    PROJECT_ROOT / "data" / "splits" / "deepguard_split_summary.json"
                ),
                "df40_extracted_test_inventory": self._read_required_json(
                    PROJECT_ROOT / "data" / "audit" / "backup_df40_test_inventory.json"
                ),
            },
            "explainability": self._read_required_json(
                PROJECT_ROOT / "data" / "audit" / "explainability_experiment_inventory.json"
            ),
        }

    def _result_path(self, config: dict[str, object], key: str) -> Path:
        results = config.get("results", {})
        if not isinstance(results, dict) or key not in results:
            return PROJECT_ROOT / "__missing_evaluation_artifact__"
        return PROJECT_ROOT / str(results[key])

    @staticmethod
    def _read_optional_json(path: Path) -> object | None:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _read_required_json(path: Path) -> object:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _read_optional_csv(path: Path) -> list[dict[str, str]] | None:
        if not path.is_file():
            return None
        with path.open(encoding="utf-8", newline="") as history_file:
            return list(csv.DictReader(history_file))

    def predict(
        self,
        image_bytes: bytes,
        content_type: str,
        model_id: str = "model_a",
    ) -> PredictionResponse:
        if model_id not in self.configs:
            raise UnknownModelError(f"Unknown model id: {model_id}")
        loaded = self.models.get(model_id)
        if loaded is None:
            expected_path = self.checkpoint_paths[model_id]
            raise ModelUnavailableError(
                f"{self.configs[model_id]['name']} checkpoint is missing: {expected_path}"
            )

        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                supported_formats = {
                    "image/jpeg": "JPEG",
                    "image/png": "PNG",
                    "image/webp": "WEBP",
                }
                if source.format != supported_formats.get(content_type):
                    raise InvalidImageError(
                        "The uploaded image format does not match its content type."
                    )
                if source.width > 8192 or source.height > 8192:
                    raise InvalidImageError("Image dimensions exceed the 8192-pixel limit.")
                source.verify()
            with Image.open(io.BytesIO(image_bytes)) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")
        except InvalidImageError:
            raise
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            raise InvalidImageError(f"Uploaded file is not a valid image: {exc}") from exc

        started = time.perf_counter()
        try:
            preprocessing = build_preprocessing(
                loaded.input_size,
                loaded.mean,
                loaded.std,
            )
            input_tensor = preprocessing(original).unsqueeze(0).to(self.device)
            with self._prediction_lock:
                result = generate_gradcam(
                    loaded.model,
                    input_tensor,
                    self._gradcam_target_layer(loaded),
                    decision_threshold=loaded.decision_threshold,
                )
                filename = f"{uuid.uuid4().hex}_gradcam.jpg"
                output_path = self.predictions_dir / filename
                save_explanation_panel(original, result.heatmap, output_path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise InferenceError(
                f"Model inference or Grad-CAM generation failed: {exc}"
            ) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction = "FAKE" if result.class_index == 1 else "REAL"
        return PredictionResponse(
            model_id=loaded.model_id,
            model_name=loaded.name,
            prediction=prediction,
            confidence=result.confidence,
            probabilities=Probabilities(
                real=result.probabilities[0],
                fake=result.probabilities[1],
            ),
            decision_threshold=loaded.decision_threshold,
            explanation_url=f"/results/predictions/{filename}",
            processing_time_ms=round(elapsed_ms, 2),
        )

    def predict_pil_frame(
        self,
        original: Image.Image,
        model_id: str,
        *,
        include_gradcam: bool = False,
    ) -> FrameInference:
        if model_id not in self.configs:
            raise UnknownModelError(f"Unknown model id: {model_id}")
        loaded = self.models.get(model_id)
        if loaded is None:
            expected_path = self.checkpoint_paths[model_id]
            raise ModelUnavailableError(
                f"{self.configs[model_id]['name']} checkpoint is missing: {expected_path}"
            )

        rgb = original.convert("RGB")
        try:
            preprocessing = build_preprocessing(
                loaded.input_size,
                loaded.mean,
                loaded.std,
            )
            input_tensor = preprocessing(rgb).unsqueeze(0).to(self.device)
            with self._prediction_lock:
                if include_gradcam:
                    result = generate_gradcam(
                        loaded.model,
                        input_tensor,
                        self._gradcam_target_layer(loaded),
                        decision_threshold=loaded.decision_threshold,
                    )
                    probabilities = (
                        float(result.probabilities[0]),
                        float(result.probabilities[1]),
                    )
                    heatmap = result.heatmap
                    class_index = result.class_index
                    confidence = result.confidence
                else:
                    with torch.inference_mode():
                        logits = loaded.model(input_tensor)
                        probabilities_tensor = torch.softmax(logits, dim=1)[0]
                        probabilities = (
                            float(probabilities_tensor[0].detach().cpu().item()),
                            float(probabilities_tensor[1].detach().cpu().item()),
                        )
                        class_index = int(
                            probabilities[1] >= loaded.decision_threshold
                        )
                        confidence = float(probabilities[class_index])
                    heatmap = None
        except (OSError, RuntimeError, ValueError) as exc:
            raise InferenceError(
                f"Model inference or Grad-CAM generation failed: {exc}"
            ) from exc

        return FrameInference(
            class_index=class_index,
            confidence=confidence,
            probabilities=probabilities,
            heatmap=heatmap,
        )

    def get_decision_threshold(self, model_id: str) -> float:
        if model_id not in self.configs:
            raise UnknownModelError(f"Unknown model id: {model_id}")
        loaded = self.models.get(model_id)
        if loaded is None:
            expected_path = self.checkpoint_paths[model_id]
            raise ModelUnavailableError(
                f"{self.configs[model_id]['name']} checkpoint is missing: {expected_path}"
            )
        return loaded.decision_threshold

    def _gradcam_target_layer(self, loaded: LoadedModel) -> nn.Module:
        target = self.configs[loaded.model_id]["gradcam_target_layer"]
        if target == "features[-1]":
            return loaded.model.features[-1]
        raise ValueError(f"Unsupported Grad-CAM target layer: {target}")
