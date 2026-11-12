from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GradCAMResult:
    heatmap: np.ndarray
    class_index: int
    confidence: float
    probabilities: tuple[float, ...]


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    class_index: int | None = None,
    decision_threshold: float | None = None,
) -> GradCAMResult:
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects exactly one BCHW image tensor.")

    captured: dict[str, torch.Tensor] = {}

    def capture_activation(
        _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        captured["activation"] = output

    handle = target_layer.register_forward_hook(capture_activation)
    try:
        model.eval()
        with torch.inference_mode(False), torch.enable_grad():
            images = input_tensor.detach().clone()
            logits = model(images)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError("Model must return one row of class logits.")
            if "activation" not in captured:
                raise RuntimeError("The selected Grad-CAM layer was not executed.")
            activation = captured["activation"]
            if activation.ndim != 4:
                raise ValueError("Grad-CAM target layer must return a BCHW feature map.")
            probabilities = torch.softmax(logits, dim=1)
            if class_index is not None and decision_threshold is not None:
                raise ValueError("Specify either class_index or decision_threshold, not both.")
            if decision_threshold is not None:
                if logits.shape[1] != 2 or not 0 <= decision_threshold <= 1:
                    raise ValueError(
                        "A decision threshold requires a binary model and a value from 0 to 1."
                    )
                selected_class = int(
                    probabilities[0, 1].item() >= decision_threshold
                )
            else:
                selected_class = (
                    int(probabilities.argmax(dim=1).item())
                    if class_index is None
                    else class_index
                )
            if not 0 <= selected_class < logits.shape[1]:
                raise ValueError(f"Class index out of range: {selected_class}")
            gradients = torch.autograd.grad(
                logits[0, selected_class],
                activation,
                retain_graph=False,
                create_graph=False,
            )[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            maximum = cam.max()
            if maximum > 0:
                cam = cam / maximum
            heatmap = cam.detach().cpu().numpy().astype(np.float32, copy=False)
            confidence = float(probabilities[0, selected_class].detach().cpu().item())
            probability_values = tuple(
                float(value) for value in probabilities[0].detach().cpu().tolist()
            )
    finally:
        handle.remove()
    return GradCAMResult(heatmap, selected_class, confidence, probability_values)


def create_explanation_panel(
    original_image: Image.Image, heatmap: np.ndarray
) -> Image.Image:
    original = ImageOps.exif_transpose(original_image).convert("RGB")
    width, height = original.size
    if width < 1 or height < 1 or not np.isfinite(heatmap).all():
        raise ValueError("Original image dimensions and heatmap values must be valid.")
    normalized = np.clip(heatmap, 0.0, 1.0)
    resized = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_CUBIC)
    color_map = cv2.applyColorMap(
        np.uint8(np.clip(resized, 0.0, 1.0) * 255), cv2.COLORMAP_JET
    )
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    original_array = np.asarray(original)
    overlay = cv2.addWeighted(original_array, 0.55, color_map, 0.45, 0)
    panels = [
        original_array.copy(),
        color_map,
        overlay,
    ]
    labels = ("Original", "Grad-CAM", "Overlay")
    title_height = max(28, height // 16)
    labeled_panels: list[np.ndarray] = []
    for panel, label in zip(panels, labels):
        canvas = np.zeros((height + title_height, width, 3), dtype=np.uint8)
        canvas[title_height:] = panel
        cv2.putText(
            canvas,
            label,
            (8, title_height - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        labeled_panels.append(canvas)
    return Image.fromarray(np.concatenate(labeled_panels, axis=1))


def save_explanation_panel(
    original_image: Image.Image, heatmap: np.ndarray, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel = create_explanation_panel(original_image, heatmap)
    panel.save(output_path, format="JPEG", quality=92, optimize=True)
