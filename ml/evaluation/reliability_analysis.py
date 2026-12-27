from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.app.core.settings import (
    MODEL_CHECKPOINT_OVERRIDES,
    PROJECT_ROOT,
)
from backend.app.services.model_service import CLASS_TO_IDX, ModelService
from ml.constants import DEFAULT_FAKE_THRESHOLD
from ml.explainability.gradcam import generate_gradcam, save_explanation_panel
from ml.training.data import build_preprocessing


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
REPORT_FIELDS = [
    "Filename",
    "Actual label",
    "Predicted label",
    "Real probability",
    "Fake probability",
    "Correct/incorrect status",
    "Confidence",
    "Manipulation category",
]


class ReliabilityAnalysisError(ValueError):
    pass


def read_labels(metadata_path: Path) -> dict[str, dict[str, str]]:
    with metadata_path.open(encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required = {"filename", "actual_label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ReliabilityAnalysisError(
                "Metadata CSV must contain filename and actual_label columns; "
                "manipulation_category is optional."
            )
        labels: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("filename") or "").strip()
            label = (row.get("actual_label") or "").strip().upper()
            category = (row.get("manipulation_category") or "").strip()
            if not filename:
                raise ReliabilityAnalysisError(
                    f"Metadata row {line_number} has no filename."
                )
            if label not in CLASS_TO_IDX:
                raise ReliabilityAnalysisError(
                    f"Metadata row {line_number} has invalid actual_label {label!r}; "
                    "use REAL or FAKE."
                )
            if filename in labels:
                raise ReliabilityAnalysisError(
                    f"Duplicate filename in metadata: {filename}"
                )
            labels[filename] = {"actual_label": label, "category": category}
    if not labels:
        raise ReliabilityAnalysisError(f"No labeled images found in {metadata_path}.")
    return labels


def resolve_manual_images(
    images_dir: Path, labels: dict[str, dict[str, str]]
) -> list[tuple[str, Path, dict[str, str]]]:
    root = images_dir.resolve()
    if not root.is_dir():
        raise ReliabilityAnalysisError(f"Image directory does not exist: {root}")
    found = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    missing = sorted(set(labels) - found)
    unlabelled = sorted(found - set(labels))
    if missing or unlabelled:
        details = []
        if missing:
            details.append(f"metadata images not found: {missing[:5]}")
        if unlabelled:
            details.append(f"images missing metadata rows: {unlabelled[:5]}")
        raise ReliabilityAnalysisError("; ".join(details))

    entries = []
    for filename, row in sorted(labels.items()):
        relative = PurePosixPath(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ReliabilityAnalysisError(f"Unsafe image path in metadata: {filename}")
        image_path = (root / Path(*relative.parts)).resolve()
        if root not in image_path.parents or not image_path.is_file():
            raise ReliabilityAnalysisError(f"Image path escapes image directory: {filename}")
        entries.append((filename, image_path, row))
    return entries


def calculate_binary_metrics(
    actual_labels: list[str],
    fake_probabilities: list[float],
    threshold: float = DEFAULT_FAKE_THRESHOLD,
) -> dict[str, Any]:
    if not actual_labels or len(actual_labels) != len(fake_probabilities):
        raise ReliabilityAnalysisError("Labels and probabilities must be non-empty and aligned.")
    if not 0 <= threshold <= 1:
        raise ReliabilityAnalysisError("Threshold must be between 0 and 1.")
    actual = [CLASS_TO_IDX[label] for label in actual_labels]
    predicted = [int(probability >= threshold) for probability in fake_probabilities]
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": threshold,
        "sample_count": len(actual),
        "confusion_matrix": matrix.tolist(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "precision_fake": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
        "recall_fake": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "f1_fake": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(actual, fake_probabilities))
            if len(set(actual)) == 2
            else None
        ),
        "classification_report": classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            output_dict=True,
            zero_division=0,
        ),
    }


def threshold_sweep(
    actual_labels: list[str], fake_probabilities: list[float]
) -> list[dict[str, Any]]:
    rows = []
    for step in range(1, 10):
        threshold = step / 10
        metrics = calculate_binary_metrics(actual_labels, fake_probabilities, threshold)
        rows.append(
            {
                "threshold": threshold,
                "precision_fake": metrics["precision_fake"],
                "recall_fake": metrics["recall_fake"],
                "f1_fake": metrics["f1_fake"],
                "false_negative_rate": metrics["false_negative_rate"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negatives": metrics["false_negative"],
                "false_positives": metrics["false_positive"],
            }
        )
    return rows


def read_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as source:
            if source.width > 8192 or source.height > 8192:
                raise ReliabilityAnalysisError(
                    f"Image dimensions exceed the 8192-pixel limit: {path}"
                )
            source.verify()
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except ReliabilityAnalysisError:
        raise
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ReliabilityAnalysisError(f"Cannot decode image {path}: {exc}") from exc


def image_profile(image: Image.Image) -> dict[str, float]:
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    means = pixels.mean(axis=(0, 1))
    stds = pixels.std(axis=(0, 1))
    width, height = image.size
    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": width / height,
        "rgb_mean_r": float(means[0]),
        "rgb_mean_g": float(means[1]),
        "rgb_mean_b": float(means[2]),
        "rgb_std_r": float(stds[0]),
        "rgb_std_g": float(stds[1]),
        "rgb_std_b": float(stds[2]),
    }


def collect_benchmark_profiles(
    manifest_path: Path, dataset_dir: Path
) -> dict[str, list[dict[str, float]]]:
    by_label: dict[str, list[dict[str, float]]] = defaultdict(list)
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        for row in csv.DictReader(manifest_file):
            if row.get("split") != "test":
                continue
            label = row.get("label", "")
            if label not in CLASS_TO_IDX:
                raise ReliabilityAnalysisError(
                    f"Invalid label in benchmark manifest: {row.get('label')!r}"
                )
            relative = PurePosixPath(row["file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ReliabilityAnalysisError(
                    f"Unsafe path in benchmark manifest: {row['file']}"
                )
            image = read_rgb(dataset_dir / Path(*relative.parts))
            by_label[label].append(image_profile(image))
    return by_label


def profile_summary(profiles: list[dict[str, float]]) -> dict[str, Any]:
    if not profiles:
        return {"count": 0, "features": {}}
    features = profiles[0]
    return {
        "count": len(profiles),
        "features": {
            key: {
                "mean": float(np.mean([profile[key] for profile in profiles])),
                "std": float(np.std([profile[key] for profile in profiles])),
            }
            for key in features
        },
    }


def write_artifact_audit(
    manual_profiles: dict[str, list[dict[str, float]]],
    benchmark_profiles: dict[str, list[dict[str, float]]],
    output_path: Path,
) -> None:
    comparisons: dict[str, Any] = {}
    for label in ("REAL", "FAKE"):
        manual = profile_summary(manual_profiles.get(label, []))
        benchmark = profile_summary(benchmark_profiles.get(label, []))
        differences = {}
        if manual["count"] and benchmark["count"]:
            for feature, manual_stats in manual["features"].items():
                benchmark_stats = benchmark["features"][feature]
                pooled_std = math.sqrt(
                    (manual_stats["std"] ** 2 + benchmark_stats["std"] ** 2) / 2
                )
                difference = (
                    (manual_stats["mean"] - benchmark_stats["mean"]) / pooled_std
                    if pooled_std > 0
                    else (0.0 if manual_stats["mean"] == benchmark_stats["mean"] else None)
                )
                differences[feature] = {
                    "standardized_mean_difference": difference,
                    "large_shift_proxy": (
                        abs(difference) >= 1
                        if difference is not None
                        else manual_stats["mean"] != benchmark_stats["mean"]
                    ),
                }
        comparisons[label] = {
            "manual": manual,
            "deepguard_test": benchmark,
            "feature_comparison": differences,
        }
    output_path.write_text(
        json.dumps(
            {
                "purpose": "Exploratory image-domain shift checks, not causal proof of model reliance.",
                "features": [
                    "width",
                    "height",
                    "aspect_ratio",
                    "per-channel RGB mean and standard deviation",
                ],
                "interpretation": (
                    "Large standardized shifts flag measurable differences that may confound "
                    "manual evaluation. Pixel statistics cannot determine whether the classifier "
                    "uses those cues; Grad-CAM is also descriptive, not causal."
                ),
                "classes": comparisons,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def save_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    values = np.asarray(matrix, dtype=int)
    figure, axis = plt.subplots(figsize=(5, 4), constrained_layout=True)
    image = axis.imshow(values, cmap="Blues")
    axis.set(
        xticks=(0, 1),
        yticks=(0, 1),
        xticklabels=("REAL", "FAKE"),
        yticklabels=("REAL", "FAKE"),
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Manual reliability set",
    )
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(values[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, shrink=0.8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_threshold_plot(rows: list[dict[str, Any]], path: Path) -> None:
    thresholds = [row["threshold"] for row in rows]
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label in (
        ("precision_fake", "Precision (FAKE)"),
        ("recall_fake", "Recall (FAKE)"),
        ("f1_fake", "F1 (FAKE)"),
    ):
        axis.plot(thresholds, [row[key] for row in rows], marker="o", label=label)
    axis.set(
        xlabel="FAKE probability threshold",
        ylabel="Score",
        title="Manual-set threshold analysis",
        xlim=(0.1, 0.9),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_analysis(
    entries: list[tuple[str, Path, dict[str, str]]],
    service: ModelService,
    output_dir: Path,
    benchmark_manifest: Path | None = None,
    benchmark_dir: Path | None = None,
) -> dict[str, Any]:
    if service.loaded is None:
        raise ReliabilityAnalysisError("Model checkpoint is unavailable.")
    output_dir.mkdir(parents=True, exist_ok=True)
    explanation_dir = output_dir / "incorrect_gradcam"
    explanation_dir.mkdir(parents=True, exist_ok=True)
    loaded = service.loaded
    preprocessing = build_preprocessing(
        loaded.input_size, loaded.mean, loaded.std
    )
    rows: list[dict[str, Any]] = []
    actual_labels: list[str] = []
    fake_probabilities: list[float] = []
    manual_profiles: dict[str, list[dict[str, float]]] = defaultdict(list)

    for filename, image_path, metadata in entries:
        image = read_rgb(image_path)
        manual_profiles[metadata["actual_label"]].append(image_profile(image))
        input_tensor = preprocessing(image).unsqueeze(0).to(service.device)
        with torch.inference_mode():
            logits = loaded.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
        if len(probabilities) != 2:
            raise ReliabilityAnalysisError(
                f"Expected two model outputs for {filename}, got {len(probabilities)}."
            )
        fake_probability = float(probabilities[CLASS_TO_IDX["FAKE"]])
        predicted_label = (
            "FAKE" if fake_probability >= DEFAULT_FAKE_THRESHOLD else "REAL"
        )
        actual_label = metadata["actual_label"]
        row = {
            "Filename": filename,
            "Actual label": actual_label,
            "Predicted label": predicted_label,
            "Real probability": f"{probabilities[CLASS_TO_IDX['REAL']]:.8f}",
            "Fake probability": f"{fake_probability:.8f}",
            "Correct/incorrect status": (
                "correct" if predicted_label == actual_label else "incorrect"
            ),
            "Confidence": f"{max(probabilities):.8f}",
            "Manipulation category": metadata["category"],
        }
        rows.append(row)
        actual_labels.append(actual_label)
        fake_probabilities.append(fake_probability)
        if predicted_label != actual_label:
            identity = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
            output_path = explanation_dir / f"{identity}_{Path(filename).name}_gradcam.jpg"
            result = generate_gradcam(
                loaded.model,
                input_tensor,
                loaded.model.features[-1],
                class_index=CLASS_TO_IDX[predicted_label],
            )
            save_explanation_panel(image, result.heatmap, output_path)

    with (output_dir / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as report_file:
        writer = csv.DictWriter(report_file, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    metrics = calculate_binary_metrics(actual_labels, fake_probabilities)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "classification_report.txt").write_text(
        classification_report(
            [CLASS_TO_IDX[label] for label in actual_labels],
            [
                int(probability >= DEFAULT_FAKE_THRESHOLD)
                for probability in fake_probabilities
            ],
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            zero_division=0,
        ),
        encoding="utf-8",
    )
    with (output_dir / "confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as matrix_file:
        writer = csv.writer(matrix_file)
        writer.writerow(["Actual / Predicted", "REAL", "FAKE"])
        writer.writerow(["REAL", *metrics["confusion_matrix"][0]])
        writer.writerow(["FAKE", *metrics["confusion_matrix"][1]])
    save_confusion_matrix(
        metrics["confusion_matrix"], output_dir / "confusion_matrix.png"
    )

    threshold_rows = threshold_sweep(actual_labels, fake_probabilities)
    with (output_dir / "threshold_analysis.csv").open(
        "w", encoding="utf-8", newline=""
    ) as threshold_file:
        writer = csv.DictWriter(threshold_file, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)
    save_threshold_plot(threshold_rows, output_dir / "threshold_analysis.png")
    baseline = next(row for row in threshold_rows if row["threshold"] == 0.5)
    fn_reduction_candidates = [
        {
            **row,
            "false_negative_reduction": baseline["false_negatives"]
            - row["false_negatives"],
            "false_positive_increase": row["false_positives"]
            - baseline["false_positives"],
        }
        for row in threshold_rows
        if row["false_negatives"] < baseline["false_negatives"]
    ]
    (output_dir / "threshold_recommendations.json").write_text(
        json.dumps(
            {
                "baseline_threshold": DEFAULT_FAKE_THRESHOLD,
                "baseline_false_negatives": baseline["false_negatives"],
                "baseline_false_positives": baseline["false_positives"],
                "thresholds_reducing_false_negatives": fn_reduction_candidates,
                "warning": (
                    "Thresholds are diagnostic only. Choose a deployment threshold using "
                    "representative validation data and an explicit false-positive cost; "
                    "this manual set must not be used to tune and claim unbiased performance."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    category_groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        category_groups[row["Manipulation category"] or "unspecified"].append(index)
    category_report = []
    for category, indices in sorted(category_groups.items()):
        category_metrics = calculate_binary_metrics(
            [actual_labels[index] for index in indices],
            [fake_probabilities[index] for index in indices],
        )
        category_report.append(
            {
                "manipulation_category": category,
                "sample_count": len(indices),
                "false_negatives": category_metrics["false_negative"],
                "false_positives": category_metrics["false_positive"],
                "false_negative_rate": category_metrics["false_negative_rate"],
                "false_positive_rate": category_metrics["false_positive_rate"],
                "precision_fake": category_metrics["precision_fake"],
                "recall_fake": category_metrics["recall_fake"],
                "f1_fake": category_metrics["f1_fake"],
                "roc_auc": category_metrics["roc_auc"],
            }
        )
    with (output_dir / "category_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as category_file:
        writer = csv.DictWriter(category_file, fieldnames=list(category_report[0]))
        writer.writeheader()
        writer.writerows(category_report)

    if benchmark_manifest is not None and benchmark_dir is not None:
        benchmark_profiles = collect_benchmark_profiles(
            benchmark_manifest, benchmark_dir
        )
        write_artifact_audit(
            manual_profiles,
            benchmark_profiles,
            output_dir / "dataset_artifact_audit.json",
        )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze false negatives and reliability on a separately labeled image set."
    )
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=project_root / "data" / "manual_reliability" / "images",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=project_root / "data" / "manual_reliability" / "labels.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "results" / "manual_reliability",
    )
    default_checkpoint = (
        MODEL_CHECKPOINT_OVERRIDES["model_a"]
        or PROJECT_ROOT / "checkpoints" / "best_model.pt"
    )
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=project_root / "data" / "splits" / "deepguard_split_manifest.csv",
    )
    parser.add_argument(
        "--benchmark-images-dir",
        type=Path,
        default=project_root / "data" / "raw" / "deepguard-full",
    )
    args = parser.parse_args()
    try:
        labels = read_labels(args.metadata)
        entries = resolve_manual_images(args.images_dir, labels)
        service = ModelService(checkpoint_paths={"model_a": args.checkpoint})
        if not service.model_loaded:
            raise ReliabilityAnalysisError(
                f"Trained model checkpoint not found: {args.checkpoint}"
            )
        if not args.benchmark_manifest.is_file():
            raise ReliabilityAnalysisError(
                f"Benchmark split manifest not found: {args.benchmark_manifest}"
            )
        if not args.benchmark_images_dir.is_dir():
            raise ReliabilityAnalysisError(
                f"Benchmark images directory not found: {args.benchmark_images_dir}"
            )
        metrics = run_analysis(
            entries,
            service,
            args.output_dir,
            args.benchmark_manifest,
            args.benchmark_images_dir,
        )
        print(
            json.dumps(
                {
                    "sample_count": metrics["sample_count"],
                    "false_negatives": metrics["false_negative"],
                    "false_positives": metrics["false_positive"],
                    "false_negative_rate": metrics["false_negative_rate"],
                    "false_positive_rate": metrics["false_positive_rate"],
                    "roc_auc": metrics["roc_auc"],
                    "output_dir": str(args.output_dir.resolve()),
                },
                indent=2,
            )
        )
    except (OSError, KeyError, TypeError, RuntimeError, ReliabilityAnalysisError) as exc:
        print(f"Reliability analysis failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
