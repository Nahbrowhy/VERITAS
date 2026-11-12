import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
from torch import nn

from backend.app.services.model_service import CLASS_TO_IDX
from ml.evaluation.reliability_analysis import (
    ReliabilityAnalysisError,
    calculate_binary_metrics,
    read_labels,
    resolve_manual_images,
    run_analysis,
    threshold_sweep,
    write_artifact_audit,
)
from ml.training.data import CLASS_TO_INDEX, DeepfakeImageDataset, build_preprocessing


class ReliabilityAnalysisTests(unittest.TestCase):
    def test_class_mapping_is_shared_with_inference(self) -> None:
        self.assertEqual(CLASS_TO_INDEX, {"REAL": 0, "FAKE": 1})
        self.assertEqual(CLASS_TO_IDX, CLASS_TO_INDEX)

    def test_manual_metadata_and_file_coverage_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (37, 23), (20, 100, 220)).save(images_dir / "sample.jpg")
            metadata = root / "labels.csv"
            metadata.write_text(
                "filename,actual_label,manipulation_category\n"
                "sample.jpg,FAKE,face_morph\n",
                encoding="utf-8",
            )

            labels = read_labels(metadata)
            entries = resolve_manual_images(images_dir, labels)

            self.assertEqual(entries[0][2], {
                "actual_label": "FAKE",
                "category": "face_morph",
            })
            metadata.write_text(
                "filename,actual_label,manipulation_category\n"
                "sample.jpg,FAKE,face_morph\n"
                "missing.jpg,REAL,\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ReliabilityAnalysisError, "not found"):
                resolve_manual_images(images_dir, read_labels(metadata))

    def test_threshold_sweep_reports_false_negative_tradeoffs(self) -> None:
        labels = ["FAKE", "FAKE", "REAL", "REAL"]
        probabilities = [0.4, 0.8, 0.2, 0.6]

        baseline = calculate_binary_metrics(labels, probabilities, threshold=0.5)
        lower = next(row for row in threshold_sweep(labels, probabilities)
                     if row["threshold"] == 0.4)

        self.assertEqual(baseline["false_negative"], 1)
        self.assertEqual(lower["false_negatives"], 0)
        self.assertEqual(lower["false_positives"], 1)
        self.assertAlmostEqual(lower["false_negative_rate"], 0.0)
        self.assertAlmostEqual(lower["false_positive_rate"], 0.5)

    def test_inference_preprocessing_matches_non_augmented_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_dir = root / "images"
            image_dir.mkdir()
            Image.new("RGB", (37, 23), (20, 100, 220)).save(image_dir / "sample.jpg")
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as manifest_file:
                writer = csv.DictWriter(manifest_file, fieldnames=["file", "label", "split"])
                writer.writeheader()
                writer.writerow({"file": "sample.jpg", "label": "REAL", "split": "test"})

            mean = (0.485, 0.456, 0.406)
            std = (0.229, 0.224, 0.225)
            dataset = DeepfakeImageDataset(
                manifest, image_dir, "test", 224, mean, std
            )
            dataset_tensor, label = dataset[0]
            inference_tensor = build_preprocessing(224, mean, std)(
                Image.open(image_dir / "sample.jpg").convert("RGB")
            )

            self.assertEqual(label, CLASS_TO_INDEX["REAL"])
            self.assertEqual(tuple(dataset_tensor.shape), (3, 224, 224))
            self.assertTrue((dataset_tensor == inference_tensor).all().item())

    def test_analysis_writes_reports_and_gradcam_only_for_mistakes(self) -> None:
        class ConstantRealModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1))

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                anchor = self.features(images).mean(dim=(1, 2, 3)) * 0
                return torch.stack((anchor + 1, anchor), dim=1)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            images_dir.mkdir()
            real_path = images_dir / "real.png"
            fake_path = images_dir / "fake.png"
            Image.new("RGB", (37, 23), (20, 100, 220)).save(real_path)
            Image.new("RGB", (37, 23), (220, 100, 20)).save(fake_path)
            entries = [
                ("real.png", real_path, {"actual_label": "REAL", "category": ""}),
                ("fake.png", fake_path, {"actual_label": "FAKE", "category": "face_morph"}),
            ]
            model = ConstantRealModel().eval()
            service = SimpleNamespace(
                loaded=SimpleNamespace(
                    model=model,
                    input_size=(32, 32),
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
                device=torch.device("cpu"),
            )
            output_dir = root / "reports"

            metrics = run_analysis(entries, service, output_dir)

            self.assertEqual(metrics["false_negative"], 1)
            self.assertEqual(metrics["false_positive"], 0)
            self.assertEqual(len(list((output_dir / "incorrect_gradcam").glob("*"))), 1)
            for name in (
                "predictions.csv",
                "metrics.json",
                "classification_report.txt",
                "confusion_matrix.csv",
                "confusion_matrix.png",
                "category_errors.csv",
                "threshold_analysis.csv",
                "threshold_analysis.png",
                "threshold_recommendations.json",
            ):
                self.assertTrue((output_dir / name).is_file(), name)
            with (output_dir / "category_errors.csv").open(
                encoding="utf-8", newline=""
            ) as category_file:
                category_rows = list(csv.DictReader(category_file))
            morph_row = next(
                row for row in category_rows
                if row["manipulation_category"] == "face_morph"
            )
            self.assertEqual(morph_row["false_negatives"], "1")

    def test_artifact_audit_reports_image_domain_shift_proxies(self) -> None:
        benchmark_profile = {
            "width": 256.0,
            "height": 256.0,
            "aspect_ratio": 1.0,
            "rgb_mean_r": 0.4,
            "rgb_mean_g": 0.4,
            "rgb_mean_b": 0.4,
            "rgb_std_r": 0.2,
            "rgb_std_g": 0.2,
            "rgb_std_b": 0.2,
        }
        manual_profile = {**benchmark_profile, "aspect_ratio": 1.5}

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "artifact_audit.json"
            write_artifact_audit(
                {"REAL": [manual_profile]},
                {"REAL": [benchmark_profile]},
                report_path,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertIn("not causal", report["purpose"])
        self.assertEqual(
            report["classes"]["REAL"]["manual"]["count"],
            1,
        )
        self.assertTrue(
            report["classes"]["REAL"]["feature_comparison"]["aspect_ratio"][
                "large_shift_proxy"
            ]
        )


if __name__ == "__main__":
    unittest.main()
