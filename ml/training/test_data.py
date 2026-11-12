import csv
import unittest
from pathlib import Path

from ml.training.data import CLASS_TO_INDEX, DeepfakeImageDataset


class DeepfakeImageDatasetTests(unittest.TestCase):
    def test_dataset_uses_manifest_label_and_224_rgb_tensor(self) -> None:
        root = Path(__file__).resolve().parents[2]
        dataset_dir = root / "data" / "raw" / "deepguard-full"
        manifest_path = root / "data" / "splits" / "deepguard_split_manifest.csv"
        with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
            row = next(
                item for item in csv.DictReader(manifest_file)
                if item["split"] == "train" and item["label"] == "REAL"
            )
        dataset = DeepfakeImageDataset(
            manifest_path,
            dataset_dir,
            "train",
            224,
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        )

        tensor, label = dataset[dataset.rows.index(row)]
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(label, CLASS_TO_INDEX["REAL"])

    def test_empty_split_is_reported(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with self.assertRaisesRegex(ValueError, "No images found"):
            DeepfakeImageDataset(
                root / "data" / "splits" / "deepguard_split_manifest.csv",
                root / "data" / "raw" / "deepguard-full",
                "unknown",
                224,
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
            )


if __name__ == "__main__":
    unittest.main()
