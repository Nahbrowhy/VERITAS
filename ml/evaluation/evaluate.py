from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from ml.evaluation.metrics import calculate_metrics, positive_class_probabilities
from ml.training.data import CLASS_TO_INDEX, DeepfakeImageDataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the best checkpoint on the held-out test split.")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--checkpoint", type=Path, default=project_root / "checkpoints" / "best_model.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.exit(1, f"Checkpoint not found: {args.checkpoint}. Train the model first.\n")
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "efficientnet_b0":
            raise ValueError("Checkpoint architecture is not EfficientNet-B0.")
        if checkpoint.get("class_to_idx") != CLASS_TO_INDEX:
            raise ValueError("Checkpoint class mapping does not match REAL=0, FAKE=1.")
        image_size = int(checkpoint["input_size"][0])
        normalization = checkpoint["normalization"]
        dataset_dir = project_root / "data" / "raw" / "deepguard-full"
        manifest_path = project_root / checkpoint["config"]["split_manifest"]
        test_dataset = DeepfakeImageDataset(
            manifest_path,
            dataset_dir,
            "test",
            image_size,
            tuple(normalization["mean"]),
            tuple(normalization["std"]),
        )
        loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.workers > 0,
        )
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_INDEX))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        targets: list[int] = []
        probabilities: list[float] = []
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(device, non_blocking=device.type == "cuda")
                logits = model(images)
                targets.extend(labels.tolist())
                probabilities.extend(positive_class_probabilities(logits).tolist())
        metrics = calculate_metrics(targets, probabilities)
        split_summary_path = project_root / "data" / "splits" / "deepguard_split_summary.json"
        split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
        metrics["evaluation"] = {
            "split": "test",
            "sample_count": len(test_dataset),
            "checkpoint": str(args.checkpoint),
            "best_epoch": checkpoint["best_epoch"],
            "dataset_revision": split_summary["revision"],
            "split_seed": split_summary["seed"],
            "protocol": "grouped in-dataset holdout; not cross-dataset evaluation",
        }
        output_path = project_root / "results" / "test_metrics.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
