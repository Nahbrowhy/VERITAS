from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from ml.evaluation.metrics import calculate_metrics, positive_class_probabilities
from ml.training.data import CLASS_TO_INDEX, DeepfakeImageDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    loss_total = 0.0
    targets: list[int] = []
    probabilities: list[float] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            loss_total += loss.item() * labels.size(0)
            targets.extend(labels.cpu().tolist())
            probabilities.extend(positive_class_probabilities(logits).tolist())
    return loss_total / len(loader.dataset), calculate_metrics(targets, probabilities)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    mean: list[float],
    std: list[float],
    epoch: int,
    validation_metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "architecture": "efficientnet_b0",
            "state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_INDEX,
            "input_size": config["input_size"],
            "normalization": {"mean": mean, "std": std},
            "config": config,
            "best_epoch": epoch,
            "validation_metrics": validation_metrics,
            "pretrained_weights": config["pretrained_weights"],
        },
        temporary_path,
    )
    temporary_path.replace(path)


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the EfficientNet-B0 baseline.")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "ml" / "configs" / "baseline.json",
    )
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        seed = int(config["seed"])
        training_config = config["training"]
        image_size = int(config["input_size"][0])
        if config["input_size"] != [image_size, image_size]:
            raise ValueError("The configured input size must be square.")
        if int(training_config["batch_size"]) < 1:
            raise ValueError("Training batch size must be positive.")
        if not torch.cuda.is_available():
            print("CUDA unavailable; training will use CPU.", file=sys.stderr)
        seed_everything(seed)

        weights = EfficientNet_B0_Weights.DEFAULT
        weight_transform = weights.transforms()
        mean = list(weight_transform.mean)
        std = list(weight_transform.std)
        dataset_dir = project_root / "data" / "raw" / "deepguard-full"
        manifest_path = project_root / config["split_manifest"]
        train_dataset = DeepfakeImageDataset(
            manifest_path, dataset_dir, "train", image_size, tuple(mean), tuple(std), True
        )
        validation_dataset = DeepfakeImageDataset(
            manifest_path, dataset_dir, "validation", image_size, tuple(mean), tuple(std)
        )
        num_workers = int(training_config["num_workers"])
        loader_options = {
            "batch_size": int(training_config["batch_size"]),
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": num_workers > 0,
        }
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            generator=generator,
            **loader_options,
        )
        validation_loader = DataLoader(
            validation_dataset,
            shuffle=False,
            **loader_options,
        )

        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_TO_INDEX))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(training_config["learning_rate"]),
            weight_decay=float(training_config["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        use_amp = device.type == "cuda" and bool(training_config["mixed_precision"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        history: list[dict[str, Any]] = []
        best_validation_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        checkpoint_path = project_root / "checkpoints" / "best_model.pt"
        started = time.monotonic()

        for epoch in range(1, int(training_config["epochs"]) + 1):
            epoch_started = time.monotonic()
            model.train()
            loss_total = 0.0
            correct = 0
            sample_count = 0
            for images, labels in train_loader:
                images = images.to(device, non_blocking=device.type == "cuda")
                labels = labels.to(device, non_blocking=device.type == "cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_total += loss.item() * labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                sample_count += labels.size(0)

            validation_loss, validation_metrics = evaluate_epoch(
                model, validation_loader, criterion, device, use_amp
            )
            scheduler.step(validation_loss)
            record = {
                "epoch": epoch,
                "train_loss": loss_total / sample_count,
                "train_accuracy": correct / sample_count,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_precision_fake": validation_metrics["precision_fake"],
                "validation_recall_fake": validation_metrics["recall_fake"],
                "validation_f1_fake": validation_metrics["f1_fake"],
                "validation_roc_auc": validation_metrics["roc_auc"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": round(time.monotonic() - epoch_started, 2),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    checkpoint_path,
                    model,
                    config,
                    mean,
                    std,
                    epoch,
                    validation_metrics,
                )
                metrics_path = project_root / "results" / "best_validation_metrics.json"
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                metrics_path.write_text(
                    json.dumps(validation_metrics, indent=2) + "\n", encoding="utf-8"
                )
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= int(
                training_config["early_stopping_patience"]
            ):
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

        write_history(project_root / "results" / "training_history.csv", history)
        model_config = {
            "architecture": "EfficientNet-B0",
            "input_size": config["input_size"],
            "class_to_idx": CLASS_TO_INDEX,
            "normalization": {"mean": mean, "std": std},
            "dataset_revision": "d8b189507fc026b3e0c794a06c318cb13d0c8743",
            "split_seed": seed,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
        }
        model_config_path = project_root / "models" / "model_config.json"
        model_config_path.parent.mkdir(parents=True, exist_ok=True)
        model_config_path.write_text(
            json.dumps(model_config, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"Training complete in {time.monotonic() - started:.1f}s; "
            f"best epoch={best_epoch}; checkpoint={checkpoint_path}."
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
