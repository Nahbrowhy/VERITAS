from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot recorded training and test results.")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    args = parser.parse_args()
    history_path = args.results_dir / "training_history.csv"
    metrics_path = args.results_dir / "test_metrics.json"
    if not history_path.is_file():
        parser.error(f"Training history not found: {history_path}")
    if not metrics_path.is_file():
        parser.error(f"Test metrics not found: {metrics_path}")

    with history_path.open(encoding="utf-8", newline="") as history_file:
        history = list(csv.DictReader(history_file))
    if not history:
        parser.error(f"Training history is empty: {history_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    epochs = [int(row["epoch"]) for row in history]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(
        epochs,
        [float(row["train_loss"]) for row in history],
        marker="o",
        label="Train",
    )
    axes[0].plot(
        epochs,
        [float(row["validation_loss"]) for row in history],
        marker="o",
        label="Validation",
    )
    axes[0].set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)
    axes[1].plot(
        epochs,
        [float(row["train_accuracy"]) for row in history],
        marker="o",
        label="Train",
    )
    axes[1].plot(
        epochs,
        [float(row["validation_accuracy"]) for row in history],
        marker="o",
        label="Validation",
    )
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02))
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)
    figure.suptitle("EfficientNet-B0 training history")
    figure.savefig(args.results_dir / "training_curves.png", dpi=160)
    plt.close(figure)

    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    if matrix.shape != (2, 2):
        parser.error("Expected a 2x2 REAL/FAKE confusion matrix.")
    figure, axis = plt.subplots(figsize=(5, 4), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=(0, 1),
        yticks=(0, 1),
        xticklabels=("REAL", "FAKE"),
        yticklabels=("REAL", "FAKE"),
        xlabel="Predicted label",
        ylabel="True label",
        title="Held-out DeepGuard test split",
    )
    threshold = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "#152033",
                fontsize=12,
            )
    figure.colorbar(image, ax=axis, shrink=0.8)
    figure.savefig(args.results_dir / "test_confusion_matrix.png", dpi=160)
    plt.close(figure)
    print(
        f"Saved training_curves.png and test_confusion_matrix.png under "
        f"{args.results_dir.resolve()}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
