from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.constants import DEFAULT_FAKE_THRESHOLD


def calculate_metrics(
    targets: list[int],
    probabilities: list[float],
    threshold: float = DEFAULT_FAKE_THRESHOLD,
) -> dict[str, Any]:
    if not targets or len(targets) != len(probabilities):
        raise ValueError("Targets and probabilities must be non-empty and aligned.")
    if set(targets) != {0, 1}:
        raise ValueError("Both REAL (0) and FAKE (1) examples are required.")
    predictions = [int(value >= threshold) for value in probabilities]
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_fake": float(
            precision_score(targets, predictions, pos_label=1, zero_division=0)
        ),
        "recall_fake": float(
            recall_score(targets, predictions, pos_label=1, zero_division=0)
        ),
        "f1_fake": float(f1_score(targets, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            targets,
            predictions,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            output_dict=True,
            zero_division=0,
        ),
    }


def positive_class_probabilities(logits: Any) -> np.ndarray:
    import torch

    return torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
