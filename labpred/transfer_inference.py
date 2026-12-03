"""Prediction and metrics for a trained transfer model."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .transfer_model import TransferRNN


def predict(
    model: TransferRNN,
    loader: Iterable,
    *,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device=device)
    model.eval()
    targets: list[float] = []
    predictions: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch_targets = batch[-1].to(device=device)
            inputs = [item.to(device=device) for item in batch[:-1]]
            batch_predictions = model(*inputs)
            targets.extend(batch_targets.cpu().tolist())
            predictions.extend(batch_predictions.cpu().tolist())
    if not targets:
        raise RuntimeError("Inference loader is empty.")
    return np.asarray(targets), np.asarray(predictions)


def evaluate(
    model: TransferRNN,
    loader: Iterable,
    *,
    task_category: str,
    device: str | torch.device,
) -> dict[str, float]:
    targets, predictions = predict(model, loader, device=device)
    if "classification" in task_category:
        predicted_class = predictions > 0.5
        return {
            "test_acc": float(accuracy_score(targets, predicted_class)),
            "test_precision": float(
                precision_score(targets, predicted_class, zero_division=0)
            ),
            "test_recall": float(
                recall_score(targets, predicted_class, zero_division=0)
            ),
            # AUC must use continuous probabilities, not thresholded labels.
            "test_auc": float(roc_auc_score(targets, predictions)),
        }
    return {"test_mse": float(mean_squared_error(targets, predictions))}

