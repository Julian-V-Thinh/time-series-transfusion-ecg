"""Evaluation helpers for the BeatCNN VB/NVB classifier."""

from __future__ import annotations

from typing import Any, Dict

import torch

__all__ = ["evaluate"]


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: Any, device: Any = None) -> Dict[str, Any]:
    """Compute accuracy and positive-class metrics over a data loader.

    Args:
        model: BeatCNN producing two class logits.
        loader: Iterable of ``(signals, labels)`` batches.
        device: Optional device override for inputs.

    Returns:
        Dictionary with ``Acc``, ``Precision``, ``Recall``, ``F1`` and ``N``.
        Empty loaders return zero-valued metrics instead of dividing by zero.
    """
    was_training = model.training
    model.eval()
    tp = fp = tn = fn = 0
    for signals, labels in loader:
        if getattr(labels, "numel", lambda: 0)() == 0:
            continue
        if device is not None:
            signals = signals.to(device)
            labels = labels.to(device)
        predictions = model(signals).argmax(dim=1)
        for target, prediction in zip(labels.tolist(), predictions.tolist()):
            if target == 1 and prediction == 1:
                tp += 1
            elif target == 0 and prediction == 1:
                fp += 1
            elif target == 0 and prediction == 0:
                tn += 1
            else:
                fn += 1
    model.train(was_training)

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "Acc": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "N": int(total),
    }
