"""Classification metrics and validation helpers for ECG beat models.

The downstream classifier used by the TSTR/TRTS metrics and by the beat
classifier needs a consistent validation routine.  This module provides a
single :func:`evaluate` function that returns loss, confusion-matrix counts,
sensitivity, precision, specificity, F1, accuracy, ROC-AUC and PR-AUC.

References
----------
Mousavi, S., Afghah, F., & Acharya, U. R. (2019). SleepEEGNet: Automated
    sleep stage classification using deep convolutional neural networks.
    *Computers in Biology and Medicine*, 111, 103349. (AAMI beat grouping;
    see also the AAMI EC57 standard).
Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance
    measures for classification tasks. *Information Processing &
    Management*, 45(4), 427-437. https://doi.org/10.1016/j.ipm.2009.03.002
Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition
    Letters*, 27(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch


def _extract_xy(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract features and labels from a loader batch.

    Args:
        batch: A tuple/list ``(x, y)``, a mapping containing ``x``/``y`` or
            ``signal``/``label``, or a two-item structure.

    Returns:
        Tuple of feature and label tensors.

    Raises:
        ValueError: If the batch does not contain both features and labels.
    """
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return torch.as_tensor(batch[0]), torch.as_tensor(batch[1])
    if isinstance(batch, dict):
        x = batch.get("x", batch.get("signal", batch.get("data")))
        y = batch.get("y", batch.get("label", batch.get("labels")))
        if x is not None and y is not None:
            return torch.as_tensor(x), torch.as_tensor(y)
    raise ValueError("Batch must contain features and labels")


def _binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary clinical classification metrics.

    Args:
        y_true: Binary ground-truth labels.
        y_pred: Binary predicted labels.
        y_score: Positive-class probability or score.
        threshold: Decision threshold used when ``y_pred`` is not supplied as
            hard labels.  Kept for API completeness.

    Returns:
        Dictionary with ``tp``, ``tn``, ``fp``, ``fn``, ``Se``, ``Pplus``,
        ``Sp``, ``F1``, ``Acc``, ``roc_auc`` and ``pr_auc``.  AUC values are
        ``nan`` when only one class is present.

    References:
        Sokolova, M., & Lapalme, G. (2009). A systematic analysis of
            performance measures for classification tasks.
            https://doi.org/10.1016/j.ipm.2009.03.002
        Fawcett, T. (2006). An introduction to ROC analysis.
            https://doi.org/10.1016/j.patrec.2005.10.010
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    sensitivity = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2.0 * precision * sensitivity / max(precision + sensitivity, 1e-12)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    auc = float("nan")
    average_precision = float("nan")
    if len(np.unique(y_true)) >= 2:
        try:
            auc = float(roc_auc_score(y_true, y_score))
            average_precision = float(average_precision_score(y_true, y_score))
        except ValueError:
            pass

    return {
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "Se": float(sensitivity),
        "Pplus": float(precision),
        "Sp": float(specificity),
        "F1": float(f1),
        "Acc": float(accuracy),
        "roc_auc": auc,
        "pr_auc": average_precision,
    }


def _multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Compute macro-averaged multiclass metrics.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        y_score: Class probability matrix with shape ``(N, K)``.

    Returns:
        Dictionary with ``Acc``, ``F1``, ``Se``, ``Pplus``, ``Sp`` and
        ``roc_auc``.  All values are macro-averaged over the observed
        classes except accuracy.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)
    scores = np.asarray(y_score)
    auc = float("nan")
    if len(np.unique(y_true)) >= 2 and scores.ndim == 2 and scores.shape[1] > 1:
        try:
            auc = float(
                roc_auc_score(
                    y_true,
                    scores,
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError:
            pass
    return {
        "Acc": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Se": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "Pplus": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "Sp": float("nan"),
        "roc_auc": auc,
        "pr_auc": float("nan"),
    }


@torch.no_grad()
def collect_predictions(
    model: Any,
    loader: Iterable[Any],
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run a model over a loader and collect labels, predictions and scores.

    Args:
        model: Callable model mapping inputs to logits.
        loader: Iterable yielding ``(x, y)`` batches.
        device: Torch device used for inference.

    Returns:
        Tuple ``(y_true, y_pred, y_score, loss)``.  ``y_score`` is the
        positive-class probability for binary models and the full softmax
        matrix for multiclass models.  ``loss`` is the sample-weighted mean
        cross-entropy.

    Raises:
        ValueError: If the loader yields no batches.
    """
    model.eval()
    true_batches: list[np.ndarray] = []
    pred_batches: list[np.ndarray] = []
    score_batches: list[np.ndarray] = []
    loss_sum = 0.0
    count = 0

    for batch in loader:
        x, y = _extract_xy(batch)
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if logits.ndim == 1:
            logits = logits[:, None]
        loss = torch.nn.functional.cross_entropy(logits, y.long(), reduction="sum")
        loss_sum += float(loss.detach().cpu().item())
        count += len(y)

        if logits.shape[1] == 1:
            probabilities = torch.sigmoid(logits[:, 0])
            prediction = (probabilities >= 0.5).long()
            scores = probabilities
        else:
            probabilities = torch.softmax(logits, dim=1)
            prediction = probabilities.argmax(dim=1)
            scores = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities
        true_batches.append(y.detach().cpu().numpy().reshape(-1))
        pred_batches.append(prediction.detach().cpu().numpy().reshape(-1))
        score_batches.append(scores.detach().cpu().numpy())

    if not true_batches:
        raise ValueError("The loader yielded no batches")
    return (
        np.concatenate(true_batches),
        np.concatenate(pred_batches),
        np.concatenate(score_batches),
        loss_sum / max(count, 1),
    )


def evaluate(
    model: Any,
    loader: Iterable[Any],
    device: str | torch.device = "cpu",
    *,
    return_curves: bool = False,
) -> dict[str, Any]:
    """Evaluate a classifier and return loss plus clinical metrics.

    Args:
        model: Callable model mapping inputs to logits.
        loader: Iterable yielding ``(x, y)`` batches.
        device: Torch device used for inference.
        return_curves: Whether to include ROC curve arrays under the
            ``"curves"`` key.

    Returns:
        Dictionary containing ``loss``, confusion-matrix counts, ``Se``,
        ``Pplus``, ``Sp``, ``F1``, ``Acc``, ``roc_auc`` and ``pr_auc``.
        When ``return_curves`` is true, ``curves`` contains ``fpr``, ``tpr``
        and ``thresholds`` for binary models.

    Raises:
        ValueError: If the loader yields no batches.
    """
    y_true, y_pred, y_score, loss = collect_predictions(model, loader, device)
    classes = np.unique(y_true)
    if len(classes) <= 2 and (y_score.ndim == 1):
        metrics: dict[str, Any] = _binary_metrics(
            (y_true > 0).astype(np.int64),
            (y_pred > 0).astype(np.int64),
            np.asarray(y_score).reshape(-1),
        )
    elif y_score.ndim == 2 and y_score.shape[1] > 1:
        metrics = _multiclass_metrics(y_true, y_pred, y_score)
    else:
        metrics = _binary_metrics(y_true, y_pred, np.asarray(y_score))

    metrics["loss"] = float(loss)
    metrics["n_samples"] = float(len(y_true))
    metrics["confusion_matrix"] = _confusion_matrix(y_true, y_pred)
    if return_curves and y_score.ndim == 1:
        from sklearn.metrics import roc_curve

        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        metrics["curves"] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
        }
    return metrics


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    """Return a JSON-serializable confusion matrix.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        Nested list of integer counts ordered by sorted class index.
    """
    from sklearn.metrics import confusion_matrix

    classes = np.unique(np.concatenate([y_true, y_pred]))
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    return matrix.astype(int).tolist()


def evaluate_in_training(
    model: Any,
    loader: Iterable[Any],
    device: str | torch.device = "cpu",
    *,
    writer: Any = None,
    step: Optional[int] = None,
    prefix: str = "val",
    save_dir: Optional[str | Path] = None,
    class_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Evaluate a classifier during training and optionally log/plot it.

    Args:
        model: Callable model mapping inputs to logits.
        loader: Iterable yielding ``(x, y)`` batches.
        device: Torch device used for inference.
        writer: Optional TensorBoard ``SummaryWriter``.
        step: Global training step used for logging.
        prefix: Scalar prefix, typically ``"val"`` or ``"test"``.
        save_dir: Optional directory for confusion-matrix and ROC figures.
        class_names: Optional class display names for the confusion matrix.

    Returns:
        The dictionary returned by :func:`evaluate`.

    Raises:
        ValueError: If the loader yields no batches.
    """
    metrics = evaluate(model, loader, device, return_curves=True)

    if writer is not None:
        for key, value in metrics.items():
            if key in {"curves", "confusion_matrix"}:
                continue
            if isinstance(value, (int, float)) and np.isfinite(value):
                writer.add_scalar(f"{prefix}/{key}", float(value), step)

    if save_dir is not None:
        try:
            from .visualization.visualization import (
                plot_confusion_matrix,
                plot_roc_curve,
            )

            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            _, y_pred, y_score, _ = collect_predictions(model, loader, device)
            y_true, _, _, _ = collect_predictions(model, loader, device)
            plot_confusion_matrix(
                y_true,
                y_pred,
                out / f"{prefix}_confusion_matrix.png",
                labels=class_names,
            )
            if y_score.ndim == 1:
                plot_roc_curve(
                    y_true,
                    y_score,
                    out / f"{prefix}_roc_curve.png",
                )
        except Exception:
            # Visualization must never break a training run.
            pass

    return metrics
