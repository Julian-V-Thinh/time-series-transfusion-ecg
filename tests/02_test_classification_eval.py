"""Tests for the downstream classifier evaluation helpers in ``evl_clf``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from src.evaluation.evl_clf import _binary_metrics, evaluate, evaluate_in_training


class _BinaryScoreModel(torch.nn.Module):
    """Return logits derived from a single feature so predictions are known."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = x[:, 0]
        return torch.stack([torch.zeros_like(score), score], dim=1)


class _MulticlassModel(torch.nn.Module):
    """Return peaked logits for a class index stored in the first feature."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(x.shape[0], self.n_classes)
        index = x[:, 0].long().clamp(0, self.n_classes - 1)
        rows = torch.arange(x.shape[0])
        logits[rows, index] = 10.0
        return logits


def _binary_loader(n_negative: int = 6, n_positive: int = 4) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build a loader where feature 0 separates the two classes."""
    y = torch.cat(
        [torch.zeros(n_negative, dtype=torch.long), torch.ones(n_positive, dtype=torch.long)]
    )
    x = torch.zeros(len(y), 4)
    x[:, 0] = y.float() * 4.0 - 2.0
    return [(x, y)]


def _multiclass_loader(n_classes: int = 3, per_class: int = 5) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build a loader with perfectly separated class indices."""
    y = torch.arange(n_classes).repeat_interleave(per_class)
    x = torch.zeros(len(y), 4)
    x[:, 0] = y.float()
    return [(x, y)]


def test_binary_metrics_known_counts() -> None:
    """Sensitivity, precision, specificity, F1 and accuracy match hand counts."""
    metrics = _binary_metrics(
        y_true=np.array([1, 1, 0, 0]),
        y_pred=np.array([1, 0, 0, 0]),
        y_score=np.array([0.9, 0.3, 0.4, 0.1]),
    )
    assert metrics["tp"] == 1.0
    assert metrics["fn"] == 1.0
    assert metrics["tn"] == 2.0
    assert metrics["fp"] == 0.0
    assert metrics["Se"] == pytest.approx(0.5)
    assert metrics["Pplus"] == pytest.approx(1.0)
    assert metrics["Sp"] == pytest.approx(1.0)
    assert metrics["F1"] == pytest.approx(2.0 / 3.0)
    assert metrics["Acc"] == pytest.approx(0.75)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] > 0.0


def test_evaluate_binary_perfect_model() -> None:
    """A perfectly separating binary model yields ideal metrics and counts."""
    model = _BinaryScoreModel()
    result = evaluate(model, _binary_loader(6, 4))

    assert result["tp"] == pytest.approx(4.0)
    assert result["tn"] == pytest.approx(6.0)
    assert result["fp"] == pytest.approx(0.0)
    assert result["fn"] == pytest.approx(0.0)
    assert result["Se"] == pytest.approx(1.0)
    assert result["Pplus"] == pytest.approx(1.0)
    assert result["Sp"] == pytest.approx(1.0)
    assert result["F1"] == pytest.approx(1.0)
    assert result["Acc"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)
    assert result["n_samples"] == pytest.approx(10.0)
    assert np.isfinite(result["loss"])
    assert result["confusion_matrix"] == [[6, 0], [0, 4]]


def test_evaluate_returns_roc_curves() -> None:
    """Requesting curves returns JSON-serializable ROC arrays."""
    result = evaluate(_BinaryScoreModel(), _binary_loader(), return_curves=True)
    curves = result["curves"]
    assert {"fpr", "tpr", "thresholds"}.issubset(curves)
    assert isinstance(curves["fpr"], list)
    assert len(curves["fpr"]) == len(curves["tpr"]) == len(curves["thresholds"])


def test_evaluate_multiclass() -> None:
    """A perfectly separating multiclass model yields diagonal confusion counts."""
    model = _MulticlassModel(n_classes=3)
    result = evaluate(model, _multiclass_loader(n_classes=3, per_class=5))

    assert result["Acc"] == pytest.approx(1.0)
    assert result["F1"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["n_samples"] == pytest.approx(15.0)
    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.shape == (3, 3)
    np.testing.assert_array_equal(matrix, np.eye(3, dtype=int) * 5)


class _RecordingWriter:
    """Collect scalar logs so logging can be asserted without TensorBoard."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int | None]] = []

    def add_scalar(self, tag: str, value: float, step: int | None) -> None:
        self.scalars.append((tag, value, step))


def test_evaluate_in_training_logs_and_saves_figures(tmp_path: Path) -> None:
    """The training wrapper logs finite scalars and writes diagnostic plots."""
    writer = _RecordingWriter()
    result = evaluate_in_training(
        _BinaryScoreModel(),
        _binary_loader(),
        writer=writer,
        step=11,
        prefix="val",
        save_dir=tmp_path,
        class_names=["normal", "abnormal"],
    )

    assert result["Acc"] == pytest.approx(1.0)
    assert writer.scalars
    assert all(tag.startswith("val/") for tag, _, _ in writer.scalars)
    assert all(step == 11 for _, _, step in writer.scalars)
    assert (tmp_path / "val_confusion_matrix.png").is_file()
    assert (tmp_path / "val_roc_curve.png").is_file()
