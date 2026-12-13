"""Tests for downstream classification evaluation helpers and diagnostic plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from src.evaluation.metrics.arrays import flatten_samples
from src.evaluation.metrics.utility import (
    TSTR,
    classification_metrics,
    compute_detection_slice_metrics,
    make_classifier,
)
from src.evaluation.visualization import plot_confusion_matrix, plot_roc_curve


def test_classification_metrics_known_counts() -> None:
    """Accuracy, macro precision/recall, F1 and ROC-AUC match hand counts."""
    metrics = classification_metrics(
        y_true=np.array([0, 0, 1, 1]),
        y_pred=np.array([0, 1, 1, 1]),
        y_score=np.array([0.1, 0.7, 0.8, 0.9]),
    )
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["recall_macro"] == pytest.approx(0.75)
    assert metrics["precision_macro"] == pytest.approx(5 / 6)
    assert metrics["f1_macro"] == pytest.approx(0.7333333333333334)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_classification_metrics_without_scores_and_single_class() -> None:
    no_scores = classification_metrics(np.array([0, 1, 1]), np.array([0, 1, 0]))
    assert np.isnan(no_scores["roc_auc"])

    # A single class yields no ROC curve; scikit-learn warns about the
    # degenerate confusion matrix, which is expected here.
    with pytest.warns(UserWarning):
        single_class = classification_metrics(
            np.array([1, 1, 1]), np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7])
        )
    assert np.isnan(single_class["roc_auc"])


def test_classification_metrics_multiclass_one_hot() -> None:
    y_true = np.eye(3)[np.array([0, 1, 2, 0, 1, 2])]
    y_pred = np.eye(3)[np.array([0, 1, 2, 0, 2, 2])]
    y_score = np.eye(3)[np.array([0, 1, 2, 0, 2, 2])]
    metrics = classification_metrics(y_true, y_pred, y_score)
    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert np.isfinite(metrics["f1_macro"])
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_compute_detection_slice_metrics_per_class_counts() -> None:
    """AAMI N/S/V/F counts and abnormal-vs-normal metrics are computed correctly."""
    result = compute_detection_slice_metrics(
        y_true=np.array([0, 1, 2, 3]),
        y_pred=np.array([0, 1, 2, 2]),
        y_score_abnormal=np.array([0.1, 0.8, 0.9, 0.7]),
    )
    assert result["n_samples"] == pytest.approx(4.0)
    assert result["abnormal_f1"] == pytest.approx(1.0)
    assert result["sensitivity"] == pytest.approx(1.0)
    assert result["ppv"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)

    assert result["aami"]["N"]["support"] == pytest.approx(1.0)
    assert result["aami"]["S"]["f1"] == pytest.approx(1.0)
    assert result["aami"]["V"]["f1"] == pytest.approx(2.0 / 3.0)
    assert result["aami"]["V"]["ppv"] == pytest.approx(0.5)
    assert result["aami"]["F"]["f1"] == pytest.approx(0.0)


def test_compute_detection_slice_metrics_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_detection_slice_metrics(np.array([0, 1, 2]), np.array([0, 1]))


def test_make_classifier_is_fitted_and_reproducible() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6))
    y = (x[:, 0] > 0).astype(int)
    model = make_classifier(seed=42).fit(x, y)
    prediction = model.predict(x)
    assert prediction.shape == y.shape
    assert np.mean(prediction == y) > 0.8

    custom = make_classifier(seed=1, factory=lambda random_state: DummyClassifier(strategy="most_frequent"))
    assert isinstance(custom, DummyClassifier)


def test_tstr_honours_custom_classifier_factory() -> None:
    """TSTR uses the supplied classifier factory (here a majority-vote baseline)."""
    rng = np.random.default_rng(1)
    real = rng.normal(size=(20, 8, 1))
    fake = rng.normal(size=(20, 8, 1))
    labels = np.array([0] * 15 + [1] * 5)

    result = TSTR(
        classifier=lambda random_state: DummyClassifier(strategy="most_frequent"),
        max_samples=20,
        seed=7,
    ).compute(real, labels, fake, labels)
    # Predicting the majority class everywhere gives 75% accuracy on this test set.
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["n_test"] == pytest.approx(20.0)


def test_classifier_evaluation_and_diagnostic_plots(tmp_path: Path) -> None:
    """A trained classifier is scored and its confusion/ROC curves are saved."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(120, 10, 1))
    y = (x[:, 0, 0] > 0).astype(np.int64)
    train, test = slice(0, 80), slice(80, 120)

    model = make_classifier(seed=3).fit(flatten_samples(x[train]), y[train])
    prediction = model.predict(flatten_samples(x[test]))
    scores = model.predict_proba(flatten_samples(x[test]))[:, 1]

    metrics = classification_metrics(y[test], prediction, scores)
    assert metrics["accuracy"] >= 0.9
    assert metrics["roc_auc"] > 0.9

    confusion = plot_confusion_matrix(
        y[test],
        prediction,
        tmp_path / "confusion.png",
        labels=["negative", "positive"],
        normalize=True,
        title="Held-out confusion",
    )
    roc = plot_roc_curve(y[test], scores, tmp_path / "roc.png")
    for figure in (confusion, roc):
        assert figure is not None
        matplotlib.pyplot.close(figure)
    for name in ("confusion.png", "roc.png"):
        assert (tmp_path / name).is_file()
