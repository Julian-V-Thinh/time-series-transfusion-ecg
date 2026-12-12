"""Additional correctness tests for metric primitives and APIs.

These complement ``tests/test_metrics.py`` by covering metric classes/functions
that were previously untested or only indirectly exercised.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics.clinical_validity import (
    _CLINICAL_KEYS,
    ClinicalIntervals,
    compare_clinical_distributions,
    summarize_clinical_distribution,
)
from src.evaluation.metrics.diversity import DensityCoverage
from src.evaluation.metrics.downstream_effectiveness import classification_metrics
from src.evaluation.metrics.fidelity import DTW, FED, PearsonCorrelation, PrecisionRecall
from src.evaluation.metrics.utils import as_labels, flatten_samples


def _pulse_train(n_beats: int = 6, beat_interval_sec: float = 0.8, fs: float = 360.0, seed: int = 0) -> np.ndarray:
    length = int(fs * (n_beats * beat_interval_sec + 1.0))
    signal = np.zeros(length, dtype=np.float64)
    morphology = np.array([0.2, 0.6, 1.0, 0.6, 0.2])
    for beat in range(n_beats):
        center = int(fs * (0.5 + beat * beat_interval_sec))
        signal[center - 2 : center + 3] += morphology
    signal += np.random.default_rng(seed).normal(0.0, 0.01, size=length)
    return signal


def test_pearson_correlation_identity_and_shift() -> None:
    rng = np.random.default_rng(0)
    real = rng.normal(size=(20, 64, 1))
    assert PearsonCorrelation().compute(real, real.copy()) == pytest.approx(1.0, abs=1e-6)

    inverted = -real
    corr = PearsonCorrelation().compute(real, inverted)
    assert corr == pytest.approx(-1.0, abs=1e-6)


def test_prdc_and_density_coverage_return_expected_keys() -> None:
    rng = np.random.default_rng(1)
    real = rng.normal(size=(40, 16, 1))
    fake = rng.normal(size=(40, 16, 1))
    prdc = PrecisionRecall(nearest_k=3).compute(real, fake)
    assert set(prdc) == {"precision", "recall", "density", "coverage"}
    assert all(np.isfinite(v) for v in prdc.values())

    dc = DensityCoverage(nearest_k=3).compute(real, fake)
    assert set(dc) == {"density", "coverage"}
    assert all(np.isfinite(v) for v in dc.values())


def test_dtw_identity_is_zero_when_available() -> None:
    pytest.importorskip("dtw")
    real = np.sin(np.linspace(0, 4 * np.pi, 64))[None, :, None]
    value = DTW().compute(real, real.copy())
    assert value == pytest.approx(0.0, abs=1e-6)


def test_dtw_raises_clear_error_when_dependency_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "dtw":
            raise ImportError("no dtw")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    real_arr = np.zeros((2, 8, 1))
    with pytest.raises(ImportError, match="dtw-python"):
        DTW().compute(real_arr, real_arr.copy())


def test_classification_metrics_binary_and_multiclass() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_score = np.array([0.1, 0.7, 0.8, 0.9])
    metrics = classification_metrics(y_true, y_pred, y_score)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall_macro"] == pytest.approx(0.75)
    assert 0.0 <= metrics["roc_auc"] <= 1.0

    y_true_mc = np.array([0, 1, 2, 0, 1, 2])
    y_pred_mc = np.array([0, 1, 2, 0, 2, 2])
    y_score_mc = np.eye(3)[y_pred_mc]
    metrics_mc = classification_metrics(y_true_mc, y_pred_mc, y_score_mc)
    assert metrics_mc["accuracy"] == pytest.approx(5 / 6)
    assert np.isfinite(metrics_mc["f1_macro"])


def test_clinical_compare_distributions_api() -> None:
    fs = 360.0
    windows = np.stack([_pulse_train(fs=fs, seed=i) for i in range(4)])[:, :, None]
    result = compare_clinical_distributions(windows, windows.copy(), fs=fs, max_samples=4)
    assert set(result) == {"real", "fake", "abs_diff", "ks_statistic"}
    for key in _CLINICAL_KEYS:
        assert key in result["real"]
        assert key in result["fake"]
        assert key in result["abs_diff"]
        assert key in result["ks_statistic"]
    assert result["real"]["rr_mean_ms"] == pytest.approx(result["fake"]["rr_mean_ms"], abs=1e-6)


def test_summarize_clinical_distribution_rejects_bad_max_samples() -> None:
    windows = np.zeros((2, 64, 1))
    with pytest.raises(ValueError, match="max_samples"):
        summarize_clinical_distribution(windows, max_samples=0)


def test_as_labels_and_flatten_samples() -> None:
    one_hot = np.array([[1, 0], [0, 1], [0, 1]])
    np.testing.assert_array_equal(as_labels(one_hot), np.array([0, 1, 1]))
    np.testing.assert_array_equal(as_labels([1, 2, 3]), np.array([1, 2, 3]))

    arr = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    flat = flatten_samples(arr)
    assert flat.shape == (2, 12)


def test_fed_compute_with_fake_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """FED should compute Fréchet distance from encoder embeddings."""

    def fake_encode(self, data):
        arr = np.asarray(data)
        # deterministic 2D embedding: mean and std per sample
        return np.stack([arr.mean(axis=(1, 2)), arr.std(axis=(1, 2))], axis=1)

    metric = FED()
    monkeypatch.setattr(metric, "load", lambda checkpoint=None: metric)
    monkeypatch.setattr(metric, "_encode", fake_encode.__get__(metric, FED))
    real = np.random.default_rng(0).normal(size=(16, 64, 1))
    same = metric.compute(real, real.copy())
    shifted = metric.compute(real, real + 3.0)
    assert same == pytest.approx(0.0, abs=1e-6)
    assert shifted > same
