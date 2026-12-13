from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

# Ensure sibling imports work regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.evaluation.metrics.base import (
    as_3d,
    as_pair,
    detect_single_beat_rpeak,
    jsd_1d,
    wasserstein_1d,
    welch_band_psd,
)
from src.evaluation.metrics.clinical import SingleBeatClinicalMetric
from src.evaluation.metrics.diversity import BetaRecallAndCoverage, DeltaSpectralEntropy
from src.evaluation.metrics.fidelity import (
    AlphaPrecision,
    LDSMetric,
    MMDSquared,
    WelchPSDBandMetric,
    compute_embedding_frechet,
)


def _make_beats(n: int = 32, length: int = 256, fs: float = 360.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / fs
    center = length / (2.0 * fs)
    out = np.zeros((n, length, 1), dtype=np.float64)
    for i in range(n):
        amp = rng.uniform(0.9, 1.1)
        shift = rng.normal(0.0, 0.003)
        out[i, :, 0] = amp * np.exp(-0.5 * ((t - (center + shift)) / 0.016) ** 2) + rng.normal(
            0.0, 0.02, size=length
        )
    return out


def test_as_3d_handles_1d_2d_3d_and_ragged_object() -> None:
    assert as_3d(np.ones(100)).shape == (1, 100, 1)
    assert as_3d(np.ones((4, 100))).shape == (4, 100, 1)
    assert as_3d(np.ones((4, 100, 2))).shape == (4, 100, 2)

    ragged = np.empty(2, dtype=object)
    ragged[0] = np.ones((80, 1))
    ragged[1] = np.ones((120, 1))
    padded = as_3d(ragged)
    assert padded.shape == (2, 120, 1)
    assert np.all(padded[0, 80:, 0] == 0.0)


def test_as_pair_is_deterministic_and_checks_shape() -> None:
    r = _make_beats(30, seed=1)
    f = _make_beats(30, seed=2)
    r1, f1 = as_pair(r, f, max_samples=16, seed=7)
    r2, f2 = as_pair(r, f, max_samples=16, seed=7)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(f1, f2)

    with pytest.raises(ValueError, match="share"):
        as_pair(r, np.ones((10, 128, 1)))


def test_base_distances_and_psd() -> None:
    p = np.array([0.2, 0.5, 0.3])
    assert jsd_1d(p, p) < 1e-12
    assert jsd_1d(p, np.array([0.8, 0.1, 0.1])) > 0.0
    assert wasserstein_1d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0

    beats = _make_beats(8)
    freqs, psd = welch_band_psd(beats, fs=360.0, fmin=0.5, fmax=40.0)
    assert freqs.min() >= 0.5 and freqs.max() <= 40.0
    assert psd.shape == (8, len(freqs))


def test_fidelity_metrics_order_and_bounds() -> None:
    real = _make_beats(32, seed=10)
    identical = real.copy()
    noisy = real + np.random.default_rng(11).normal(0.0, 0.4, size=real.shape)

    mmd = MMDSquared(max_samples=32, seed=42)
    assert mmd(real, identical) < 1e-6
    assert mmd(real, noisy) > mmd(real, identical)

    psd = WelchPSDBandMetric(fs=360.0, max_samples=32, seed=42)
    p_id = psd(real, identical)
    p_no = psd(real, noisy)
    assert p_id["mae"] < 1e-12 and p_id["jsd"] < 1e-12
    assert p_no["mae"] > p_id["mae"]

    ap = AlphaPrecision(alpha=0.95, max_samples=32, seed=42)
    assert 0.0 <= ap(real, identical) <= 1.0

    lds = LDSMetric(max_samples=32, seed=42)(real, noisy)
    assert 0.0 <= lds["lds"] <= 1.0
    assert 0.0 <= lds["discriminative_acc"] <= 1.0

    emb = np.random.default_rng(5).normal(size=(30, 16))
    assert compute_embedding_frechet(emb, emb) < 1e-6
    assert compute_embedding_frechet(emb, emb + 2.0) > 1.0


def test_diversity_metrics_bounds() -> None:
    real = _make_beats(32, seed=20)
    identical = real.copy()

    ent = DeltaSpectralEntropy(fs=360.0, max_samples=32, seed=42)(real, identical)
    assert ent["abs_delta_entropy"] < 1e-12

    div = BetaRecallAndCoverage(k=5, max_samples=32, seed=42)(real, identical)
    assert 0.0 <= div["beta_recall"] <= 1.0
    assert 0.0 <= div["coverage_k5"] <= 1.0


def test_clinical_single_beat_metric() -> None:
    real = _make_beats(24, length=256, fs=360.0, seed=30)
    peak, n_peaks = detect_single_beat_rpeak(real[0, :, 0], fs=360.0)
    assert peak is not None and n_peaks == 1

    labels = np.array([0, 1, 2, 0] * 6, dtype=np.int64)
    clin = SingleBeatClinicalMetric(fs=360.0, max_samples=24, seed=42).compute(
        real, real.copy(), labels_real=labels, labels_fake=labels
    )
    assert clin["single_peak_validity_rate_pct"] >= 90.0
    assert clin["qrs_width_w1"] < 1e-9
    assert clin["amplitude_std_w1"] < 1e-9
    assert "class_wise_qrs" in clin
