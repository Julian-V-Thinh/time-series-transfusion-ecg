"""Numerical tests for the synthetic-ECG evaluation metrics.

The tests use small synthetic arrays so they run quickly while still checking
the properties that matter for evaluation: identical inputs score optimally,
shifted/independent inputs score worse, shapes are validated, and clinical
statistics recover a known rhythm.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    ACF,
    FFTMAE,
    KSTest,
    MMD,
    PSD,
    RMSE,
    ContextFID,
    ClinicalIntervals,
    DensityCoverage,
    DiscriminativeScore,
    PrecisionRecall,
    ShannonEntropy,
    SpectralEntropy,
    TSTR,
    TRTS,
    acf_statistic,
    as_3d,
    as_pair,
    as_pair_with_indices,
    frechet_distance,
)
from src.evaluation.metrics.utils import (
    autocorrelation,
    clinical_summary,
    detect_r_peaks,
    power_spectral_density,
    rr_stats,
)


def _gaussian_batch(n: int = 60, length: int = 32, channels: int = 1, seed: int = 0) -> np.ndarray:
    """Return a reproducible standard-normal batch of windows."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, length, channels))


def test_as_3d_normalizes_supported_layouts() -> None:
    """The shared array helper accepts (T,), (N, T) and (N, T, C)."""
    one_d = np.arange(8.0)
    assert as_3d(one_d).shape == (1, 8, 1)

    two_d = np.arange(24.0).reshape(3, 8)
    assert as_3d(two_d).shape == (3, 8, 1)

    three_d = np.arange(48.0).reshape(3, 8, 2)
    assert as_3d(three_d).shape == (3, 8, 2)

    with pytest.raises(ValueError):
        as_3d(np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError):
        as_3d(np.array([0.0, np.nan]))


def test_as_pair_subsampling_is_deterministic_and_aligned() -> None:
    """Subsampling keeps features and labels aligned and is reproducible."""
    real = _gaussian_batch(40, 16, seed=1)
    fake = _gaussian_batch(50, 16, seed=2)

    real_a, fake_a = as_pair(real, fake, max_samples=12, seed=7)
    real_b, fake_b = as_pair(real, fake, max_samples=12, seed=7)
    np.testing.assert_array_equal(real_a, real_b)
    np.testing.assert_array_equal(fake_a, fake_b)
    assert real_a.shape == (12, 16, 1)
    assert fake_a.shape == (12, 16, 1)

    real_full, fake_full, real_idx, fake_idx = as_pair_with_indices(
        real, fake, max_samples=12, seed=7
    )
    np.testing.assert_array_equal(real_a, real_full[real_idx])
    np.testing.assert_array_equal(fake_a, fake_full[fake_idx])

    with pytest.raises(ValueError):
        as_pair(real, _gaussian_batch(40, 17, seed=3))


def test_mmd_identity_near_and_shifted() -> None:
    """MMD is zero for copies, smaller for near copies, and symmetric."""
    real = _gaussian_batch(60, 24, seed=10)
    near = real + 0.01 * np.random.default_rng(11).normal(size=real.shape)
    shifted = real + 2.0

    identical = MMD().compute(real, real.copy())
    near_score = MMD().compute(real, near)
    shifted_score = MMD().compute(real, shifted)

    assert identical < 1e-10
    assert near_score < shifted_score
    assert np.isclose(
        MMD().compute(real, near), MMD().compute(near, real), rtol=1e-8, atol=1e-10
    )


def test_acf_identical_and_periodic_signal() -> None:
    """ACF distance is zero for copies and the ACF peaks at the period."""
    real = _gaussian_batch(30, 64, seed=12)
    assert ACF().compute(real, real.copy()) < 1e-10
    assert acf_statistic(real, real.copy()) < 1e-10

    period = 16
    t = np.arange(128)
    sine = np.sin(2.0 * np.pi * t / period)[None, :, None].repeat(5, axis=0)
    curve = autocorrelation(sine, max_lag=40).mean(axis=0)
    assert np.isclose(curve[0], 1.0, atol=1e-6)
    peak_lag = int(np.argmax(curve[4:])) + 4
    assert abs(peak_lag - period) <= 1

    different = ACF().compute(sine, sine[:, ::2, :].repeat(2, axis=1))
    assert different > 0.0


def test_psd_and_fft_identity_and_peak() -> None:
    """PSD/FFT distances are zero for copies and locate a sinusoid's frequency."""
    real = _gaussian_batch(20, 128, seed=13)
    assert PSD(fs=128.0).compute(real, real.copy()) < 1e-10
    assert FFTMAE().compute(real, real.copy()) < 1e-10

    fs = 128.0
    freq = 16.0
    t = np.arange(256) / fs
    sine = np.sin(2.0 * np.pi * freq * t)[None, :, None].repeat(4, axis=0)
    freqs, psd = power_spectral_density(sine, fs=fs)
    peak_freq = float(freqs[int(np.argmax(psd.mean(axis=0)))])
    assert abs(peak_freq - freq) <= fs / sine.shape[1]


def test_rmse_identity_and_pair_mode() -> None:
    """RMSE is zero for copies and equals the offset in pair mode."""
    real = _gaussian_batch(20, 16, seed=14)
    for mode in ("nearest", "pair", "mean"):
        assert RMSE(mode=mode).compute(real, real.copy()) == 0.0

    offset = real + 1.0
    assert np.isclose(RMSE(mode="pair").compute(real, offset), 1.0, atol=1e-6)
    assert np.isclose(RMSE(mode="mean").compute(real, offset), 1.0, atol=1e-6)
    # Nearest-neighbour matching can absorb a constant offset, so only check
    # that it remains finite and non-negative.
    assert RMSE(mode="nearest").compute(real, offset) >= 0.0


def test_ks_test_identity_and_separation() -> None:
    """The KS metric reports no difference for copies and full separation for shifts."""
    real = _gaussian_batch(40, 16, seed=15)
    identical = KSTest().compute(real, real.copy())
    assert identical["mean_statistic"] == pytest.approx(0.0)
    assert identical["max_statistic"] == pytest.approx(0.0)
    assert identical["mean_p_value"] == pytest.approx(1.0)
    assert identical["fraction_significant"] == pytest.approx(0.0)

    shifted = KSTest().compute(real, real + 6.0)
    assert shifted["mean_statistic"] == pytest.approx(1.0)
    assert shifted["fraction_significant"] == pytest.approx(1.0)
    assert shifted["mean_p_value"] < 1e-3


def test_spectral_entropy_orders_sine_and_noise() -> None:
    """A pure sinusoid has lower spectral entropy than broadband noise."""
    t = np.arange(256)
    sine = np.sin(2.0 * np.pi * 8.0 * t / 256.0)[None, :, None].repeat(10, axis=0)
    noise = _gaussian_batch(10, 256, seed=16)

    sine_entropy = SpectralEntropy().compute(sine)
    noise_entropy = SpectralEntropy().compute(noise)
    assert 0.0 <= sine_entropy <= 1.0
    assert 0.0 <= noise_entropy <= 1.0
    assert sine_entropy < noise_entropy


def test_shannon_entropy_extremes() -> None:
    """A uniform distribution is maximally entropic; a constant is not."""
    uniform = np.array([0, 1, 2, 3] * 25)
    constant = np.zeros(100, dtype=np.int64)
    one_hot = np.eye(4, dtype=np.int64)[uniform]

    assert ShannonEntropy().compute(uniform) == pytest.approx(1.0)
    assert ShannonEntropy().compute(one_hot) == pytest.approx(1.0)
    assert ShannonEntropy().compute(constant) == pytest.approx(0.0)


def test_discriminative_score_indistinguishable_and_separable() -> None:
    """Copies are hard to distinguish while shifted sets are easy."""
    rng = np.random.default_rng(17)
    real = rng.normal(size=(200, 8, 1))

    copied = DiscriminativeScore().compute(real, real.copy())
    assert 0.35 <= copied <= 0.65

    separable = DiscriminativeScore().compute(real, real + 4.0)
    assert separable > 0.9


def test_precision_recall_density_coverage_identity() -> None:
    """PRDC and density/coverage are maximal when the sets are identical."""
    real = _gaussian_batch(60, 12, seed=18)
    prdc = PrecisionRecall(nearest_k=3).compute(real, real.copy())
    assert set(prdc) == {"precision", "recall", "density", "coverage"}
    assert prdc["precision"] == pytest.approx(1.0)
    assert prdc["recall"] == pytest.approx(1.0)
    assert prdc["coverage"] == pytest.approx(1.0)
    assert prdc["density"] > 0.0

    dc = DensityCoverage(nearest_k=3).compute(real, real.copy())
    assert dc["coverage"] == pytest.approx(1.0)
    assert dc["density"] > 0.0


def test_tstr_and_trts_on_separable_classes() -> None:
    """Downstream transfer metrics recover a separable synthetic task."""
    rng = np.random.default_rng(19)
    length = 16
    n_per_class = 40

    def make(label: int) -> np.ndarray:
        x = rng.normal(size=(n_per_class, length, 1))
        if label == 1:
            x += 3.0
        return x

    real = np.concatenate([make(0), make(1)], axis=0)
    fake = np.concatenate([make(0), make(1)], axis=0)
    labels = np.array([0] * n_per_class + [1] * n_per_class)

    for metric in (TSTR(), TRTS()):
        result = metric.compute(real, labels, fake, labels)
        assert result["accuracy"] > 0.9
        assert result["roc_auc"] > 0.9
        assert result["n_train"] == pytest.approx(2 * n_per_class)
        assert result["n_test"] == pytest.approx(2 * n_per_class)


def _pulse_train(
    n_beats: int = 6,
    beat_interval_sec: float = 0.8,
    fs: float = 360.0,
    noise: float = 0.01,
    seed: int = 20,
) -> np.ndarray:
    """Build a sparse ECG-like pulse train with a known RR interval."""
    length = int(fs * (n_beats * beat_interval_sec + 1.0))
    signal = np.zeros(length, dtype=np.float64)
    morphology = np.array([0.2, 0.6, 1.0, 0.6, 0.2])
    for beat in range(n_beats):
        center = int(fs * (0.5 + beat * beat_interval_sec))
        signal[center - 2 : center + 3] += morphology
    signal += np.random.default_rng(seed).normal(0.0, noise, size=length)
    return signal


def test_clinical_r_peak_and_rr_detection() -> None:
    """R-peak detection recovers a known rhythm and heart rate."""
    fs = 360.0
    signal = _pulse_train(n_beats=6, beat_interval_sec=0.8, fs=fs)

    peaks = detect_r_peaks(signal, fs=fs)
    assert peaks.size == 6
    assert np.all(np.diff(peaks) > 0)

    rr = rr_stats(peaks, fs=fs)
    assert rr["rr_mean_ms"] == pytest.approx(800.0, abs=1e-6)
    assert rr["hr_mean_bpm"] == pytest.approx(75.0, abs=1e-6)
    assert rr["rr_std_ms"] == pytest.approx(0.0, abs=1e-6)

    # Inverted leads must yield the same rhythm.
    inverted = detect_r_peaks(-signal, fs=fs)
    assert inverted.size == peaks.size

    summary = clinical_summary(signal, fs=fs)
    assert summary["n_peaks"] == pytest.approx(6.0)
    assert summary["rr_mean_ms"] == pytest.approx(800.0, abs=1e-6)


def test_clinical_intervals_identical_distributions() -> None:
    """Clinical interval differences vanish when real and fake sets match."""
    fs = 360.0
    windows = np.stack(
        [_pulse_train(n_beats=3, beat_interval_sec=0.8, fs=fs, seed=i) for i in range(4)]
    )[:, :, None]

    result = ClinicalIntervals(fs=fs, max_samples=4).compute(windows, windows.copy())
    assert set(result) == {"real", "fake", "abs_diff", "ks_statistic"}
    for key, value in result["abs_diff"].items():
        if np.isfinite(value):
            assert value == pytest.approx(0.0, abs=1e-9), key
    for key, value in result["ks_statistic"].items():
        if np.isfinite(value):
            assert value == pytest.approx(0.0, abs=1e-9), key


def test_frechet_distance_matches_mean_shift() -> None:
    """For a pure mean shift the squared Fréchet distance equals the shift norm."""
    rng = np.random.default_rng(21)
    x = rng.normal(size=(200, 4))
    shift = np.array([1.0, -1.0, 2.0, 0.5])
    value = frechet_distance(x, x + shift)
    expected = float(shift @ shift)
    assert value == pytest.approx(expected, rel=0.05, abs=0.05)


def test_context_fid_lightweight_fit(tmp_path) -> None:
    """A tiny TS2Vec encoder yields zero distance for copies and more for shifts."""
    rng = np.random.default_rng(22)
    real = rng.normal(size=(12, 32, 1))
    metric = ContextFID(
        output_dims=4,
        hidden_dims=4,
        depth=1,
        batch_size=4,
        fit_iters=1,
        max_samples=12,
    )
    copied = metric.compute(real, real.copy())
    assert np.isfinite(copied)
    assert copied < 1e-6

    shifted = metric.compute(real, real + 2.0)
    assert np.isfinite(shifted)
    assert shifted > copied

    checkpoint = metric.save(tmp_path / "context_fid.pt")
    assert checkpoint.is_file()
    restored = ContextFID(output_dims=4, hidden_dims=4, depth=1, max_samples=12)
    restored.load(checkpoint, input_dims=1)
    restored_value = restored.compute(real, real.copy(), encoder=restored.encoder)
    assert restored_value == pytest.approx(copied, abs=1e-6)
