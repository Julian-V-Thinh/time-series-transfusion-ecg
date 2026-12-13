"""Numerical tests for the synthetic-ECG evaluation metrics.

The tests use small synthetic arrays so they run quickly while still checking
the properties that matter for evaluation: identical inputs score optimally,
shifted/independent inputs score worse, shapes are validated, and clinical
statistics recover a known rhythm.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.features.beat_morphology import (
    detect_single_beat_rpeak,
    estimate_beat_qrs_ms,
    rr_summary,
)
from src.evaluation.metrics import (
    METRIC_REGISTRY,
    build_metric,
    list_metrics,
    register_metric,
)
from src.evaluation.metrics.arrays import (
    as_3d,
    as_beats,
    as_labels,
    as_pair,
    flatten_metrics,
    flatten_samples,
    is_ragged,
    resample_beats,
    sample_pair,
    unify,
)
from src.evaluation.metrics.clinical import BeatMorphologyClinical, RRDistributionClinical
from src.evaluation.metrics.distances import (
    frechet_distance,
    jsd_1d,
    multi_scale_mmd2,
    prdc_stats,
    wasserstein_1d,
)
from src.evaluation.metrics.diversity import PRDCKnn, ShannonLabelEntropy, SpectralEntropyDelta
from src.evaluation.metrics.fidelity import (
    ACF,
    DTW,
    FED,
    FFTMAE,
    KSCoordinatewise,
    MMDSquared,
    PSD,
    RMSE,
    CentroidRadiusPrecision,
    ContextFID,
    DiscriminatorLogReg,
    PearsonBestMatch,
    WelchPSDBand,
)
from src.evaluation.metrics.spectral import (
    autocorrelation,
    power_spectral_density,
    shannon_entropy,
    spectral_entropy_per_sample,
    welch_band_psd,
)
from src.evaluation.metrics.utility import (
    TSTR,
    TRTS,
    classification_metrics,
    compute_detection_slice_metrics,
    compute_ranking_metrics_at_k,
)


def _gaussian_batch(n: int = 60, length: int = 32, channels: int = 1, seed: int = 0) -> np.ndarray:
    """Return a reproducible standard-normal batch of windows."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, length, channels))


def _make_beats(n: int = 24, length: int = 256, fs: float = 360.0, seed: int = 0) -> np.ndarray:
    """Beat-like windows with a single broad Gaussian QRS complex."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / fs
    centre = length / (2.0 * fs)
    out = np.zeros((n, length, 1), dtype=np.float64)
    for i in range(n):
        amp = rng.uniform(0.9, 1.1)
        shift = rng.normal(0.0, 0.003)
        out[i, :, 0] = amp * np.exp(-0.5 * ((t - (centre + shift)) / 0.016) ** 2)
        out[i, :, 0] += rng.normal(0.0, 0.02, size=length)
    return out


def _pulse_train(
    n_beats: int = 6,
    beat_interval_sec: float = 0.8,
    fs: float = 360.0,
    seed: int = 20,
) -> np.ndarray:
    """Sparse ECG-like pulse train with a known RR interval."""
    length = int(fs * (n_beats * beat_interval_sec + 1.0))
    signal = np.zeros(length, dtype=np.float64)
    morphology = np.array([0.2, 0.6, 1.0, 0.6, 0.2])
    for beat in range(n_beats):
        centre = int(fs * (0.5 + beat * beat_interval_sec))
        signal[centre - 2 : centre + 3] += morphology
    signal += np.random.default_rng(seed).normal(0.0, 0.01, size=length)
    return signal


# --------------------------------------------------------------------------- arrays
def test_as_3d_normalizes_supported_layouts_and_rejects_ragged() -> None:
    """Fixed layouts are normalized; variable-length beats must use unify()."""
    assert as_3d(np.arange(8.0)).shape == (1, 8, 1)
    assert as_3d(np.arange(24.0).reshape(3, 8)).shape == (3, 8, 1)
    assert as_3d(np.arange(48.0).reshape(3, 8, 2)).shape == (3, 8, 2)

    with pytest.raises(ValueError):
        as_3d(np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError):
        as_3d(np.array([0.0, np.nan]))

    ragged = [np.ones((80, 1)), np.ones((120, 1))]
    with pytest.raises(ValueError, match="variable-length"):
        as_3d(ragged)


def test_variable_length_beats_are_resampled_not_padded() -> None:
    """Ragged beats are kept intact and resampled to one length on demand."""
    beats = [np.ones((80, 1)), np.ones((120, 1))]
    parsed = as_beats(beats)
    assert is_ragged(parsed)
    assert [b.shape[0] for b in parsed] == [80, 120]

    resampled = resample_beats(parsed, 100)
    assert resampled.shape == (2, 100, 1)

    unified = unify(parsed)
    assert unified[0].shape == (2, 100, 1)


def test_unify_rejects_fixed_sets_with_different_lengths() -> None:
    """Two fixed-length sets with different T are an error without ``length``."""
    with pytest.raises(ValueError, match="differ in T"):
        unify(np.zeros((3, 8, 1)), np.zeros((3, 9, 1)))

    a, b = unify(np.zeros((3, 8, 1)), np.zeros((3, 9, 1)), length=8)
    assert a.shape == (3, 8, 1) and b.shape == (3, 8, 1)


def test_as_pair_is_deterministic_and_label_safe() -> None:
    """Subsampling is reproducible and returns the indices used for labels."""
    real = _gaussian_batch(40, 16, seed=1)
    fake = _gaussian_batch(50, 16, seed=2)

    sample = sample_pair(real, fake, max_samples=12, seed=7)
    again = sample_pair(real, fake, max_samples=12, seed=7)
    np.testing.assert_array_equal(sample.real, again.real)
    np.testing.assert_array_equal(sample.fake, again.fake)
    assert sample.real.shape == (12, 16, 1)
    assert sample.fake.shape == (12, 16, 1)

    # Indices refer to the original inputs, so labels stay aligned.
    np.testing.assert_array_equal(sample.real, real[sample.real_idx])
    np.testing.assert_array_equal(sample.fake, fake[sample.fake_idx])

    with pytest.raises(ValueError):
        as_pair(real, _gaussian_batch(40, 17, seed=3))
    with pytest.raises(ValueError, match="channel"):
        as_pair(real, _gaussian_batch(40, 16, channels=2, seed=4))


def test_as_labels_and_flatten_samples() -> None:
    """One-hot labels collapse to indices and samples flatten per window."""
    one_hot = np.array([[1, 0], [0, 1], [0, 1]])
    np.testing.assert_array_equal(as_labels(one_hot), np.array([0, 1, 1]))
    np.testing.assert_array_equal(as_labels([1, 2, 3]), np.array([1, 2, 3]))

    arr = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    assert flatten_samples(arr).shape == (2, 12)


def test_flatten_metrics_keeps_finite_scalars_only() -> None:
    flat = flatten_metrics(
        {"a": 1.0, "b": {"c": 2.0, "d": float("nan")}, "e": True, "f": "text"}
    )
    assert flat == {"a": 1.0, "b/c": 2.0}


# --------------------------------------------------------------------------- distances
def test_distribution_distance_primitives() -> None:
    """JSD, Wasserstein and Fréchet behave as expected on simple data."""
    p = np.array([0.2, 0.5, 0.3])
    assert jsd_1d(p, p) < 1e-12
    assert jsd_1d(p, np.array([0.8, 0.1, 0.1])) > 0.0
    assert wasserstein_1d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0

    rng = np.random.default_rng(21)
    x = rng.normal(size=(200, 4))
    shift = np.array([1.0, -1.0, 2.0, 0.5])
    value = frechet_distance(x, x + shift)
    assert value == pytest.approx(float(shift @ shift), rel=0.05, abs=0.05)


def test_mmd_identity_near_and_shifted() -> None:
    """MMD is zero for copies, smaller for near copies, and symmetric."""
    real = _gaussian_batch(60, 24, seed=10)
    near = real + 0.01 * np.random.default_rng(11).normal(size=real.shape)
    shifted = real + 2.0

    identical = MMDSquared().compute(real, real.copy())
    near_score = MMDSquared().compute(real, near)
    shifted_score = MMDSquared().compute(real, shifted)

    assert identical < 1e-10
    assert near_score < shifted_score
    assert MMDSquared().compute(real, near) == pytest.approx(
        MMDSquared().compute(near, real), rel=1e-8, abs=1e-10
    )
    assert multi_scale_mmd2(flatten_samples(real), flatten_samples(real.copy())) < 1e-10


def test_prdc_identity_is_optimal() -> None:
    """PRDC is maximal when the two waveform sets are identical."""
    real = _gaussian_batch(60, 12, seed=18)
    stats = prdc_stats(flatten_samples(real), flatten_samples(real.copy()), k=3)
    assert set(stats) == {"precision", "recall", "density", "coverage"}
    assert stats["precision"] == pytest.approx(1.0)
    assert stats["recall"] == pytest.approx(1.0)
    assert stats["coverage"] == pytest.approx(1.0)
    assert stats["density"] > 0.0


# --------------------------------------------------------------------------- spectral
def test_power_spectral_density_locates_sinusoid() -> None:
    """The periodogram peak matches the frequency of a pure sinusoid."""
    fs, freq = 128.0, 16.0
    t = np.arange(256) / fs
    sine = np.sin(2.0 * np.pi * freq * t)[None, :, None].repeat(4, axis=0)
    freqs, psd = power_spectral_density(sine, fs=fs)
    peak_freq = float(freqs[int(np.argmax(psd.mean(axis=0)))])
    assert abs(peak_freq - freq) <= fs / sine.shape[1]


def test_welch_band_psd_restricts_frequency_band() -> None:
    beats = _make_beats(8, length=256)
    freqs, psd = welch_band_psd(beats, fs=360.0, fmin=0.5, fmax=40.0)
    assert freqs.min() >= 0.5 and freqs.max() <= 40.0
    assert psd.shape == (8, len(freqs))


def test_acf_identity_and_periodic_signal() -> None:
    """ACF distance is zero for copies and peaks at the signal period."""
    real = _gaussian_batch(30, 64, seed=12)
    assert ACF().compute(real, real.copy()) < 1e-10

    period = 16
    t = np.arange(128)
    sine = np.sin(2.0 * np.pi * t / period)[None, :, None].repeat(5, axis=0)
    curve = autocorrelation(sine, max_lag=40).mean(axis=0)
    assert np.isclose(curve[0], 1.0, atol=1e-6)
    peak_lag = int(np.argmax(curve[4:])) + 4
    assert abs(peak_lag - period) <= 1
    assert ACF().compute(sine, _gaussian_batch(5, 128, seed=13)) > 0.0


def test_psd_and_fft_identity() -> None:
    real = _gaussian_batch(20, 128, seed=13)
    assert PSD(fs=128.0).compute(real, real.copy()) < 1e-10
    assert FFTMAE().compute(real, real.copy()) < 1e-10


def test_spectral_and_shannon_entropy_extremes() -> None:
    """A sinusoid has lower spectral entropy than broadband noise."""
    t = np.arange(256)
    sine = np.sin(2.0 * np.pi * 8.0 * t / 256.0)[None, :, None].repeat(10, axis=0)
    noise = _gaussian_batch(10, 256, seed=16)

    _, psd_sine = welch_band_psd(sine, fs=360.0)
    _, psd_noise = welch_band_psd(noise, fs=360.0)
    assert 0.0 <= spectral_entropy_per_sample(psd_sine).mean() <= 1.0
    assert spectral_entropy_per_sample(psd_sine).mean() < spectral_entropy_per_sample(psd_noise).mean()

    uniform = np.array([0, 1, 2, 3] * 25)
    constant = np.zeros(100, dtype=np.int64)
    one_hot = np.eye(4, dtype=np.int64)[uniform]
    assert shannon_entropy(uniform) == pytest.approx(1.0)
    assert shannon_entropy(one_hot) == pytest.approx(1.0)
    assert shannon_entropy(constant) == pytest.approx(0.0)


# --------------------------------------------------------------------------- fidelity
def test_rmse_identity_and_pair_mode() -> None:
    """RMSE is zero for copies and equals the offset in pair/mean mode."""
    real = _gaussian_batch(20, 16, seed=14)
    for mode in ("nearest", "pair", "mean"):
        assert RMSE(mode=mode).compute(real, real.copy()) == 0.0

    offset = real + 1.0
    assert RMSE(mode="pair").compute(real, offset) == pytest.approx(1.0, abs=1e-6)
    assert RMSE(mode="mean").compute(real, offset) == pytest.approx(1.0, abs=1e-6)
    assert RMSE(mode="nearest").compute(real, offset) >= 0.0


def test_ks_coordinatewise_identity_and_separation() -> None:
    """KS reports no difference for copies and full separation for shifts."""
    real = _gaussian_batch(40, 16, seed=15)
    identical = KSCoordinatewise().compute(real, real.copy())
    assert identical["mean_statistic"] == pytest.approx(0.0)
    assert identical["max_statistic"] == pytest.approx(0.0)
    assert identical["mean_p_value"] == pytest.approx(1.0)
    assert identical["fraction_significant"] == pytest.approx(0.0)

    shifted = KSCoordinatewise().compute(real, real + 6.0)
    assert shifted["mean_statistic"] == pytest.approx(1.0, abs=1e-6)
    assert shifted["fraction_significant"] == pytest.approx(1.0)
    assert shifted["mean_p_value"] < 1e-3


def test_welch_band_metric_and_centroid_radius() -> None:
    real = _make_beats(32, seed=10)
    noisy = real + np.random.default_rng(11).normal(0.0, 0.4, size=real.shape)

    psd = WelchPSDBand(fs=360.0, max_samples=32, seed=42)
    p_id, p_no = psd(real, real.copy()), psd(real, noisy)
    assert p_id["mae"] < 1e-12 and p_id["jsd"] < 1e-12
    assert p_no["mae"] > p_id["mae"]

    ap = CentroidRadiusPrecision(alpha=0.95, max_samples=32, seed=42)
    assert 0.9 <= ap(real, real.copy()) <= 1.0


def test_discriminative_score_indistinguishable_and_separable() -> None:
    """Copies are hard to distinguish while shifted sets are easy."""
    rng = np.random.default_rng(17)
    real = rng.normal(size=(200, 8, 1))

    copied = DiscriminatorLogReg().compute(real, real.copy())
    assert copied["score"] < 0.5

    separable = DiscriminatorLogReg().compute(real, real + 4.0)
    assert separable["accuracy"] > 0.9
    assert separable["score"] > 0.8


def test_pearson_bestmatch_identity_and_independence() -> None:
    rng = np.random.default_rng(23)
    real = rng.normal(size=(20, 64, 1))
    assert PearsonBestMatch().compute(real, real.copy()) == pytest.approx(1.0, abs=1e-6)
    assert PearsonBestMatch().compute(real, -real) < 1.0


def test_dtw_identity_when_available() -> None:
    pytest.importorskip("dtw")
    sine = np.sin(np.linspace(0, 4 * np.pi, 64))[None, :, None]
    assert DTW(max_samples=8).compute(sine, sine.copy()) == pytest.approx(0.0, abs=1e-6)


def test_dtw_raises_clear_error_when_dependency_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "dtw":
            raise ImportError("no dtw")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    arr = np.zeros((2, 8, 1))
    with pytest.raises(ImportError, match="dtw-python"):
        DTW().compute(arr, arr.copy())


def test_context_fid_lightweight_fit_and_checkpoint(tmp_path) -> None:
    """A tiny TS2Vec encoder yields zero distance for copies and more for shifts."""
    rng = np.random.default_rng(22)
    real = rng.normal(size=(12, 32, 1))
    metric = ContextFID(
        output_dims=4, hidden_dims=4, depth=1, batch_size=4, fit_iters=1, max_samples=12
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
    assert restored.compute(real, real.copy(), encoder=restored.encoder) == pytest.approx(
        copied, abs=1e-6
    )


def test_fed_compute_with_fake_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """FED computes a Fréchet distance from encoder embeddings."""

    def fake_encode(self, data):
        arr = np.asarray(data)
        return np.stack([arr.mean(axis=(1, 2)), arr.std(axis=(1, 2))], axis=1)

    metric = FED()
    monkeypatch.setattr(metric, "load", lambda checkpoint=None: metric)
    monkeypatch.setattr(metric, "_encode", fake_encode.__get__(metric, FED))
    real = np.random.default_rng(0).normal(size=(16, 64, 1))
    same = metric.compute(real, real.copy())
    shifted = metric.compute(real, real + 3.0)
    assert same == pytest.approx(0.0, abs=1e-6)
    assert shifted > same


# --------------------------------------------------------------------------- diversity
def test_diversity_metrics_bounds() -> None:
    real = _make_beats(32, seed=20)
    identical = real.copy()

    ent = SpectralEntropyDelta(fs=360.0, max_samples=32, seed=42)(real, identical)
    assert ent["abs_delta_entropy"] < 1e-12

    div = PRDCKnn(k=5, max_samples=32, seed=42)(real, identical)
    assert set(div) == {"precision", "recall", "density", "coverage"}
    assert div["precision"] == pytest.approx(1.0)
    assert div["recall"] == pytest.approx(1.0)
    assert div["coverage"] == pytest.approx(1.0)
    assert div["density"] > 0.0

    uniform = np.array([0, 1, 2, 3] * 25)
    assert ShannonLabelEntropy().compute(uniform) == pytest.approx(1.0)
    assert ShannonLabelEntropy().compute(np.zeros(100, dtype=np.int64)) == pytest.approx(0.0)


# --------------------------------------------------------------------------- clinical
def test_clinical_r_peak_and_rr_detection() -> None:
    """Single-beat peak detection and RR statistics recover a known rhythm."""
    fs = 360.0
    signal = _pulse_train(n_beats=6, beat_interval_sec=0.8, fs=fs)
    peak, n_peaks = detect_single_beat_rpeak(signal, fs=fs)
    assert peak is not None and n_peaks >= 1

    rr_ms = np.full(6, 800.0)
    summary = rr_summary(rr_ms)
    assert summary["rr_mean_ms"] == pytest.approx(800.0)
    assert summary["hr_mean_bpm"] == pytest.approx(75.0)
    assert summary["rr_std_ms"] == pytest.approx(0.0)

    spike = np.zeros(128)
    spike[60:65] = [0.2, 0.6, 1.0, 0.6, 0.2]
    peak_idx, n_peaks = detect_single_beat_rpeak(spike, fs=fs)
    assert peak_idx is not None and n_peaks == 1
    assert estimate_beat_qrs_ms(spike, peak_idx, fs) > 0.0


def test_clinical_single_beat_metric_identical_distributions() -> None:
    """Morphology distances vanish when real and fake contain the same beats."""
    fs = 360.0
    real = _make_beats(24, length=256, fs=fs, seed=30)
    labels = np.array([0, 1, 2, 0] * 6, dtype=np.int64)
    clin = BeatMorphologyClinical(fs=fs, max_samples=24, seed=42).compute(
        real, real.copy(), labels_real=labels, labels_fake=labels
    )
    assert clin["single_peak_validity_rate_pct"] >= 90.0
    assert clin["qrs_width_w1"] < 1e-9
    assert clin["amplitude_std_w1"] < 1e-9
    assert clin["rpeak_ratio_w1"] < 1e-9
    assert "class_wise_qrs" in clin
    assert {"class_0_qrs_ms", "class_0_qrs_w1"}.issubset(clin["class_wise_qrs"])


def test_clinical_rr_distribution_metric() -> None:
    real_rr = np.full(10, 800.0)
    out = RRDistributionClinical().compute(real_rr, real_rr.copy())
    assert out["real_rr_mean_ms"] == pytest.approx(800.0)
    assert out["fake_rr_mean_ms"] == pytest.approx(800.0)
    assert out["rr_w1_ms"] == pytest.approx(0.0)

    shifted = RRDistributionClinical().compute(real_rr, real_rr + 20.0)
    assert shifted["rr_w1_ms"] == pytest.approx(20.0)


# --------------------------------------------------------------------------- utility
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


def test_detection_slice_metrics_known_counts() -> None:
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 2])
    result = compute_detection_slice_metrics(
        y_true, y_pred, np.array([0.1, 0.8, 0.9, 0.7])
    )
    assert result["n_samples"] == pytest.approx(4.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)
    assert {"N", "S", "V", "F", "Q"}.issubset(result["aami"])
    assert result["aami"]["N"]["support"] == pytest.approx(1.0)
    assert result["aami"]["F"]["support"] == pytest.approx(1.0)


def test_ranking_metrics_at_k() -> None:
    query_labels = np.array([0, 1, 2, 3])
    gallery_labels = np.array([0, 1, 2, 3])
    ranked = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1]])
    result = compute_ranking_metrics_at_k(query_labels, gallery_labels, ranked, ks=(1, 2))
    assert result["K=1"]["P@1"] == pytest.approx(0.75)
    assert result["K=1"]["mAP@1"] == pytest.approx(0.75)
    assert set(result["K=2"]) == {"P@2", "HitRate@2", "mAP@2"}


# --------------------------------------------------------------------------- registry
def test_metric_registry_exposes_canonical_names() -> None:
    assert "fidelity_mmd_multiscale" in METRIC_REGISTRY
    assert "clinical_morphology_singlebeat" in METRIC_REGISTRY
    assert list_metrics("fidelity_")
    assert build_metric({"method": "fidelity_rmse_nearest", "params": {"mode": "mean"}}).mode == "mean"

    with pytest.raises(ValueError, match="Unknown metric"):
        build_metric({"method": "does_not_exist"})

    class _Dummy:
        pass

    with pytest.raises(ValueError, match="already registered"):
        register_metric("fidelity_mmd_multiscale")(_Dummy)
