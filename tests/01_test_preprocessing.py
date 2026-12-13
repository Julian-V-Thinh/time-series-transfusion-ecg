from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

# Ensure sibling imports work regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from src.data.processing import (
    Normalizer,
    PreprocessConfig,
    bandpass_filter,
    denormalize_record,
    normalize,
    preprocess_record,
    preprocess_record_traced,
)


def _make_ecg_record(n_samples: int = 3600, fs: float = 360.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / fs
    # Mô phỏng nhịp tim ~72 bpm (0.833 s/nhịp) + trôi đường nền 0.1 Hz + nhiễu cao tần 60 Hz
    sig = 0.25 * np.sin(2 * np.pi * 0.1 * t) + 0.05 * np.sin(2 * np.pi * 60.0 * t)
    for beat_t in np.arange(0.4, n_samples / fs - 0.4, 0.833):
        sig += 1.5 * np.exp(-0.5 * ((t - beat_t) / 0.015) ** 2)
    sig += rng.normal(0.0, 0.02, size=n_samples)
    return sig.astype(np.float32)


def test_bandpass_filter_shape_and_validation() -> None:
    sig = _make_ecg_record(1800)
    out = bandpass_filter(sig, lowcut=0.5, highcut=40.0, fs=360.0, order=2)
    assert out.shape == (1800, 1)
    assert np.all(np.isfinite(out))

    # Tín hiệu quá ngắn cho sosfiltfilt phải báo lỗi rõ
    with pytest.raises(ValueError, match="too short"):
        bandpass_filter(np.zeros(5, dtype=np.float32), lowcut=0.5, highcut=40.0, fs=360.0, order=2)

    # Tần số cắt sai phạm vi Nyquist
    with pytest.raises(ValueError, match="lowcut < highcut < fs/2"):
        bandpass_filter(sig, lowcut=40.0, highcut=20.0, fs=360.0, order=2)

    # Tín hiệu chứa NaN
    bad = sig.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        bandpass_filter(bad, lowcut=0.5, highcut=40.0, fs=360.0, order=2)


@pytest.mark.parametrize("method", ["zscore", "robust_zscore"])
def test_normalize_and_denormalize_roundtrip(method: str) -> None:
    sig = _make_ecg_record(1000)[:, None]
    norm_x, stats = normalize(sig, method=method, eps=1e-8, clip_sigma=None)
    recovered = denormalize_record(norm_x, stats)

    assert norm_x.dtype == np.float32
    assert stats.method == method
    np.testing.assert_allclose(recovered, sig, rtol=1e-4, atol=1e-4)


def test_robust_zscore_handles_degenerate_iqr() -> None:
    # Đa số phần tử bằng 0 (IQR = 0), chỉ có vài xung đột biến
    sig = np.zeros((500, 1), dtype=np.float32)
    sig[100] = 5.0
    sig[300] = -4.0
    norm_x, stats = normalize(sig, method="robust_zscore", eps=1e-8, clip_sigma=5.0)
    assert np.all(np.isfinite(norm_x))
    assert stats.std > 0.0
    assert np.max(np.abs(norm_x)) <= 5.0


def test_preprocess_record_traced_metadata_and_inverse() -> None:
    cfg = PreprocessConfig(lowcut=0.5, highcut=40.0, fs=360.0, norm_method="robust_zscore")
    raw = _make_ecg_record(1800)
    res = preprocess_record_traced(raw, cfg, record_id="100", lead=0, lead_name="MLII")

    assert res.raw.shape == res.filtered.shape == res.normalized.shape == (1800, 1)
    assert res.metadata["record_id"] == "100"
    assert res.metadata["filter"]["zero_phase"] is True
    assert res.metadata["normalization"]["method"] == "robust_zscore"
    np.testing.assert_allclose(res.denormalize(), res.filtered, rtol=1e-4, atol=1e-4)

    # Khớp với hàm preprocess_record rút gọn
    norm_only, stats_only = preprocess_record(raw, cfg)
    np.testing.assert_allclose(norm_only, res.normalized, rtol=1e-6, atol=1e-6)
    assert stats_only == res.stats


def test_normalizer_requires_fit_before_transform() -> None:
    norm = Normalizer(method="zscore")
    with pytest.raises(RuntimeError, match="fit on train data"):
        norm.transform(np.ones((10, 1), dtype=np.float32))

    train = np.linspace(-2.0, 2.0, 200, dtype=np.float32)[:, None]
    out = norm.fit_transform(train)
    assert abs(float(np.mean(out))) < 1e-4
