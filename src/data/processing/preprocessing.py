from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class RecordNormStats:
    mean: float
    std: float
    method: Literal["zscore", "robust_zscore"]


@dataclass(frozen=True)
class PreprocessConfig:
    lowcut: float = 0.5
    highcut: float = 40.0
    fs: float = 360.0
    order: int = 2
    norm_method: Literal["zscore", "robust_zscore"] = "robust_zscore"
    eps: float = 1e-8
    clip_sigma: float | None = None


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to a multi-lead signal.

    Args:
        signal: Input signal with shape ``(T, leads)``; axis 0 is time.
        lowcut: Lower cutoff frequency in Hz.
        highcut: Upper cutoff frequency in Hz.
        fs: Sampling frequency in Hz.
        order: Filter order.

    Returns:
        Filtered signal with the same shape as ``signal``.

    Raises:
        ValueError: If the cutoffs do not satisfy ``0 < lowcut < highcut < fs / 2``.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]

    nyquist = fs / 2.0
    if not (0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Expected 0 < lowcut < highcut < fs/2, got "
            f"lowcut={lowcut}, highcut={highcut}, fs={fs}"
        )

    sos = butter(order, [lowcut, highcut], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, arr, axis=0)


def normalize(
    signal: np.ndarray,
    method: Literal["zscore", "robust_zscore"],
    eps: float,
    clip_sigma: float | None,
) -> tuple[np.ndarray, RecordNormStats]:
    """Normalize a signal per-record and return normalization stats.

    Normalization is computed on the provided signal values as a whole record.
    The returned stats allow deterministic inverse transform.
    """
    x = np.asarray(signal, dtype=np.float32)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Input signal is empty or contains NaN/Inf.")

    if method == "zscore":
        center = float(np.mean(x))
        scale = float(np.std(x))
    elif method == "robust_zscore":
        # WP1 contract: (x - median) / (IQR + eps), computed per record.
        center = float(np.median(x))
        q75, q25 = np.percentile(x, [75.0, 25.0])
        scale = float(q75 - q25)
        if scale < eps:
            # Degenerate IQR (e.g. a flat/quantised record): fall back to std so
            # the transform remains invertible instead of dividing by ~eps.
            scale = float(np.std(x))
    else:
        raise ValueError(f"Unsupported normalization method: {method}")

    if not np.isfinite(scale) or scale < eps:
        scale = 1.0

    norm_x = (x - center) / (scale + eps)
    if clip_sigma is not None:
        limit = abs(float(clip_sigma))
        norm_x = np.clip(norm_x, -limit, limit)

    stats = RecordNormStats(mean=center, std=float(scale + eps), method=method)
    return norm_x.astype(np.float32), stats


def denormalize_record(norm_signal: np.ndarray, stats: RecordNormStats) -> np.ndarray:
    """Inverse per-record normalization using stored stats."""
    return (np.asarray(norm_signal, dtype=np.float32) * stats.std + stats.mean).astype(np.float32)


def preprocess_record(signal: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, RecordNormStats]:
    """Bandpass-filter and normalize one record.

    The record is processed independently to avoid cross-record leakage.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]

    filtered = bandpass_filter(
        signal=arr,
        lowcut=cfg.lowcut,
        highcut=cfg.highcut,
        fs=cfg.fs,
        order=cfg.order,
    )
    normalized, stats = normalize(
        signal=filtered,
        method=cfg.norm_method,
        eps=cfg.eps,
        clip_sigma=cfg.clip_sigma,
    )
    return normalized.astype(np.float32), stats


@dataclass(frozen=True)
class RecordPreprocessResult:
    """Preprocessing outputs plus an auditable metadata payload."""

    raw: np.ndarray
    filtered: np.ndarray
    normalized: np.ndarray
    stats: RecordNormStats
    metadata: dict[str, object]

    def denormalize(self) -> np.ndarray:
        """Recover the filtered signal from the normalized one."""
        return denormalize_record(self.normalized, self.stats)


def filter_metadata(cfg: PreprocessConfig, shape: tuple[int, ...]) -> dict[str, object]:
    """Describe the bandpass filter applied to a record."""
    return {
        "type": "butterworth_bandpass",
        "zero_phase": True,
        "implementation": "scipy.signal.sosfiltfilt",
        "lowcut_hz": float(cfg.lowcut),
        "highcut_hz": float(cfg.highcut),
        "order": int(cfg.order),
        "fs_hz": float(cfg.fs),
        "input_shape": list(shape),
    }


def normalization_metadata(stats: RecordNormStats, cfg: PreprocessConfig) -> dict[str, object]:
    """Describe the normalization so downstream users can invert it."""
    return {
        "method": stats.method,
        "center": float(stats.mean),
        "scale": float(stats.std),
        "eps": float(cfg.eps),
        "clip_sigma": cfg.clip_sigma,
        # For robust z-score ``center`` is the median and ``scale`` is IQR.
        "formula": (
            "(x - median) / (IQR + eps)"
            if stats.method == "robust_zscore"
            else "(x - mean) / (std + eps)"
        ),
        "inverse": "x = normalized * scale + center",
    }


def preprocess_record_traced(
    signal: np.ndarray,
    cfg: PreprocessConfig,
    *,
    record_id: str | None = None,
    lead: int = 0,
    lead_name: str | None = None,
    raw_dtype: str | None = None,
) -> RecordPreprocessResult:
    """Preprocess one record and return the intermediate signals + trace metadata.

    Everything needed to audit or invert the transform is retained: the filtered
    signal, the normalized signal, normalization stats and filter parameters.
    """
    arr = np.asarray(signal)
    if arr.ndim == 1:
        arr = arr[:, None]
    raw_shape = tuple(int(v) for v in arr.shape)

    filtered = bandpass_filter(
        signal=arr,
        lowcut=cfg.lowcut,
        highcut=cfg.highcut,
        fs=cfg.fs,
        order=cfg.order,
    ).astype(np.float32)
    normalized, stats = normalize(
        signal=filtered,
        method=cfg.norm_method,
        eps=cfg.eps,
        clip_sigma=cfg.clip_sigma,
    )

    meta: dict[str, object] = {
        "record_id": record_id,
        "lead": int(lead),
        "lead_name": lead_name,
        "n_samples": int(raw_shape[0]),
        "n_leads": int(raw_shape[1]) if len(raw_shape) > 1 else 1,
        "raw_dtype": raw_dtype or str(arr.dtype),
        "raw": {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        },
        "filter": filter_metadata(cfg, raw_shape),
        "normalization": normalization_metadata(stats, cfg),
        "filtered": {
            "min": float(np.min(filtered)),
            "max": float(np.max(filtered)),
            "mean": float(np.mean(filtered)),
            "std": float(np.std(filtered)),
        },
        "normalized": {
            "min": float(np.min(normalized)),
            "max": float(np.max(normalized)),
            "mean": float(np.mean(normalized)),
            "std": float(np.std(normalized)),
        },
    }
    return RecordPreprocessResult(
        raw=arr.astype(np.float32),
        filtered=filtered,
        normalized=normalized,
        stats=stats,
        metadata=meta,
    )


class Normalizer:
    """Train-only normalization helper.

    Fits global statistics on TRAIN data only, then transforms val/test using
    the frozen train statistics. This prevents cross-split leakage.

    TODO(stage-2): support per-lead stats and persistence/versioning.
    """

    def __init__(self, method: Literal["zscore", "robust_zscore"] = "robust_zscore", eps: float = 1e-8):
        self.method = method
        self.eps = eps
        self.stats: RecordNormStats | None = None

    def fit(self, signal: np.ndarray) -> "Normalizer":
        x = np.asarray(signal, dtype=np.float32)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("Train signal is empty or contains NaN/Inf.")
        if self.method == "zscore":
            center = float(np.mean(x))
            scale = float(np.std(x))
        elif self.method == "robust_zscore":
            center = float(np.median(x))
            q75, q25 = np.percentile(x, [75.0, 25.0])
            scale = float(q75 - q25)  # (x - median) / (IQR + eps)
            if scale < self.eps:
                scale = float(np.std(x))
        else:
            raise ValueError(f"Unsupported normalization method: {self.method}")
        if not np.isfinite(scale) or scale < self.eps:
            scale = 1.0
        self.stats = RecordNormStats(mean=center, std=float(scale + self.eps), method=self.method)
        return self

    def transform(self, signal: np.ndarray, clip_sigma: float | None = None) -> np.ndarray:
        if self.stats is None:
            raise RuntimeError("Normalizer must be fit on train data before transform().")
        x = np.asarray(signal, dtype=np.float32)
        out = (x - self.stats.mean) / self.stats.std
        if clip_sigma is not None:
            limit = abs(float(clip_sigma))
            out = np.clip(out, -limit, limit)
        return out.astype(np.float32)

    def fit_transform(self, signal: np.ndarray, clip_sigma: float | None = None) -> np.ndarray:
        return self.fit(signal).transform(signal, clip_sigma=clip_sigma)
