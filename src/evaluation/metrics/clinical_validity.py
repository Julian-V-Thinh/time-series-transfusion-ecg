"""Clinical plausibility checks for generated ECG windows."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.signal import find_peaks

from src.data.labeling.seq2seq_data import AAMI_CLASSES
from src.evaluation.metrics.utils import _as_3d, _as_labels


def _cfg_value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a config value from dataclasses, mappings or nested sections."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for section in sections:
            nested = cfg.get(section)
            if isinstance(nested, dict) and key in nested:
                return nested[key]
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    for section in sections:
        nested = getattr(cfg, section, None)
        if nested is not None and hasattr(nested, key):
            return getattr(nested, key)
    return default


def label_distribution(
    labels: np.ndarray,
    classes: Sequence[str] = AAMI_CLASSES,
) -> Dict[str, Any]:
    """Summarize a beat-label distribution and its Shannon entropy.

    Args:
        labels: Integer class indices, one-hot labels, or class-name strings.
        classes: Class names in index order.

    Returns:
        Dict with sample count, counts, fractions, entropy and class names.
    """
    raw = np.asarray(labels)
    if raw.dtype.kind in {"U", "S", "O"}:
        names = [str(value).strip().upper() for value in raw.reshape(-1)]
        valid = [name for name in names if name in classes]
        counts = np.asarray([valid.count(name) for name in classes], dtype=np.int64)
    else:
        indices = _as_labels(raw, "labels")
        counts = np.bincount(indices, minlength=len(classes))[: len(classes)]

    total = int(counts.sum())
    fractions = counts / total if total else np.zeros(len(classes), dtype=np.float64)
    positive = fractions[fractions > 0]
    entropy = float(-np.sum(positive * np.log2(positive)))
    return {
        "n_samples": total,
        "counts": {name: int(count) for name, count in zip(classes, counts)},
        "fractions": {name: float(value) for name, value in zip(classes, fractions)},
        "entropy_bits": entropy,
        "classes": list(classes),
    }


def rr_statistics(
    signals: np.ndarray,
    fs: float = 360.0,
    channel: int = 0,
    min_rr_s: float = 0.3,
    max_rr_s: float = 2.0,
) -> Dict[str, Any]:
    """Estimate R-R interval statistics with a lightweight peak detector.

    The detector uses the squared first derivative of the selected lead and
    SciPy's :func:`find_peaks`.  It is intended as a fast plausibility check,
    not as a clinical-grade R-peak annotation.

    Args:
        signals: ECG windows with shape ``(N, L)`` or ``(N, L, C)``.
        fs: Sampling frequency in Hz.
        channel: Lead index used for peak detection.
        min_rr_s: Shortest physiologically accepted R-R interval.
        max_rr_s: Longest physiologically accepted R-R interval.

    Returns:
        Dict with heart-rate and R-R summary statistics.
    """
    array = _as_3d(signals, "signals")
    if not 0 <= channel < array.shape[2]:
        raise ValueError(
            f"channel={channel} is out of range for {array.shape[2]} leads."
        )
    sample_rate = float(fs)
    if sample_rate <= 0:
        raise ValueError("fs must be positive.")

    all_rr: list[float] = []
    peak_counts: list[int] = []
    min_distance = max(int(round(float(min_rr_s) * sample_rate)), 1)
    for window in array:
        lead = np.asarray(window[:, channel], dtype=np.float64)
        derivative = np.diff(lead, prepend=lead[0])
        energy = derivative**2
        peaks, _ = find_peaks(
            energy,
            distance=min_distance,
            prominence=float(np.max(energy) - np.min(energy)) * 0.05 + 1e-12,
        )
        peak_counts.append(int(len(peaks)))
        if len(peaks) >= 2:
            rr = np.diff(peaks) / sample_rate
            all_rr.extend(
                float(value)
                for value in rr
                if float(min_rr_s) <= float(value) <= float(max_rr_s)
            )

    intervals = np.asarray(all_rr, dtype=np.float64)
    if len(intervals) == 0:
        return {
            "n_intervals": 0,
            "n_windows": int(len(array)),
            "mean_rr_s": None,
            "std_rr_s": None,
            "cv_rr": None,
            "mean_hr_bpm": None,
            "median_hr_bpm": None,
            "mean_peaks_per_window": float(np.mean(peak_counts)),
            "plausible_hr_range": False,
        }

    heart_rates = 60.0 / intervals
    mean_rr = float(intervals.mean())
    std_rr = float(intervals.std())
    return {
        "n_intervals": int(len(intervals)),
        "n_windows": int(len(array)),
        "mean_rr_s": mean_rr,
        "std_rr_s": std_rr,
        "cv_rr": float(std_rr / mean_rr) if mean_rr > 0 else None,
        "mean_hr_bpm": float(heart_rates.mean()),
        "median_hr_bpm": float(np.median(heart_rates)),
        "mean_peaks_per_window": float(np.mean(peak_counts)),
        "plausible_hr_range": bool(
            40.0 <= float(np.median(heart_rates)) <= 180.0
        ),
    }


def clinical_validity(
    real: np.ndarray,
    synthetic: np.ndarray,
    labels: Optional[np.ndarray] = None,
    real_labels: Optional[np.ndarray] = None,
    cfg: Any = None,
    fs: Optional[float] = None,
    classes: Sequence[str] = AAMI_CLASSES,
) -> Dict[str, Any]:
    """Compare clinical statistics of real and synthetic ECG windows.

    Args:
        real: Real windows with shape ``(N, L)`` or ``(N, L, C)``.
        synthetic: Synthetic windows with the same layout.
        labels: Predicted labels for synthetic windows.
        real_labels: Optional labels for real windows.
        cfg: Optional pipeline configuration providing ``fs``.
        fs: Explicit sampling frequency overriding ``cfg``.
        classes: AAMI class names in index order.

    Returns:
        Report with label-distribution distances and R-R statistics.
    """
    sample_rate = float(
        fs if fs is not None else _cfg_value(cfg, "fs", 360.0, "dataset_cfg")
    )
    real_array = _as_3d(real, "real")
    fake_array = _as_3d(synthetic, "synthetic")
    min_rr = float(_cfg_value(cfg, "min_rr_s", 0.3, "windowing_cfg"))
    max_rr = float(_cfg_value(cfg, "max_rr_s", 2.0, "windowing_cfg"))

    result: Dict[str, Any] = {
        "real_rr": rr_statistics(
            real_array, fs=sample_rate, min_rr_s=min_rr, max_rr_s=max_rr
        ),
        "synthetic_rr": rr_statistics(
            fake_array, fs=sample_rate, min_rr_s=min_rr, max_rr_s=max_rr
        ),
    }

    real_rr = result["real_rr"]["mean_hr_bpm"]
    fake_rr = result["synthetic_rr"]["mean_hr_bpm"]
    result["mean_hr_difference_bpm"] = (
        float(abs(real_rr - fake_rr))
        if real_rr is not None and fake_rr is not None
        else None
    )

    if labels is not None:
        fake_dist = label_distribution(labels, classes=classes)
        result["synthetic_labels"] = fake_dist
        if real_labels is not None:
            real_dist = label_distribution(real_labels, classes=classes)
            result["real_labels"] = real_dist
            result["label_tv_distance"] = float(
                0.5
                * sum(
                    abs(real_dist["fractions"][name] - fake_dist["fractions"][name])
                    for name in classes
                )
            )
            result["label_entropy_difference"] = float(
                abs(real_dist["entropy_bits"] - fake_dist["entropy_bits"])
            )
        else:
            result["label_tv_distance"] = None
            result["label_entropy_difference"] = None
    else:
        result["synthetic_labels"] = None
        result["label_tv_distance"] = None
        result["label_entropy_difference"] = None

    return result
