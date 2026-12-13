"""Clinical validity: rhythm / morphology statistics clinicians rely on.

Works on RAW variable-length beats (never padded or resampled): resampling would
distort QRS width and R-peak position. Distribution-level comparison only.
Feature extraction lives in ``src.data.features.beat_morphology``.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.data.features.beat_morphology import detect_single_beat_rpeak, estimate_beat_qrs_ms, rr_summary

from . import register_metric
from .arrays import as_labels, sample_beats_pair
from .base import BaseMetric
from .distances import wasserstein_1d

__all__ = ["BeatMorphologyClinical", "RRDistributionClinical"]


def _nanmean(a: np.ndarray) -> float:
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


@register_metric("clinical_morphology_singlebeat")
class BeatMorphologyClinical(BaseMetric):
    """Single-beat checks: one-peak validity, R-peak position (as fraction of beat length),
    QRS width and amplitude, each with a Wasserstein-1 distance to the real distribution.

    ``expected_peak_ratio`` (optional) additionally reports the absolute alignment error in ms
    relative to a fixed target (e.g. 0.42 for the guarded adaptive windower)."""

    def __init__(self, name=None, *, fs=360.0, channel=0, expected_peak_ratio: Optional[float] = None,
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.fs, self.channel = float(fs), int(channel)
        self.expected_peak_ratio = expected_peak_ratio

    def _stats(self, beats: list[np.ndarray]) -> dict[str, np.ndarray]:
        n = len(beats)
        out = {k: np.full(n, np.nan) for k in ("ratio", "qrs_ms", "align_ms")}
        out.update(single=np.zeros(n), amp_std=np.zeros(n), amp_range=np.zeros(n))
        for i, b in enumerate(beats):
            x = b[:, self.channel]
            out["amp_std"][i], out["amp_range"][i] = float(np.std(x)), float(np.ptp(x))
            peak, n_peaks = detect_single_beat_rpeak(x, self.fs)
            if peak is None:
                continue
            out["single"][i] = 1.0 if n_peaks == 1 else 0.0
            out["ratio"][i] = peak / len(x)
            out["qrs_ms"][i] = estimate_beat_qrs_ms(x, peak, self.fs)
            if self.expected_peak_ratio is not None:
                tgt = int(np.clip(round(self.expected_peak_ratio * len(x)), 0, len(x) - 1))
                out["align_ms"][i] = abs(peak - tgt) / self.fs * 1000.0
        return out

    def compute(self, real: Any, fake: Any, *, labels_real: Optional[Any] = None,
                labels_fake: Optional[Any] = None) -> dict[str, Any]:
        rb, fb, ri, fi = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        r, f = self._stats(rb), self._stats(fb)
        out: dict[str, Any] = {
            "single_peak_validity_rate_pct": float(f["single"].mean() * 100),
            "real_single_peak_validity_rate_pct": float(r["single"].mean() * 100),
            "rpeak_ratio_mean": _nanmean(f["ratio"]), "real_rpeak_ratio_mean": _nanmean(r["ratio"]),
            "rpeak_ratio_w1": wasserstein_1d(r["ratio"], f["ratio"]),
            "qrs_width_ms": _nanmean(f["qrs_ms"]), "real_qrs_width_ms": _nanmean(r["qrs_ms"]),
            "qrs_width_w1": wasserstein_1d(r["qrs_ms"], f["qrs_ms"]),
            "amplitude_std": float(f["amp_std"].mean()), "real_amplitude_std": float(r["amp_std"].mean()),
            "amplitude_std_w1": wasserstein_1d(r["amp_std"], f["amp_std"]),
            "amplitude_range": float(f["amp_range"].mean()), "real_amplitude_range": float(r["amp_range"].mean()),
            "amplitude_range_w1": wasserstein_1d(r["amp_range"], f["amp_range"]),
            "mean_beat_length": float(np.mean([len(b) for b in fb])),
            "real_mean_beat_length": float(np.mean([len(b) for b in rb])),
        }
        if self.expected_peak_ratio is not None:
            out["rpeak_alignment_error_ms"] = _nanmean(f["align_ms"])
        if labels_real is not None and labels_fake is not None:
            yr, yf = as_labels(labels_real, "labels_real")[ri], as_labels(labels_fake, "labels_fake")[fi]
            cls: dict[str, float] = {}
            for c in sorted(set(yr.tolist()) | set(yf.tolist())):
                qr, qf = r["qrs_ms"][yr == c], f["qrs_ms"][yf == c]
                cls[f"class_{c}_qrs_ms"] = _nanmean(qf)
                cls[f"class_{c}_qrs_w1"] = wasserstein_1d(qr, qf)
            out["class_wise_qrs"] = cls
        return out


@register_metric("clinical_rr_distribution")
class RRDistributionClinical(BaseMetric):
    """HRV-style summary of real vs synthetic RR intervals (ms) and their W1 distance."""

    def __init__(self, name=None):
        super().__init__(name, max_samples=None)

    def compute(self, real_rr_ms: Any, fake_rr_ms: Any) -> dict[str, float]:
        out = {f"real_{k}": v for k, v in rr_summary(real_rr_ms).items()}
        out.update({f"fake_{k}": v for k, v in rr_summary(fake_rr_ms).items()})
        out["rr_w1_ms"] = wasserstein_1d(real_rr_ms, fake_rr_ms)
        return out
