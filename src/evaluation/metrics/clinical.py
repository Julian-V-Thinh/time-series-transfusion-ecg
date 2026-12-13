"""Clinical-validity metrics for synthetic ECG.

Clinical validity checks whether synthetic signals preserve rhythm and
morphology statistics that clinicians rely on: RR intervals, heart rate, QRS
width and signal amplitude.  The metrics compare distributions rather than
individual waveform samples, so they remain meaningful when synthetic windows
are not paired with real windows.

The R-peak detector and QRS-width estimator in this module are deliberately
lightweight approximations.  They are suitable for evaluation and monitoring,
not for clinical decision-making.

References
----------
Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm.
    *IEEE Transactions on Biomedical Engineering*, 32(3), 230-236.
    https://doi.org/10.1109/TBME.1985.325532
Task Force of the ESC and NASPE (1996). Heart rate variability: Standards of
    measurement, physiological interpretation, and clinical use.
    *Circulation*, 93(5), 1043-1065.
    https://doi.org/10.1161/01.CIR.93.5.1043
Thambawita, V. (2024). *ECGEN-Eval*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.stats import ks_2samp

from .base import (
    BaseMetric,
    as_3d,
    as_labels,
    as_pair,
    detect_single_beat_rpeak,
    wasserstein_1d,
)


def _estimate_beat_qrs_ms(beat_1d: np.ndarray, peak_idx: int, fs: float) -> float:
    x = np.asarray(beat_1d, dtype=np.float64).reshape(-1)
    if x.size < 4 or peak_idx < 0 or peak_idx >= x.size:
        return float("nan")
    half_win = max(2, int(round(0.12 * fs)))
    lo = max(0, peak_idx - half_win)
    hi = min(x.size, peak_idx + half_win + 1)
    if hi - lo < 3:
        return float("nan")

    deriv = np.abs(np.diff(x[lo:hi], prepend=x[lo]))
    base = float(np.median(deriv))
    peak_val = float(deriv.max())
    if peak_val <= base + 1e-12:
        return float("nan")

    thresh = base + 0.5 * (peak_val - base)
    active = deriv >= thresh
    center = int(np.clip(peak_idx - lo, 0, active.size - 1))
    if not active[center]:
        return float("nan")

    left = center
    while left > 0 and active[left - 1]:
        left -= 1
    right = center
    while right + 1 < active.size and active[right + 1]:
        right += 1
    return float((right - left + 1) / fs * 1000.0)


class SingleBeatClinicalMetric(BaseMetric):
    """Single-beat clinical metrics: peak validity/alignment, QRS width (+W1), amplitude (+W1)."""

    def __init__(
        self,
        name: str = "clinical_single_beat",
        fs: float = 360.0,
        expected_peak_ratio: float = 0.5,
        channel: int = 0,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.fs = float(fs)
        self.expected_peak_ratio = float(expected_peak_ratio)
        self.channel = int(channel)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def _extract_beat_stats(self, arr_3d: np.ndarray) -> dict[str, np.ndarray]:
        n, length, _ = arr_3d.shape
        expected_idx = int(
            np.clip(round(self.expected_peak_ratio * length), 0, length - 1)
        )

        single_peak_ok = np.zeros(n, dtype=np.float64)
        align_err_ms = np.full(n, np.nan, dtype=np.float64)
        qrs_ms = np.full(n, np.nan, dtype=np.float64)
        amp_std = np.zeros(n, dtype=np.float64)
        amp_range = np.zeros(n, dtype=np.float64)

        for i in range(n):
            beat = arr_3d[i, :, self.channel]
            amp_std[i] = float(np.std(beat))
            amp_range[i] = float(np.ptp(beat))

            dom_peak, n_peaks = detect_single_beat_rpeak(beat, fs=self.fs)
            if dom_peak is not None:
                single_peak_ok[i] = 1.0 if n_peaks == 1 else 0.0
                align_err_ms[i] = float(abs(dom_peak - expected_idx) / self.fs * 1000.0)
                qrs_ms[i] = _estimate_beat_qrs_ms(beat, dom_peak, fs=self.fs)
            else:
                single_peak_ok[i] = 0.0

        return {
            "single_peak_ok": single_peak_ok,
            "align_err_ms": align_err_ms,
            "qrs_ms": qrs_ms,
            "amp_std": amp_std,
            "amp_range": amp_range,
        }

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        labels_real: Optional[Any] = None,
        labels_fake: Optional[Any] = None,
    ) -> dict[str, Any]:
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=self.max_samples, seed=self.seed
        )
        r_stats = self._extract_beat_stats(real_arr)
        f_stats = self._extract_beat_stats(fake_arr)

        peak_validity_pct = float(np.mean(f_stats["single_peak_ok"]) * 100.0)
        real_peak_validity_pct = float(np.mean(r_stats["single_peak_ok"]) * 100.0)
        align_err_mean_ms = (
            float(np.nanmean(f_stats["align_err_ms"]))
            if np.isfinite(f_stats["align_err_ms"]).any()
            else float("nan")
        )

        qrs_fake_mean = (
            float(np.nanmean(f_stats["qrs_ms"]))
            if np.isfinite(f_stats["qrs_ms"]).any()
            else float("nan")
        )
        qrs_real_mean = (
            float(np.nanmean(r_stats["qrs_ms"]))
            if np.isfinite(r_stats["qrs_ms"]).any()
            else float("nan")
        )
        qrs_w1 = wasserstein_1d(r_stats["qrs_ms"], f_stats["qrs_ms"])

        amp_std_fake = float(np.mean(f_stats["amp_std"]))
        amp_std_real = float(np.mean(r_stats["amp_std"]))
        amp_std_w1 = wasserstein_1d(r_stats["amp_std"], f_stats["amp_std"])

        amp_range_fake = float(np.mean(f_stats["amp_range"]))
        amp_range_real = float(np.mean(r_stats["amp_range"]))
        amp_range_w1 = wasserstein_1d(r_stats["amp_range"], f_stats["amp_range"])

        out: dict[str, Any] = {
            "single_peak_validity_rate_pct": peak_validity_pct,
            "real_single_peak_validity_rate_pct": real_peak_validity_pct,
            "rpeak_alignment_error_ms": align_err_mean_ms,
            "qrs_width_ms": qrs_fake_mean,
            "real_qrs_width_ms": qrs_real_mean,
            "qrs_width_w1": qrs_w1,
            "amplitude_std": amp_std_fake,
            "real_amplitude_std": amp_std_real,
            "amplitude_std_w1": amp_std_w1,
            "amplitude_range": amp_range_fake,
            "real_amplitude_range": amp_range_real,
            "amplitude_range_w1": amp_range_w1,
        }

        if labels_real is not None and labels_fake is not None:
            yr = as_labels(labels_real, "labels_real")
            yf = as_labels(labels_fake, "labels_fake")
            if len(yr) == len(as_3d(real, "real")) and len(yf) == len(
                as_3d(fake, "fake")
            ):
                # Align subsampled indices if subsampled
                r_full = as_3d(real, "real")
                f_full = as_3d(fake, "fake")
                rng = np.random.default_rng(self.seed)
                r_idx = (
                    np.arange(len(r_full))
                    if len(r_full) <= self.max_samples
                    else rng.permutation(len(r_full))[: self.max_samples]
                )
                f_idx = (
                    np.arange(len(f_full))
                    if len(f_full) <= self.max_samples
                    else rng.permutation(len(f_full))[: self.max_samples]
                )
                yr_sub = yr[r_idx]
                yf_sub = yf[f_idx]

                class_qrs: dict[str, float] = {}
                for cls in sorted(set(yr_sub.tolist()) | set(yf_sub.tolist())):
                    qr = r_stats["qrs_ms"][yr_sub == cls]
                    qf = f_stats["qrs_ms"][yf_sub == cls]
                    class_qrs[f"class_{cls}_qrs_ms"] = (
                        float(np.nanmean(qf)) if np.isfinite(qf).any() else float("nan")
                    )
                    class_qrs[f"class_{cls}_qrs_w1"] = wasserstein_1d(qr, qf)
                out["class_wise_qrs"] = class_qrs

        return out
