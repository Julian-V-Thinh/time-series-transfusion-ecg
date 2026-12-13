"""ECG single-beat morphology features (R-peak, QRS width) and RR statistics.

These are lightweight approximations for evaluation, not clinical measurements.
Continuous-record R-peak detection lives in ``rpeak_detector`` (Hamilton-Tompkins);
this module works on ONE already-segmented beat (144-540 samples @ 360 Hz).

References: Pan & Tompkins (1985) https://doi.org/10.1109/TBME.1985.325532 ;
Task Force of ESC/NASPE (1996) https://doi.org/10.1161/01.CIR.93.5.1043
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import find_peaks

__all__ = ["detect_single_beat_rpeak", "estimate_beat_qrs_ms", "rr_summary"]

_EPS = 1e-12


def detect_single_beat_rpeak(signal_1d: np.ndarray, fs: float = 360.0) -> tuple[Optional[int], int]:
    """Dominant peak (either polarity) of one beat and the number of significant peaks."""
    x = np.asarray(signal_1d, dtype=np.float64).reshape(-1)
    if x.size == 0 or fs <= 0:
        return None, 0
    c = x - np.median(x)
    scale = float(np.percentile(np.abs(c), 99)) or float(np.std(c))
    if scale <= _EPS:
        return None, 0
    dist, prom = max(1, int(round(0.20 * fs))), max(0.45 * scale, _EPS)
    best, best_amp = np.empty(0, dtype=np.int64), -1.0
    for pol in (1.0, -1.0):
        peaks, _ = find_peaks(pol * c, distance=dist, prominence=prom)
        if peaks.size and float(np.max(np.abs(c[peaks]))) > best_amp:
            best, best_amp = peaks, float(np.max(np.abs(c[peaks])))
    if best.size == 0:
        return None, 0
    return int(best[int(np.argmax(np.abs(c[best])))]), int(best.size)


def estimate_beat_qrs_ms(beat_1d: np.ndarray, peak_idx: int, fs: float = 360.0) -> float:
    """QRS width: duration of the derivative envelope above mid-level around the peak."""
    x = np.asarray(beat_1d, dtype=np.float64).reshape(-1)
    if x.size < 4 or not 0 <= peak_idx < x.size:
        return float("nan")
    half = max(2, int(round(0.12 * fs)))
    lo, hi = max(0, peak_idx - half), min(x.size, peak_idx + half + 1)
    if hi - lo < 3:
        return float("nan")
    d = np.abs(np.diff(x[lo:hi], prepend=x[lo]))
    base, top = float(np.median(d)), float(d.max())
    if top <= base + _EPS:
        return float("nan")
    active = d >= base + 0.5 * (top - base)
    centre = int(np.clip(peak_idx - lo, 0, active.size - 1))
    if not active[centre]:
        return float("nan")
    left = right = centre
    while left > 0 and active[left - 1]:
        left -= 1
    while right + 1 < active.size and active[right + 1]:
        right += 1
    return float((right - left + 1) / fs * 1000.0)


def rr_summary(rr_ms) -> dict[str, float]:
    """Mean/SD/RMSSD/pNN50/HR from RR intervals in ms (NaN when undefined)."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    rr = rr[np.isfinite(rr) & (rr > 0)]
    nan = float("nan")
    out = dict(rr_mean_ms=nan, rr_std_ms=nan, rr_rmssd_ms=nan, pnn50_percent=nan, hr_mean_bpm=nan)
    if rr.size == 0:
        return out
    out["rr_mean_ms"] = float(rr.mean())
    out["hr_mean_bpm"] = float(np.mean(60000.0 / rr))
    if rr.size > 1:
        d = np.diff(rr)
        out["rr_std_ms"] = float(rr.std(ddof=1))
        out["rr_rmssd_ms"] = float(np.sqrt(np.mean(d ** 2)))
        out["pnn50_percent"] = float(np.mean(np.abs(d) > 50.0) * 100.0)
    return out
