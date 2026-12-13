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
    """QRS width (ms): span of rising and falling derivative flanks around ``peak_idx``.

    Unlike a naive check requiring ``active[peak_idx] == True`` (which fails at
    the zero-derivative R-peak apex or flat-topped peaks), this bridges the apex
    between the rising QR slope and falling RS slope within ``±15 ms`` of
    ``peak_idx`` and expands outward across both contiguous active flanks.
    """
    x = np.asarray(beat_1d, dtype=np.float64).reshape(-1)
    if x.size < 4 or fs <= 0 or not 0 <= int(peak_idx) < x.size:
        return float("nan")

    peak_idx = int(peak_idx)
    half = max(2, int(round(0.12 * fs)))
    lo, hi = max(0, peak_idx - half), min(x.size, peak_idx + half + 1)
    seg = x[lo:hi]
    if seg.size < 3:
        return float("nan")

    # Symmetric local slope magnitude captures both rising and falling QRS flanks.
    d_fwd = np.abs(np.diff(seg, prepend=seg[0]))
    d_bwd = np.abs(np.diff(seg, append=seg[-1]))
    slope = np.maximum(d_fwd, d_bwd)

    base = float(np.median(slope))
    top = float(np.max(slope))
    if top <= base + _EPS:
        return float("nan")

    active = slope >= base + 0.5 * (top - base)
    centre = int(np.clip(peak_idx - lo, 0, active.size - 1))
    apex_tol = max(2, int(round(0.018 * fs)))  # ~18 ms bridge across R-peak apex

    # Find left flank anchor at or just before centre
    left_seed: Optional[int] = None
    for k in range(centre, max(-1, centre - apex_tol - 1), -1):
        if active[k]:
            left_seed = k
            break

    # Find right flank anchor at or just after centre
    right_seed: Optional[int] = None
    for k in range(centre, min(active.size, centre + apex_tol + 1)):
        if active[k]:
            right_seed = k
            break

    if left_seed is None and right_seed is None:
        return float("nan")

    left = left_seed if left_seed is not None else right_seed
    right = right_seed if right_seed is not None else left_seed
    assert left is not None and right is not None

    # Allow 1-sample micro-gaps inside QRS notch/slur, stop on baseline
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
    out = dict(
        rr_mean_ms=nan,
        rr_std_ms=nan,
        rr_rmssd_ms=nan,
        pnn50_percent=nan,
        hr_mean_bpm=nan,
    )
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
