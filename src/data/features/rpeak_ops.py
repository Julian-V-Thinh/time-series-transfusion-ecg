"""R-peak level operations shared by fixed and adaptive windowing."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

__all__ = ["DEFAULT_REFINE_HALF", "refine_rpeaks_argmax_median", "sanitize_rpeaks", "rr_context"]

DEFAULT_REFINE_HALF = 18  # +/-50 ms at 360 Hz


def refine_rpeaks_argmax_median(
    signal: np.ndarray, peaks: Sequence[int], half_window: int = DEFAULT_REFINE_HALF
) -> np.ndarray:
    """Snap each anchor to ``argmax |x - median(x)|`` within +/- ``half_window``.

    Returns an array of the SAME length/order as ``peaks`` (no de-duplication,
    so label alignment is preserved). Anchors outside the signal are unchanged;
    use :func:`sanitize_rpeaks` afterwards.
    """
    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    anchors = np.asarray(peaks, dtype=np.int64).reshape(-1)
    out = anchors.copy()
    if x.size == 0 or anchors.size == 0:
        return out
    dev = np.abs(x - float(np.median(x)))
    for k, p in enumerate(anchors):
        lo, hi = max(0, int(p) - half_window), min(x.size, int(p) + half_window + 1)
        if hi > lo:
            out[k] = lo + int(np.argmax(dev[lo:hi]))
    return out


def sanitize_rpeaks(peaks: Sequence[int], n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Round, drop out-of-range, sort, de-duplicate.

    Returns ``(clean_peaks, origin)`` where ``origin[k]`` is the index in the
    ORIGINAL ``peaks`` array of ``clean_peaks[k]`` (first occurrence wins).
    """
    raw = np.rint(np.asarray(peaks, dtype=np.float64)).astype(np.int64).reshape(-1)
    idx = np.flatnonzero((raw >= 0) & (raw < int(n_samples)))
    uniq, first = np.unique(raw[idx], return_index=True)
    return uniq, idx[first]


def rr_context(rpeaks: np.ndarray, r_idx: int, tolerance: int = 36) -> Tuple[int, int]:
    """Return ``(rr_pre, rr_post)`` around the peak nearest ``r_idx`` (-1 if absent)."""
    peaks = np.asarray(rpeaks, dtype=np.int64).reshape(-1)
    if peaks.size == 0 or r_idx < 0:
        return -1, -1
    pos = int(np.argmin(np.abs(peaks - int(r_idx))))
    if abs(int(peaks[pos]) - int(r_idx)) > int(tolerance):
        return -1, -1
    rr_pre = int(peaks[pos] - peaks[pos - 1]) if pos > 0 else -1
    rr_post = int(peaks[pos + 1] - peaks[pos]) if pos + 1 < peaks.size else -1
    return rr_pre, rr_post
