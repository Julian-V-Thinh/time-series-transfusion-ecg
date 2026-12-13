"""Synthetic multi-regime ECG strip (test fixture, moved out of the pipeline)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

__all__ = ["make_multiregime_synthetic_strip"]


def make_multiregime_synthetic_strip(
    fs: float = 360.0, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """~125 s strip: NSR, tachy, brady, PVC couplets, one 2.2 s pause, one 'Q' beat.

    Returns ``(signal, r_peaks, y_bin, y_aami, keep_mask)``.
    """
    rng = np.random.default_rng(seed)
    plan: List[Tuple[int, int, str]] = []
    plan += [(int(rng.normal(288, 12)), 0, "N") for _ in range(45)]
    plan += [(int(rng.normal(162, 6)), 0, "N") for _ in range(35)]
    plan += [(int(rng.normal(450, 18)), 0, "N") for _ in range(25)]
    for _ in range(10):
        plan += [(int(rng.normal(288, 10)), 0, "N"),
                 (int(rng.normal(148, 8)), 1, "V"),
                 (int(rng.normal(480, 15)), 0, "N")]
    plan += [(792, 0, "N"), (288, 1, "Q")]
    plan += [(int(rng.normal(288, 10)), 0, "N") for _ in range(10)]

    peaks, yb, ya, cur = [], [], [], 400
    for rr, b, a in plan:
        cur += max(rr, 100)
        peaks.append(cur); yb.append(b); ya.append(a)

    sig = rng.normal(0.0, 0.03, size=peaks[-1] + 500).astype(np.float32)
    t = np.arange(-120, 161, dtype=np.float32)
    g = lambda c, w: np.exp(-0.5 * ((t - c) / w) ** 2)
    normal = 0.25 * g(-52, 10) - 0.30 * g(-10, 3.5) + 3.5 * g(0, 4.5) - 0.55 * g(11, 4) + 0.70 * g(75, 18)
    pvc = 2.8 * g(0, 11) - 1.4 * g(22, 11) - 0.85 * g(80, 22)
    for rp, b in zip(peaks, yb):
        sig[rp - 120: rp + 161] += (normal if b == 0 else pvc).astype(np.float32)

    ya = np.asarray(ya)
    return sig, np.asarray(peaks, np.int64), np.asarray(yb, np.int64), ya, ya != "Q"
