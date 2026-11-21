"""Preprocess signals and create training samples (Eq. 1-4, Fig. 3-6 of the paper).

Note (Vietnamese): Tiền xử lý & tạo mẫu huấn luyện (Eq. 1-4, Fig. 3-6 của bài báo).
"""
from __future__ import annotations

from typing import List, Union

import numpy as np
import torch

from configs.augmentation import AugmentationConfigs

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# AUGMENTATION: bin-Beat classification CNN
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

_CFG = AugmentationConfigs()
M = _CFG.length
N_POS = _CFG.pos_sample
N_ALT = 2 * N_POS


# ----------------------------------------------------------------------------
# Eq. (1)-(3): fit signal v(m) to length M, center it, and min-max scale it
# ----------------------------------------------------------------------------
def fit_length(v: np.ndarray, m: int = M) -> np.ndarray:
    """Truncate or interpolate a signal to exactly ``m`` samples.

    Args:
        v: Input signal of arbitrary length.
        m: Target number of samples.

    Returns:
        Float32 array of length ``m``; short inputs are returned unchanged.
    """
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    if len(v) <= m:
        return v
    return np.interp(
        np.linspace(0, len(v) - 1, m), np.arange(len(v)), v
    ).astype(np.float32)


def align(v: np.ndarray, m: int = M) -> np.ndarray:
    """Center a signal in a length-``m`` window using edge padding.

    Args:
        v: Input signal of arbitrary length.
        m: Target number of samples.

    Returns:
        Float32 array of length ``m`` with the signal centered.
    """
    v = fit_length(v, m)
    L = len(v)
    left = int(np.ceil((m - L) / 2))
    right = m - L - left
    return np.pad(v, (left, right), mode="edge").astype(np.float32)


def minmax(w: np.ndarray) -> np.ndarray:
    """Scale a signal to ``[0, 1]`` using its own minimum and maximum.

    Args:
        w: Input signal.

    Returns:
        Float32 array scaled to ``[0, 1]``; constant inputs become all zeros.
    """
    w = np.asarray(w, dtype=np.float32)
    lo, hi = float(w.min()), float(w.max())
    if hi - lo < 1e-8:
        return np.zeros_like(w, dtype=np.float32)
    return ((w - lo) / (hi - lo)).astype(np.float32)


def prepare_segment(
    v: np.ndarray,
    m: int = M,
    return_tensor: bool = False,
    return_array: bool = False,
) -> Union[np.ndarray, "torch.Tensor"]:
    """Apply the alignment and min-max transform ``f^a`` from Eq. 3.

    Args:
        v: Input signal segment.
        m: Target number of samples.
        return_tensor: Return a 1D ``torch.Tensor`` instead of an array; used
            during training.
        return_array: Kept for backward compatibility with callers such as the
            BeatCNN scorer; a 1D ``np.float32`` array is already the default.

    Returns:
        Transformed 1D array, or tensor when ``return_tensor`` is true.
    """
    x = minmax(align(v, m)).astype(np.float32)
    if return_tensor:
        return torch.from_numpy(x)
    return x


# ----------------------------------------------------------------------------
# Fig. 4: 12 positive samples
# ----------------------------------------------------------------------------
SHIFT_PCTS = (0.04, 0.08, 0.12)
TRIM_PCTS = (0.08, 0.16, 0.20, 0.24, 0.30)


def positive_bounds(cpl, cpm, cpr):
    """Build the ``N_POS`` positive windows around a beat (Fig. 4).

    Args:
        cpl: Critical point of the preceding beat.
        cpm: Critical point of the current beat.
        cpr: Critical point of the following beat.

    Returns:
        List of ``(start, end)`` sample bounds for positive samples.
    """
    d1, d2 = cpm - cpl, cpr - cpm
    L, R = 0.5 * d1, 0.6 * d2
    s = L + R
    bl, br = cpm - L, cpm + R
    out = [(bl, br)]
    for p in SHIFT_PCTS:
        out.append((bl - p * s, br - p * s))
        out.append((bl + p * s, br + p * s))
    for p in TRIM_PCTS:
        out.append((cpm - (1 - p) * L, cpm + (1 - p) * R))
    assert len(out) == N_POS
    return out


# ----------------------------------------------------------------------------
# Fig. 5: 12 negative samples
# ----------------------------------------------------------------------------
def negative_bounds(cpl, cpm, cpr):
    """Build the negative windows around a beat (Fig. 5).

    Args:
        cpl: Critical point of the preceding beat.
        cpm: Critical point of the current beat.
        cpr: Critical point of the following beat.

    Returns:
        List of ``(start, end)`` sample bounds for negative samples.
    """
    d1, d2 = cpm - cpl, cpr - cpm
    L, R = 0.5 * d1, 0.6 * d2
    s = L + R
    bl, br = cpm - L, cpm + R
    out = [
        (cpl - 0.05 * d1, cpm + 0.05 * d2),
        (cpl - 0.025 * d1, cpm + 0.025 * d2),
        (cpm - 0.05 * d1, cpr + 0.05 * d2),
        (cpm - 0.025 * d1, cpr + 0.025 * d2),
        (bl, bl + 0.6 * L),
        (bl, bl + 0.8 * L),
        (br - 0.6 * R, br),
        (br - 0.8 * R, br),
        (bl, cpm - 0.1 * d1),
        (cpm + 0.1 * d2, br),
        (bl - 0.5 * s, br - 0.5 * s),
        (bl + 0.5 * s, br + 0.5 * s),
    ]
    assert len(out) == N_ALT - N_POS
    return out


def alternative_bounds(cpl, cpm, cpr):
    """Combine positive and negative window bounds for one beat.

    Args:
        cpl: Critical point of the preceding beat.
        cpm: Critical point of the current beat.
        cpr: Critical point of the following beat.

    Returns:
        List of ``N_ALT`` ``(start, end)`` sample bounds.
    """
    return positive_bounds(cpl, cpm, cpr) + negative_bounds(cpl, cpm, cpr)


def extract_alternative(signal: np.ndarray, start: float, end: float, min_len: int = 8):
    """Extract and prepare an alternative window from a signal.

    Args:
        signal: Full signal to slice.
        start: Requested start sample (clipped at zero).
        end: Requested end sample (clipped at the signal length).
        min_len: Minimum acceptable window length in samples.

    Returns:
        Prepared 1D array, or ``None`` when the window is shorter than
        ``min_len``.
    """
    a = int(round(max(0, start)))
    b = int(round(min(len(signal), end)))
    if b - a < min_len:
        return None
    return prepare_segment(signal[a:b], m=M, return_array=True)
