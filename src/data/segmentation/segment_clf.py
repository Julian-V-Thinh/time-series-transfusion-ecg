"""Compatibility wrapper for segment normalization used by BeatCNN/CF (f^a)."""

from __future__ import annotations

from typing import List, Union

import numpy as np
import torch

from configs.augmentation import AugmentationConfigs
from configs.preprocessing import BandpassFilterConfig
from data.preprocessing.processing import preprocess_record

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# AUGMENTATION: bin-Beat classification CNN
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

__all__ = ["M", "prepare_segment"]
_CFG_AUG = AugmentationConfigs()
M = _CFG_AUG.length
N_POS = _CFG_AUG.pos_sample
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
