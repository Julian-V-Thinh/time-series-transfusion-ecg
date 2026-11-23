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
