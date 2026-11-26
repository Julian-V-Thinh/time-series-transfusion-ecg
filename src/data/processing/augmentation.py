"""Preprocess signals and create training samples (Eq. 1-4, Fig. 3-6 of the paper).

The helpers here are used by the BeatCNN classifier: every beat triplet yields
``N_POS`` positive windows around the current R peak and ``N_ALT - N_POS``
negative windows elsewhere in the two surrounding R-R intervals.

Note (Vietnamese): Tiền xử lý & tạo mẫu huấn luyện (Eq. 1-4, Fig. 3-6 của bài báo).
"""

from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np
import torch

from configs.model import augmentation_settings

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# AUGMENTATION: binary Beat classification CNN
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# The dataclass lives inside a cached factory in configs.model; this module
# only consumes the resulting settings. Vietnamese: config nằm ở configs.model.
_CFG = augmentation_settings()
M = int(_CFG.length)
N_POS = int(_CFG.n_pos)
N_ALT = 2 * N_POS


def prepare_segment(
    segment: Sequence[float] | np.ndarray,
    m: int = M,
    return_array: bool = True,
) -> Union[np.ndarray, torch.Tensor]:
    """Min-max normalize a beat window and resample it to ``m`` points.

    The CNN contract is a length-512 waveform in ``[0, 1]``. Linear
    interpolation preserves the QRS location while adapting variable-length
    R-R windows (including those produced by adaptive segmentation).

    Args:
        segment: One-dimensional signal window.
        m: Output length.
        return_array: Return a NumPy array when true, otherwise a tensor.

    Returns:
        Float32 window with shape ``(m,)``.
    """
    x = np.asarray(segment, dtype=np.float32).reshape(-1)
    if m <= 0:
        raise ValueError("m must be positive")
    if x.size == 0:
        prepared = np.zeros((m,), dtype=np.float32)
    else:
        low = float(np.min(x))
        high = float(np.max(x))
        if high - low < 1e-8:
            scaled = np.zeros_like(x, dtype=np.float32)
        else:
            scaled = ((x - low) / (high - low)).astype(np.float32)
        if x.size == m:
            prepared = np.ascontiguousarray(scaled, dtype=np.float32)
        else:
            source = np.arange(x.size, dtype=np.float64)
            target = np.linspace(0.0, x.size - 1, m, dtype=np.float64)
            prepared = np.interp(target, source, scaled).astype(np.float32)
    return prepared if return_array else torch.from_numpy(prepared)


# ----------------------------------------------------------------------------
# Fig. 4: 12 positive samples
# ----------------------------------------------------------------------------
def positive_bounds(cpl, cpm, cpr) -> List[tuple[float, float]]:
    """Build positive windows centred around the current beat (Fig. 4).

    Args:
        cpl: Critical point of the preceding beat.
        cpm: Critical point of the current beat.
        cpr: Critical point of the following beat.

    Returns:
        List of ``N_POS`` ``(start, end)`` sample bounds.
    """
    d1, d2 = cpm - cpl, cpr - cpm
    out = [
        (cpm - 0.05 * d1, cpm + 0.05 * d2),
        (cpm - 0.10 * d1, cpm + 0.10 * d2),
        (cpm - 0.15 * d1, cpm + 0.15 * d2),
        (cpm - 0.20 * d1, cpm + 0.20 * d2),
        (cpm - 0.25 * d1, cpm + 0.25 * d2),
        (cpm - 0.30 * d1, cpm + 0.30 * d2),
        (cpm - 0.05 * d1, cpm + 0.15 * d2),
        (cpm - 0.15 * d1, cpm + 0.05 * d2),
        (cpm - 0.10 * d1, cpm + 0.20 * d2),
        (cpm - 0.20 * d1, cpm + 0.10 * d2),
        (cpl + 0.80 * d1, cpm + 0.05 * d2),
        (cpm - 0.05 * d1, cpr - 0.80 * d2),
    ]
    assert len(out) == N_POS
    return out


# ----------------------------------------------------------------------------
# Fig. 5: 12 negative samples
# ----------------------------------------------------------------------------
def negative_bounds(cpl, cpm, cpr) -> List[tuple[float, float]]:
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


def alternative_bounds(cpl, cpm, cpr) -> List[tuple[float, float]]:
    """Combine positive and negative window bounds for one beat.

    Args:
        cpl: Critical point of the preceding beat.
        cpm: Critical point of the current beat.
        cpr: Critical point of the following beat.

    Returns:
        List of ``N_ALT`` ``(start, end)`` sample bounds.
    """
    return positive_bounds(cpl, cpm, cpr) + negative_bounds(cpl, cpm, cpr)


def extract_alternative(
    signal: np.ndarray,
    start: float,
    end: float,
    min_len: int = 8,
) -> np.ndarray | None:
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


__all__ = [
    "M",
    "N_POS",
    "N_ALT",
    "alternative_bounds",
    "extract_alternative",
    "negative_bounds",
    "positive_bounds",
    "prepare_segment",
]
