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

"""Tiền xử lý & tạo mẫu huấn luyện (Eq. 1-4, Fig. 3-6 của bài báo)."""


# ----------------------------------------------------------------------------
# Eq. (1)-(3): đưa đoạn tín hiệu v(m) về độ dài M, căn giữa, chuẩn hoá min-max
# ----------------------------------------------------------------------------
def fit_length(v: np.ndarray, m: int = M) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    if len(v) <= m:
        return v
    return np.interp(
        np.linspace(0, len(v) - 1, m), np.arange(len(v)), v
    ).astype(np.float32)


def align(v: np.ndarray, m: int = M) -> np.ndarray:
    v = fit_length(v, m)
    L = len(v)
    left = int(np.ceil((m - L) / 2))
    right = m - L - left
    return np.pad(v, (left, right), mode="edge").astype(np.float32)


def minmax(w: np.ndarray) -> np.ndarray:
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
    """f^a(): align + min-max -> x_{i,j} (Eq. 3).

    - mặc định/training: có thể trả tensor 1D nếu `return_tensor=True`
    - BeatCNN scorer/adaptive windowing: dùng `return_array=True` (1D np.float32)
    """
    x = minmax(align(v, m)).astype(np.float32)
    if return_tensor:
        return torch.from_numpy(x)
    return x


# ----------------------------------------------------------------------------
# Fig. 4: 12 mẫu dương
# ----------------------------------------------------------------------------
SHIFT_PCTS = (0.04, 0.08, 0.12)
TRIM_PCTS = (0.08, 0.16, 0.20, 0.24, 0.30)


def positive_bounds(cpl, cpm, cpr):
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
# Fig. 5: 12 mẫu âm
# ----------------------------------------------------------------------------
def negative_bounds(cpl, cpm, cpr):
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
    return positive_bounds(cpl, cpm, cpr) + negative_bounds(cpl, cpm, cpr)


def extract_alternative(signal: np.ndarray, start: float, end: float, min_len: int = 8):
    a = int(round(max(0, start)))
    b = int(round(min(len(signal), end)))
    if b - a < min_len:
        return None
    return prepare_segment(signal[a:b], m=M, return_array=True)
