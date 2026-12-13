"""MIT-BIH beat annotations -> per-beat labels (WP1 strict contract)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from configs import aami_strict_label, binary_label

__all__ = ["load_atr_annotations", "nearest_annotation_label"]


def load_atr_annotations(
    raw_dir: str | Path, record_id: str, extension: str = "atr"
) -> Tuple[np.ndarray, List[str]]:
    """Read annotation sample indices and symbols for one record."""
    import wfdb

    ann = wfdb.rdann(str(Path(raw_dir) / str(record_id)), extension)
    return np.asarray(ann.sample, dtype=np.int64), [str(s) for s in ann.symbol]


def nearest_annotation_label(
    samples: np.ndarray, symbols: List[str], r_idx: int, tolerance: int
) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(y_aami, y_bin)`` of the annotation nearest ``r_idx``.

    Q / paced / non-beat symbols map to ``None`` (strict WP1 contract); also
    ``(None, None)`` when no annotation lies within ``tolerance``.
    """
    if samples.size == 0 or r_idx < 0:
        return None, None
    pos = int(np.searchsorted(samples, int(r_idx)))
    cand = [k for k in (pos, pos - 1) if 0 <= k < samples.size]
    best = min(cand, key=lambda k: abs(int(samples[k]) - int(r_idx)))
    if abs(int(samples[best]) - int(r_idx)) > int(tolerance):
        return None, None
    symbol = symbols[best]
    return aami_strict_label(symbol), binary_label(symbol)
