"""MIT-BIH beat annotations -> per-beat labels (WP1 strict contract)."""
from __future__ import annotations

from pathlib import Path
from typing import AbstractSet, List, Optional, Sequence, Tuple

import numpy as np

from configs import aami_strict_label, binary_label

try:
    from configs import BEAT_SYMBOLS
except ImportError:
    from configs import beat_symbols as BEAT_SYMBOLS

__all__ = [
    "load_atr_annotations",
    "filter_beat_annotations",
    "nearest_annotation_label",
]


def load_atr_annotations(
    raw_dir: str | Path,
    record_id: str,
    extension: str = "atr",
) -> Tuple[np.ndarray, List[str]]:
    """Read annotation sample indices and symbols for one record.

    Supports both standard PhysioNet WFDB ``.atr`` files and offline ``.npz``
    records (containing ``ann_sample`` and ``ann_symbol``) for unit/smoke tests.
    """
    root = Path(raw_dir)
    rec_base = root / str(record_id)
    ext_path = root / f"{record_id}.{extension}"
    npz_path = root / f"{record_id}.npz"

    if not ext_path.exists() and npz_path.exists():
        with np.load(npz_path, allow_pickle=True) as z:
            samples = np.asarray(z["ann_sample"], dtype=np.int64).reshape(-1)
            symbols = [str(s) for s in z["ann_symbol"].tolist()]
        return samples, symbols

    try:
        import wfdb
    except ImportError as exc:
        raise ImportError(
            "The 'wfdb' package is required to read MIT-BIH .atr annotation files. "
            "Install it with: pip install wfdb"
        ) from exc

    ann = wfdb.rdann(str(rec_base), extension)
    return np.asarray(ann.sample, dtype=np.int64), [str(s) for s in ann.symbol]


def filter_beat_annotations(
    samples: np.ndarray,
    symbols: Sequence[str],
    *,
    allowed_beat_symbols: AbstractSet[str] = BEAT_SYMBOLS,
) -> Tuple[np.ndarray, List[str]]:
    """Keep only beat annotations (dropping rhythm/noise/non-beat markers like '+', '~', '|').

    Preserves Q/paced beat symbols ('Q', '/', 'f') so that they are recognized as
    actual beats (and thus map to ``None`` under strict AAMI EC57 rather than
    incorrectly inheriting a neighboring beat's label).
    """
    arr = np.asarray(samples, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64), []
    keep_idx = [i for i, sym in enumerate(symbols) if str(sym) in allowed_beat_symbols]
    if not keep_idx:
        return np.empty(0, dtype=np.int64), []
    filtered_samples = arr[keep_idx]
    filtered_symbols = [str(symbols[i]) for i in keep_idx]
    # Ensure sorted ascending order for binary search
    if filtered_samples.size > 1 and np.any(np.diff(filtered_samples) < 0):
        order = np.argsort(filtered_samples, kind="stable")
        filtered_samples = filtered_samples[order]
        filtered_symbols = [filtered_symbols[int(i)] for i in order]
    return filtered_samples, filtered_symbols


def nearest_annotation_label(
    samples: np.ndarray,
    symbols: Sequence[str],
    r_idx: int,
    tolerance: int,
    *,
    beat_only: bool = True,
) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(y_aami, y_bin)`` of the beat annotation nearest ``r_idx``.

    Non-beat annotations (such as rhythm change '+' or signal-quality '~') at or
    near the same sample are ignored when ``beat_only=True`` so they never shadow
    a co-located beat annotation. All annotations within ``[r_idx - tolerance,
    r_idx + tolerance]`` are inspected; exact distance ties prefer valid AAMI
    classes deterministically.

    Q / paced / non-beat symbols map to ``None`` (strict WP1 contract); also
    returns ``(None, None)`` when no beat annotation lies within ``tolerance``.
    """
    arr = np.asarray(samples, dtype=np.int64).reshape(-1)
    if arr.size == 0 or int(r_idx) < 0 or int(tolerance) < 0:
        return None, None

    target = int(r_idx)
    tol = int(tolerance)

    # Search full window [target - tol, target + tol] directly (handles co-located markers)
    if arr.size > 1 and np.any(np.diff(arr) < 0):
        order = np.argsort(arr, kind="stable")
        arr = arr[order]
        syms = [str(symbols[int(i)]) for i in order]
    else:
        syms = [str(s) for s in symbols]

    lo = int(np.searchsorted(arr, target - tol, side="left"))
    hi = int(np.searchsorted(arr, target + tol, side="right"))
    if lo >= hi:
        return None, None

    candidates: List[Tuple[int, int, str]] = []
    for k in range(lo, hi):
        sym = syms[k]
        if beat_only and sym not in BEAT_SYMBOLS:
            continue
        dist = abs(int(arr[k]) - target)
        # Tie-breaker: prefer symbols with a strict AAMI label (0) over unmapped beat symbols (1)
        priority = 0 if aami_strict_label(sym) is not None else 1
        candidates.append((dist, priority, sym))

    if not candidates:
        return None, None

    _, _, best_sym = min(candidates, key=lambda item: (item[0], item[1]))
    return aami_strict_label(best_sym), binary_label(best_sym)



