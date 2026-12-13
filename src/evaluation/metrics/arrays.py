"""Array conventions for evaluation.

Accepted inputs (``data``):
  * ``(T,)``            one series
  * ``(N, T)``          N univariate series
  * ``(N, T, C)``       N multichannel series
  * list / object array of ``(T_i,)`` or ``(T_i, C)`` -> VARIABLE-length beats

Rules (correctness):
  * Variable-length beats are NEVER zero-padded. Vector-space metrics resample
    them (linear, normalised time) to one length via :func:`unify`; spectral and
    clinical metrics use the raw beats.
  * Two fixed-length sets with different T are an error unless ``length`` is given.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Sequence

import numpy as np

__all__ = [
    "as_beats", "as_3d", "as_labels", "is_ragged", "resample_beats", "unify",
    "sample_indices", "take", "num_items", "PairSample", "sample_pair", "as_pair",
    "sample_beats_pair", "flatten_samples", "flatten_metrics",
]


def _as_beat(item: Any, name: str) -> np.ndarray:
    a = np.asarray(item, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"{name}: each beat must be a non-empty (T,) or (T, C) array")
    return a


def as_beats(data: Any, name: str = "data") -> list[np.ndarray]:
    """Return a list of finite float64 ``(T_i, C)`` arrays (lengths may differ)."""
    if isinstance(data, (list, tuple)):
        items = list(data)
    else:
        arr = np.asarray(data)
        if arr.dtype == object:
            items = list(arr)
        else:
            arr = arr.astype(np.float64, copy=False)
            if arr.ndim == 1:
                items = [arr]
            elif arr.ndim in (2, 3):
                items = list(arr)
            else:
                raise ValueError(f"{name} must be 1D/2D/3D, got {arr.shape}")
    if not items:
        raise ValueError(f"{name} must not be empty")
    beats = [_as_beat(i, name) for i in items]
    channels = beats[0].shape[1]
    for b in beats:
        if b.shape[1] != channels:
            raise ValueError(f"{name}: inconsistent channel counts")
        if not np.isfinite(b).all():
            raise ValueError(f"{name} contains NaN or infinite values")
    return beats


def is_ragged(beats: Sequence[np.ndarray]) -> bool:
    return len({b.shape[0] for b in beats}) > 1


def as_3d(data: Any, name: str = "data") -> np.ndarray:
    """Strict ``(N, T, C)``: raises on variable-length input (no silent padding)."""
    beats = as_beats(data, name)
    if is_ragged(beats):
        raise ValueError(f"{name} has variable-length beats; use unify()/resample_beats()")
    return np.stack(beats)


def as_labels(labels: Any, name: str = "labels") -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 2:
        arr = np.argmax(arr, axis=-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D or one-hot 2D, got {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr.astype(np.int64).reshape(-1)


def resample_beats(beats: Sequence[np.ndarray], length: int) -> np.ndarray:
    """Linear resampling of every beat to ``length`` samples -> ``(N, length, C)``."""
    length = int(length)
    if length <= 0:
        raise ValueError("length must be positive")
    channels = beats[0].shape[1]
    out = np.empty((len(beats), length, channels), dtype=np.float64)
    grid = np.linspace(0.0, 1.0, length)
    for i, b in enumerate(beats):
        src = np.linspace(0.0, 1.0, b.shape[0])
        for c in range(channels):
            out[i, :, c] = np.interp(grid, src, b[:, c])
    return out


def unify(*datas: Any, length: Optional[int] = None, name: str = "data") -> tuple[np.ndarray, ...]:
    """Bring several sets to ONE common ``(N_i, T, C)`` layout.

    * all uniform with the same T      -> stacked as-is
    * any variable-length or ``length`` -> resampled to ``length`` (default: median)
    * uniform sets with different T and no ``length`` -> ValueError
    """
    lists = [as_beats(d, f"{name}[{i}]") for i, d in enumerate(datas)]
    if len({l[0].shape[1] for l in lists}) != 1:
        raise ValueError("sets must share the channel count")
    per_set = [{b.shape[0] for b in l} for l in lists]
    all_lens = set().union(*per_set)
    if length is None:
        if len(all_lens) == 1:
            target = next(iter(all_lens))
        elif all(len(s) == 1 for s in per_set):
            raise ValueError(
                f"fixed-length sets differ in T ({sorted(all_lens)}); pass length= to resample"
            )
        else:
            target = int(round(float(np.median([b.shape[0] for l in lists for b in l]))))
    else:
        target = int(length)
    out = []
    for l in lists:
        if all(b.shape[0] == target for b in l):
            out.append(np.stack(l))
        else:
            out.append(resample_beats(l, target))
    return tuple(out)


def num_items(data: Any) -> int:
    if isinstance(data, np.ndarray) and data.dtype != object:
        return 1 if data.ndim == 1 else len(data)
    return len(data)


def sample_indices(n: int, limit: Optional[int], seed: int) -> np.ndarray:
    if limit is None or n <= int(limit):
        return np.arange(n, dtype=np.int64)
    return np.random.default_rng(seed).permutation(n)[: int(limit)].astype(np.int64)


def take(data: Any, idx: np.ndarray) -> Any:
    if isinstance(data, np.ndarray) and data.dtype != object:
        return data[None, :][idx] if data.ndim == 1 else data[idx]
    items = data if isinstance(data, (list, tuple)) else list(data)
    return [items[int(i)] for i in idx]


class PairSample(NamedTuple):
    real: Any
    fake: Any
    real_idx: np.ndarray
    fake_idx: np.ndarray


def sample_beats_pair(real: Any, fake: Any, *, max_samples: Optional[int] = None,
                      seed: int = 42) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic subsample of two sets, keeping RAW (possibly ragged) beats."""
    ri = sample_indices(num_items(real), max_samples, seed)
    fi = sample_indices(num_items(fake), max_samples, seed + 1)
    return as_beats(take(real, ri), "real"), as_beats(take(fake, fi), "fake"), ri, fi


def sample_pair(real: Any, fake: Any, *, max_samples: Optional[int] = None,
                seed: int = 42, length: Optional[int] = None) -> PairSample:
    """Subsample then :func:`unify`. Indices refer to the ORIGINAL inputs (label-safe)."""
    rb, fb, ri, fi = sample_beats_pair(real, fake, max_samples=max_samples, seed=seed)
    r3, f3 = unify(rb, fb, length=length, name="pair")
    return PairSample(r3, f3, ri, fi)


def as_pair(real: Any, fake: Any, *, max_samples: Optional[int] = None, seed: int = 42,
            length: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    s = sample_pair(real, fake, max_samples=max_samples, seed=seed, length=length)
    return s.real, s.fake


def flatten_samples(data: Any) -> np.ndarray:
    arr = as_3d(data)
    return arr.reshape(len(arr), -1)


def flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flatten nested dicts into ``a/b`` keys, keeping finite numbers only."""
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        full = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, full))
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            v = float(value)
            if np.isfinite(v):
                flat[full] = v
    return flat
