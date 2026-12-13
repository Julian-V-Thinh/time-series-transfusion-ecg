"""Canonical variable-length ECG beat dataset, bucketing and condition bank.

On-disk contract (``save_ecg_beats_npz`` / ``load_ecg_beats_npz``)
-------------------------------------------------------------------
``beats``      ``object`` array of 1-D ``float32`` arrays, one per beat
``y_binary``   ``int64 (N,)``  0 = Normal, 1 = Abnormal (optionally 2 = NULL)
``y_aami``     optional ``int64 (N,)`` 0=N, 1=S, 2=V, 3=F (-1 if absent)
``r_idx``      ``int64 (N,)``  local R-peak index inside the beat ``[0, L)``
``r_ratio``    ``float32 (N,)`` relative R-peak anchor in ``(0, 1)``
``lengths``    ``int64 (N,)``  exact beat length (no padding)
``record_ids`` optional ``str (N,)`` provenance
``meta``       JSON string with free-form provenance
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

__all__ = [
    "DEFAULT_BUCKET_BOUNDARIES",
    "NULL_CLASS_ID",
    "ECGBeatDataset",
    "EmpiricalConditionSampler",
    "GlobalBucketBatchSampler",
    "collate_variable_ecg",
    "load_ecg_beats_npz",
    "make_synthetic_ecg_smoke_dataset",
    "save_ecg_beats_npz",
]

NULL_CLASS_ID = 2
DEFAULT_BUCKET_BOUNDARIES: Tuple[int, ...] = (220, 280, 340, 420)


def _as_1d(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"Each beat must be 1-D or (T, 1); got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Empty beat encountered")
    if not np.isfinite(arr).all():
        raise ValueError("Beat contains NaN or infinite values")
    return arr


def _object_vector(items: Sequence[np.ndarray]) -> np.ndarray:
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


# --------------------------------------------------------------------------- I/O
def save_ecg_beats_npz(
    path: Union[str, Path],
    beats: Sequence[Any],
    y_binary: Optional[Sequence[int]] = None,
    r_idx: Optional[Sequence[int]] = None,
    r_ratio: Optional[Sequence[float]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    record_ids: Optional[Sequence[str]] = None,
    y_aami: Optional[Sequence[int]] = None,
) -> Path:
    """Persist variable-length beats using the canonical ``.npz`` contract."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    clean = [_as_1d(b) for b in beats]
    if not clean:
        raise ValueError("Cannot save an empty beat collection")
    n = len(clean)

    y = np.zeros(n, dtype=np.int64) if y_binary is None else np.asarray(y_binary, dtype=np.int64).reshape(-1)
    ya = np.full(n, -1, dtype=np.int64) if y_aami is None else np.asarray(y_aami, dtype=np.int64).reshape(-1)
    rr = np.full(n, 0.5, dtype=np.float32) if r_ratio is None else np.asarray(r_ratio, dtype=np.float32).reshape(-1)
    ri = np.full(n, -1, dtype=np.int64) if r_idx is None else np.asarray(r_idx, dtype=np.int64).reshape(-1)
    lengths = np.asarray([int(b.shape[0]) for b in clean], dtype=np.int64)

    for name, arr in (("y_binary", y), ("y_aami", ya), ("r_ratio", rr), ("r_idx", ri)):
        if arr.shape[0] != n:
            raise ValueError(f"{name} has {arr.shape[0]} entries but received {n} beats")

    rec = (
        np.empty(0, dtype="<U1")
        if record_ids is None
        else np.asarray([str(v) for v in record_ids], dtype=str).reshape(-1)
    )
    if rec.size not in (0, n):
        raise ValueError(f"record_ids has {rec.size} entries but received {n} beats")

    meta = dict(extra_meta or {})
    meta.setdefault("n_beats", n)
    meta.setdefault("min_len", int(lengths.min()))
    meta.setdefault("max_len", int(lengths.max()))
    meta.setdefault("median_len", float(np.median(lengths)))

    np.savez(
        path,
        beats=_object_vector(clean),
        y_binary=y,
        y_aami=ya,
        r_idx=ri,
        r_ratio=rr,
        lengths=lengths,
        record_ids=rec,
        meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    return path


def load_ecg_beats_npz(path: Union[str, Path]) -> Dict[str, Any]:
    """Load the canonical ``.npz`` contract into plain Python/numpy objects."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ECG beat file not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        raw_beats = data["beats"] if "beats" in data.files else None
        if raw_beats is None:
            raise ValueError(f"{path}: missing required 'beats' array")
        beats = [_as_1d(b) for b in raw_beats]
        lengths = (
            np.asarray(data["lengths"], dtype=np.int64)
            if "lengths" in data.files
            else np.asarray([len(b) for b in beats], dtype=np.int64)
        )
        y_binary = (
            np.asarray(data["y_binary"], dtype=np.int64)
            if "y_binary" in data.files
            else np.zeros(len(beats), dtype=np.int64)
        )
        y_aami = (
            np.asarray(data["y_aami"], dtype=np.int64)
            if "y_aami" in data.files
            else np.full(len(beats), -1, dtype=np.int64)
        )
        r_idx = (
            np.asarray(data["r_idx"], dtype=np.int64)
            if "r_idx" in data.files
            else np.full(len(beats), -1, dtype=np.int64)
        )
        r_ratio = (
            np.asarray(data["r_ratio"], dtype=np.float32)
            if "r_ratio" in data.files
            else np.full(len(beats), 0.5, dtype=np.float32)
        )
        record_ids = (
            np.asarray(data["record_ids"], dtype=str).reshape(-1)
            if "record_ids" in data.files and np.asarray(data["record_ids"]).size
            else np.empty(0, dtype=str)
        )
        meta_raw = data["meta"] if "meta" in data.files else np.asarray("{}")
        try:
            meta = json.loads(str(np.asarray(meta_raw).reshape(-1)[0]))
        except (TypeError, ValueError, json.JSONDecodeError):
            meta = {}

    return {
        "beats": beats,
        "y_binary": y_binary,
        "y_aami": y_aami,
        "r_idx": r_idx,
        "r_ratio": r_ratio,
        "lengths": lengths,
        "record_ids": record_ids,
        "meta": meta,
    }


# --------------------------------------------------------------------------- dataset
class ECGBeatDataset(Dataset):
    """In-memory variable-length ECG beat dataset."""

    def __init__(
        self,
        beats: Sequence[Any],
        y_binary: Optional[Sequence[int]] = None,
        r_ratio: Optional[Sequence[float]] = None,
        r_idx: Optional[Sequence[int]] = None,
        record_ids: Optional[Sequence[str]] = None,
        meta: Optional[Dict[str, Any]] = None,
        y_aami: Optional[Sequence[int]] = None,
    ) -> None:
        self.beats: List[np.ndarray] = [_as_1d(b) for b in beats]
        if not self.beats:
            raise ValueError("ECGBeatDataset requires at least one beat")
        n = len(self.beats)
        self.y = (
            np.zeros(n, dtype=np.int64)
            if y_binary is None
            else np.asarray(y_binary, dtype=np.int64).reshape(-1)
        )
        self.y_aami = (
            np.full(n, -1, dtype=np.int64)
            if y_aami is None
            else np.asarray(y_aami, dtype=np.int64).reshape(-1)
        )
        self.r_ratio = (
            np.full(n, 0.5, dtype=np.float32)
            if r_ratio is None
            else np.asarray(r_ratio, dtype=np.float32).reshape(-1)
        )
        self.r_idx = (
            np.full(n, -1, dtype=np.int64)
            if r_idx is None
            else np.asarray(r_idx, dtype=np.int64).reshape(-1)
        )
        self.record_ids = (
            np.empty(0, dtype=str)
            if record_ids is None
            else np.asarray([str(v) for v in record_ids], dtype=str).reshape(-1)
        )
        self.meta: Dict[str, Any] = dict(meta or {})
        for name, arr in (
            ("y_binary", self.y),
            ("y_aami", self.y_aami),
            ("r_ratio", self.r_ratio),
            ("r_idx", self.r_idx),
        ):
            if arr.shape[0] != n:
                raise ValueError(f"{name} has {arr.shape[0]} entries but dataset has {n} beats")
        if self.record_ids.size not in (0, n):
            raise ValueError(
                f"record_ids has {self.record_ids.size} entries but dataset has {n} beats"
            )
        self.lengths = np.asarray([int(b.shape[0]) for b in self.beats], dtype=np.int64)

    @classmethod
    def from_npz(cls, path: Union[str, Path]) -> "ECGBeatDataset":
        payload = load_ecg_beats_npz(path)
        return cls(
            beats=payload["beats"],
            y_binary=payload["y_binary"],
            y_aami=payload["y_aami"],
            r_ratio=payload["r_ratio"],
            r_idx=payload["r_idx"],
            record_ids=payload["record_ids"] if payload["record_ids"].size else None,
            meta=payload["meta"],
        )

    def __len__(self) -> int:
        return len(self.beats)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        beat = self.beats[index]
        item: Dict[str, Any] = {
            "x": beat.astype(np.float32, copy=False).reshape(-1, 1),
            "length": int(beat.shape[0]),
            "y": int(self.y[index]),
            "y_aami": int(self.y_aami[index]),
            "r_ratio": float(self.r_ratio[index]),
            "r_idx": int(self.r_idx[index]),
        }
        if self.record_ids.size:
            item["record_id"] = str(self.record_ids[index])
        return item

    def summary(self) -> Dict[str, Any]:
        unique, counts = np.unique(self.y, return_counts=True)
        out: Dict[str, Any] = {
            "n_beats": int(len(self.beats)),
            "min_len": int(self.lengths.min()),
            "max_len": int(self.lengths.max()),
            "median_len": float(np.median(self.lengths)),
            "mean_len": float(np.mean(self.lengths)),
            "class_counts": {int(k): int(v) for k, v in zip(unique, counts)},
            "n_records": int(np.unique(self.record_ids).size) if self.record_ids.size else 0,
        }
        valid_aami = self.y_aami[self.y_aami >= 0]
        if valid_aami.size:
            ua, ca = np.unique(valid_aami, return_counts=True)
            out["aami_counts"] = {int(k): int(v) for k, v in zip(ua, ca)}
        return out


# --------------------------------------------------------------------------- collate
def collate_variable_ecg(batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Pad one batch to its own max length and return a strict padding mask."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    lengths = [int(item["length"]) for item in batch]
    max_len = max(lengths)
    channels = int(np.asarray(batch[0]["x"]).shape[1])

    x0 = np.zeros((len(batch), max_len, channels), dtype=np.float32)
    positions = np.arange(max_len, dtype=np.int64)[None, :]
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    padding_mask = positions >= lengths_arr[:, None]

    for i, item in enumerate(batch):
        x = np.asarray(item["x"], dtype=np.float32)
        x0[i, : x.shape[0]] = x

    y = np.asarray([int(item["y"]) for item in batch], dtype=np.int64)
    r_ratio = np.asarray([float(item["r_ratio"]) for item in batch], dtype=np.float32)

    return {
        "x0": torch.from_numpy(x0),
        "lengths": torch.from_numpy(lengths_arr),
        "padding_mask": torch.from_numpy(padding_mask),
        "y": torch.from_numpy(y),
        "r_ratio": torch.from_numpy(r_ratio),
    }


# --------------------------------------------------------------------------- bucketing
class GlobalBucketBatchSampler(Sampler[List[int]]):
    """Length-bucketed batch sampler minimising padding waste with inter-bucket shuffle.

    Every batch contains beats from a single length bucket (minimizing padding),
    while the global order of batches across buckets is shuffled each epoch so
    the optimizer never sees a curriculum of short-to-long beats every epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        boundaries: Sequence[int] = DEFAULT_BUCKET_BOUNDARIES,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
        if self.lengths.size == 0:
            raise ValueError("GlobalBucketBatchSampler needs at least one length")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.boundaries = tuple(sorted(int(b) for b in boundaries))
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        self.buckets = np.searchsorted(
            np.asarray(self.boundaries, dtype=np.int64), self.lengths, side="left"
        ).astype(np.int64)
        self._indices_by_bucket = {
            int(b): np.where(self.buckets == b)[0] for b in np.unique(self.buckets)
        }
        self._rng = np.random.default_rng(self.seed)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._rng = np.random.default_rng(self.seed + self.epoch)

    def __len__(self) -> int:
        total = 0
        for idx in self._indices_by_bucket.values():
            n = len(idx)
            total += n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return total

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batches: List[List[int]] = []
        for bucket in sorted(self._indices_by_bucket):
            indices = self._indices_by_bucket[bucket].copy()
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                chunk = indices[start : start + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                batches.append([int(i) for i in chunk])

        # Global inter-bucket batch shuffle prevents within-epoch length drift
        if self.shuffle and len(batches) > 1:
            order = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in order]

        for batch in batches:
            yield batch

    def bucket_summary(self, global_max_len: int = 512) -> Dict[str, Any]:
        global_max = max(int(global_max_len), int(self.lengths.max()))
        valid_total = int(self.lengths.sum())
        naive_padded = int(self.lengths.size) * global_max

        bucketed_padded = 0
        bucket_counts: Dict[str, int] = {}
        for bucket, indices in sorted(self._indices_by_bucket.items()):
            bucket_counts[str(bucket)] = int(len(indices))
            bucket_lengths = self.lengths[indices]
            for start in range(0, len(indices), self.batch_size):
                chunk = bucket_lengths[start : start + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                bucketed_padded += int(len(chunk)) * int(chunk.max())

        def _waste(padded: int) -> float:
            if padded <= 0:
                return 0.0
            return round(100.0 * (1.0 - valid_total / float(padded)), 4)

        return {
            "n_active_buckets": int(len(self._indices_by_bucket)),
            "boundaries": list(self.boundaries),
            "bucket_counts": bucket_counts,
            "bucketed_padding_waste_pct": _waste(bucketed_padded),
            "naive_padding_waste_pct": _waste(naive_padded),
        }


# --------------------------------------------------------------------------- conditions
class EmpiricalConditionSampler:
    """Empirical DS1 prior over ``(length, r_ratio, y)`` for DDIM sampling."""

    def __init__(
        self,
        lengths: Sequence[int],
        r_ratio: Sequence[float],
        y: Sequence[int],
        *,
        num_classes: int = 2,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
        self.r_ratio = np.asarray(r_ratio, dtype=np.float32).reshape(-1)
        self.y = np.asarray(y, dtype=np.int64).reshape(-1)
        if not (self.lengths.size == self.r_ratio.size == self.y.size) or self.lengths.size == 0:
            raise ValueError("EmpiricalConditionSampler requires aligned, non-empty arrays")
        self.num_classes = int(num_classes)
        self.meta: Dict[str, Any] = dict(meta or {})

        counts = np.array(
            [(self.y == c).sum() for c in range(self.num_classes)], dtype=np.float64
        )
        total = counts.sum()
        self.natural_prior = counts / total if total > 0 else counts

    @classmethod
    def from_dataset(cls, dataset: ECGBeatDataset, num_classes: int = 2) -> "EmpiricalConditionSampler":
        return cls(
            lengths=dataset.lengths,
            r_ratio=dataset.r_ratio,
            y=dataset.y,
            num_classes=num_classes,
            meta=dataset.meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lengths": self.lengths.tolist(),
            "r_ratio": self.r_ratio.tolist(),
            "y": self.y.tolist(),
            "num_classes": self.num_classes,
            "natural_prior": self.natural_prior.tolist(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EmpiricalConditionSampler":
        return cls(
            lengths=payload["lengths"],
            r_ratio=payload["r_ratio"],
            y=payload["y"],
            num_classes=int(payload.get("num_classes", 2)),
            meta=payload.get("meta", {}),
        )

    def sample_pool_u(self, n_samples: int, seed: int = 42) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, self.lengths.size, size=int(n_samples))
        return {
            "lengths": self.lengths[idx].astype(np.int64),
            "r_ratio": self.r_ratio[idx].astype(np.float32),
            "y": np.full(int(n_samples), NULL_CLASS_ID, dtype=np.int64),
        }

    def sample_pool_c_matched(
        self,
        n_samples: int,
        seed: int = 42,
        class_prior: Optional[Sequence[float]] = None,
    ) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        n = int(n_samples)

        if class_prior is None:
            prior = self.natural_prior.copy()
        else:
            prior = np.asarray(class_prior, dtype=np.float64).reshape(-1)
            if prior.size != self.num_classes:
                raise ValueError(
                    f"class_prior must have {self.num_classes} entries, got {prior.size}"
                )
        if prior.sum() <= 0:
            prior = np.full(self.num_classes, 1.0 / max(self.num_classes, 1))
        prior = prior / prior.sum()

        class_indices = {c: np.where(self.y == c)[0] for c in range(self.num_classes)}
        fallback = np.arange(self.lengths.size)

        y_out = rng.choice(self.num_classes, size=n, p=prior).astype(np.int64)
        chosen = np.empty(n, dtype=np.int64)
        for c in range(self.num_classes):
            mask = y_out == c
            if not mask.any():
                continue
            pool = class_indices[c] if class_indices[c].size else fallback
            chosen[mask] = rng.choice(pool, size=int(mask.sum()), replace=True)

        return {
            "lengths": self.lengths[chosen].astype(np.int64),
            "r_ratio": self.r_ratio[chosen].astype(np.float32),
            "y": y_out,
        }


def make_synthetic_ecg_smoke_dataset(
    mode: str = "adaptive",
    n_samples: int = 256,
    seed: int = 42,
) -> ECGBeatDataset:
    """Deterministic synthetic beats for sanity checks without MIT-BIH data."""
    rng = np.random.default_rng(seed)
    mode = str(mode).lower()

    if mode in {"fixed512", "fixed-512", "fixed"}:
        lengths = np.full(int(n_samples), 512, dtype=np.int64)
    elif mode in {"adaptive", "adaptive_rr", "rr"}:
        lengths = rng.integers(144, 541, size=int(n_samples)).astype(np.int64)
    else:
        raise ValueError(f"Unsupported smoke mode: {mode!r}")

    beats: List[np.ndarray] = []
    y: List[int] = []
    y_aami: List[int] = []
    r_ratio: List[float] = []
    for i, length in enumerate(lengths):
        t = np.linspace(0.0, 1.0, int(length), dtype=np.float32)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        is_abn = int(i % 2)
        # Physiologically shaped P-QRS-T synthetic beat with class-dependent morphology
        p_wave = 0.15 * np.exp(-((t - 0.24) ** 2) / (2 * 0.025**2))
        q_wave = -0.18 * np.exp(-((t - 0.39) ** 2) / (2 * 0.008**2))
        r_amp = 2.8 if is_abn == 0 else -2.4
        r_width = 0.012 if is_abn == 0 else 0.022
        r_wave = r_amp * np.exp(-((t - 0.42) ** 2) / (2 * r_width**2))
        s_wave = -0.35 * np.exp(-((t - 0.455) ** 2) / (2 * 0.010**2))
        t_wave = (0.35 if is_abn == 0 else -0.30) * np.exp(-((t - 0.68) ** 2) / (2 * 0.045**2))
        beat = p_wave + q_wave + r_wave + s_wave + t_wave
        beat += 0.05 * np.sin(2.0 * np.pi * 1.0 * t + phase)
        beat += rng.normal(0.0, 0.02, size=int(length)).astype(np.float32)
        # Standardize to zero-mean, unit-std matching zscore preprocessing
        beat = (beat - beat.mean()) / (beat.std() + 1e-8)
        beats.append(beat.astype(np.float32))
        y.append(is_abn)
        y_aami.append(0 if is_abn == 0 else (1 + (i // 2) % 3))
        r_ratio.append(0.42)

    return ECGBeatDataset(
        beats=beats,
        y_binary=y,
        y_aami=y_aami,
        r_ratio=r_ratio,
        r_idx=np.round(np.asarray(r_ratio) * lengths).astype(np.int64),
        record_ids=[f"smoke_{i % 8:02d}" for i in range(len(beats))],
        meta={"source": "synthetic_smoke", "mode": mode, "seed": int(seed)},
    )
