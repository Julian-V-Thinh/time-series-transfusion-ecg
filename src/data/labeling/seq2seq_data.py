"""Load the preprocessed AAMI heartbeat sequences used by the label model."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

AAMI_CLASSES: Tuple[str, ...] = ("N", "S", "V", "F", "Q")
AAMI_TO_INDEX: Dict[str, int] = {name: index for index, name in enumerate(AAMI_CLASSES)}
INDEX_TO_AAMI: Dict[int, str] = {index: name for name, index in AAMI_TO_INDEX.items()}


@dataclass(frozen=True)
class BeatRecord:
    record_id: str
    beats: np.ndarray
    labels: np.ndarray
    source: str

    def __post_init__(self) -> None:
        if self.beats.ndim != 2:
            raise ValueError(
                f"{self.record_id}: beats phải có shape (n_beats, input_depth), "
                f"nhận {self.beats.shape}."
            )
        if self.labels.ndim != 1:
            raise ValueError(f"{self.record_id}: labels phải là vector 1D.")
        if len(self.beats) != len(self.labels):
            raise ValueError(
                f"{self.record_id}: số beat ({len(self.beats)}) khác số nhãn "
                f"({len(self.labels)})."
            )


@dataclass(frozen=True)
class SequenceSet:
    inputs: np.ndarray
    labels: np.ndarray
    record_ids: np.ndarray
    starts: np.ndarray

    def __len__(self) -> int:
        return int(len(self.inputs))

    def __post_init__(self) -> None:
        if self.inputs.ndim != 3:
            raise ValueError(
                f"inputs phải có shape (n, seq_len, input_depth), nhận {self.inputs.shape}."
            )
        if self.labels.shape != self.inputs.shape[:2]:
            raise ValueError(
                f"labels phải có shape {self.inputs.shape[:2]}, nhận {self.labels.shape}."
            )


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_index(symbol: str) -> int:
    key = str(symbol).strip().upper()
    if key not in AAMI_TO_INDEX:
        raise ValueError(
            f"Nhãn AAMI không hợp lệ: {symbol!r}; "
            f"các nhãn hỗ trợ là {AAMI_CLASSES}."
        )
    return AAMI_TO_INDEX[key]


def _stack_beats(values: Any) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype != object:
        return np.asarray(values, dtype=np.float32)
    flattened = np.asarray(values, dtype=object).reshape(-1)
    return np.stack(
        [np.asarray(value, dtype=np.float32).reshape(-1) for value in flattened],
        axis=0,
    )


def _extract_records(value: Any, split_name: str, source: str) -> List[BeatRecord]:
    records: List[BeatRecord] = []
    for index, item in enumerate(np.asarray(value, dtype=object).reshape(-1)):
        fields = set(getattr(item, "_fieldnames", ()))
        if not {"seg_values", "seg_labels"}.issubset(fields):
            raise ValueError(
                f"{source}: record {index} thiếu field seg_values/seg_labels "
                f"(có {sorted(fields)})."
            )
        beats = _stack_beats(getattr(item, "seg_values"))
        raw_labels = getattr(item, "seg_labels")
        if isinstance(raw_labels, bytes):
            label_text = raw_labels.decode("utf-8", errors="ignore").strip()
        else:
            label_text = str(raw_labels).strip()
        labels = np.asarray([_label_index(symbol) for symbol in label_text], dtype=np.int64)
        records.append(
            BeatRecord(
                record_id=f"{split_name}:{index:02d}",
                beats=beats,
                labels=labels,
                source=source,
            )
        )
    if not records:
        raise ValueError(f"{source}: không có record nào trong split {split_name}.")
    return records


def load_aami_splits(path: str | Path) -> Dict[str, List[BeatRecord]]:
    """Load DS1/DS2 splits, or a single ``all`` split from the .mat file."""
    source = str(Path(path).resolve())
    content = loadmat(source, squeeze_me=True, struct_as_record=False)
    split_keys = [key for key in ("s2s_mitbih_DS1", "s2s_mitbih_DS2") if key in content]

    if split_keys:
        return {
            key.removeprefix("s2s_mitbih_"): _extract_records(content[key], key, source)
            for key in split_keys
        }

    candidates = [key for key in content if not key.startswith("__")]
    if len(candidates) != 1:
        raise ValueError(
            f"{source}: không xác định được split; các biến có sẵn: {candidates}."
        )
    key = candidates[0]
    return {"all": _extract_records(content[key], key, source)}


def split_train_validation(
    records: Sequence[BeatRecord],
    val_records: int,
    seed: int = 42,
) -> Tuple[List[BeatRecord], List[BeatRecord]]:
    if val_records < 1:
        raise ValueError("val_records phải >= 1 để chọn checkpoint tốt nhất.")
    if len(records) <= val_records:
        raise ValueError(
            f"Không đủ record để chia train/validation: {len(records)} record, "
            f"cần > {val_records}."
        )

    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    val_indices = set(indices[:val_records])
    train = [record for index, record in enumerate(records) if index not in val_indices]
    validation = [record for index, record in enumerate(records) if index in val_indices]
    return train, validation


def make_sequences(
    records: Sequence[BeatRecord],
    seq_len: int,
    stride: Optional[int] = None,
    max_sequences: int = 0,
    seed: int = 42,
) -> SequenceSet:
    if seq_len < 1:
        raise ValueError("seq_len phải >= 1.")
    step = int(seq_len if stride is None else stride)
    if step < 1:
        raise ValueError("stride phải >= 1.")

    inputs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    record_ids: List[str] = []
    starts: List[int] = []

    for record in records:
        last_start = len(record.beats) - seq_len
        for start in range(0, last_start + 1, step):
            inputs.append(record.beats[start : start + seq_len])
            labels.append(record.labels[start : start + seq_len])
            record_ids.append(record.record_id)
            starts.append(start)

    if not inputs:
        raise ValueError(
            f"Không tạo được sequence nào với seq_len={seq_len}, stride={step}."
        )

    if max_sequences and max_sequences > 0 and len(inputs) > max_sequences:
        rng = np.random.default_rng(seed)
        selected = np.sort(
            rng.choice(len(inputs), size=int(max_sequences), replace=False)
        )
        inputs = [inputs[index] for index in selected]
        labels = [labels[index] for index in selected]
        record_ids = [record_ids[index] for index in selected]
        starts = [starts[index] for index in selected]

    return SequenceSet(
        inputs=np.stack(inputs).astype(np.float32, copy=False),
        labels=np.stack(labels).astype(np.int64, copy=False),
        record_ids=np.asarray(record_ids, dtype=object),
        starts=np.asarray(starts, dtype=np.int64),
    )


def prepare_synthetic_frames(
    data: np.ndarray,
    input_depth: int = 280,
    channel: int = 0,
    normalize: str = "zscore",
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resample each synthetic window to one beat and normalize it."""
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 3:
        if not 0 <= channel < array.shape[2]:
            raise ValueError(
                f"channel={channel} nằm ngoài số kênh {array.shape[2]}."
            )
        raw = array[:, :, channel]
        source_channels = int(array.shape[2])
    elif array.ndim == 2:
        raw = array
        source_channels = 1
    else:
        raise ValueError(
            "synthetic data phải có shape (N, seq_len) hoặc (N, seq_len, channels), "
            f"nhận {array.shape}."
        )

    if len(raw) == 0:
        raise ValueError("synthetic data rỗng.")
    if input_depth < 1:
        raise ValueError("input_depth phải >= 1.")

    source_length = int(raw.shape[1])
    if source_length == input_depth:
        frames = raw.copy()
    else:
        source_grid = np.linspace(0.0, 1.0, source_length, dtype=np.float64)
        target_grid = np.linspace(0.0, 1.0, input_depth, dtype=np.float64)
        frames = np.empty((len(raw), input_depth), dtype=np.float32)
        for index, row in enumerate(raw):
            frames[index] = np.interp(target_grid, source_grid, row)

    method = str(normalize).lower()
    if method == "zscore":
        mean = frames.mean(axis=1, keepdims=True)
        std = frames.std(axis=1, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        frames = (frames - mean) / std
    elif method == "global":
        if global_mean is None or global_std is None:
            raise ValueError("normalize='global' cần global_mean và global_std.")
        denom = float(global_std) if abs(float(global_std)) > 1e-12 else 1.0
        frames = (frames - float(global_mean)) / denom
    elif method != "none":
        raise ValueError("normalize phải là 'zscore', 'global' hoặc 'none'.")

    metadata = {
        "source_shape": list(array.shape),
        "source_channels": source_channels,
        "channel": int(channel),
        "source_length": source_length,
        "input_depth": int(input_depth),
        "normalization": method,
        "global_mean": global_mean,
        "global_std": global_std,
    }
    return np.ascontiguousarray(frames, dtype=np.float32), metadata


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str] = AAMI_CLASSES,
) -> Dict[str, Any]:
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if len(true) != len(pred):
        raise ValueError(f"y_true ({len(true)}) khác y_pred ({len(pred)}).")

    labels = list(range(len(classes)))
    report = classification_report(
        true,
        pred,
        labels=labels,
        target_names=list(classes),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true, pred, labels=labels)
    return {
        "n_samples": int(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(
            f1_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(true, pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in classes
        },
        "confusion_matrix": matrix.tolist(),
        "labels": list(classes),
    }


def save_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    return target
