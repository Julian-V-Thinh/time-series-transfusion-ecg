"""Load the preprocessed AAMI heartbeat sequences used by the label model."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat, savemat
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

AAMI_CLASSES: Tuple[str, ...] = ("N", "S", "V", "F", "Q")
AAMI_TO_INDEX: Dict[str, int] = {name: index for index, name in enumerate(AAMI_CLASSES)}
INDEX_TO_AAMI: Dict[int, str] = {index: name for name, index in AAMI_TO_INDEX.items()}

try:  # WFDB is only needed when preparing labels from raw MIT-BIH records.
    import wfdb
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    wfdb = None  # type: ignore[assignment]


@dataclass(frozen=True)
class BeatRecord:
    """Beats and per-beat AAMI labels from one source record.

    Attributes:
        record_id: Identifier of the record, including its split.
        beats: Array with shape ``(n_beats, input_depth)``.
        labels: Integer label per beat, with shape ``(n_beats,)``.
        source: Path of the file the record was loaded from.
    """

    record_id: str
    beats: np.ndarray
    labels: np.ndarray
    source: str

    def __post_init__(self) -> None:
        """Validate beat and label shapes after initialization.

        Raises:
            ValueError: If beats are not 2D, labels are not 1D, or their
                lengths differ.
        """
        if self.beats.ndim != 2:
            raise ValueError(
                f"{self.record_id}: beats must have shape (n_beats, input_depth), "
                f"got {self.beats.shape}."
            )
        if self.labels.ndim != 1:
            raise ValueError(f"{self.record_id}: labels must be a 1D vector.")
        if len(self.beats) != len(self.labels):
            raise ValueError(
                f"{self.record_id}: beat count ({len(self.beats)}) differs from "
                f"label count ({len(self.labels)})."
            )


@dataclass(frozen=True)
class SequenceSet:
    """Fixed-length sequences sliced from beat records.

    Attributes:
        inputs: Float array with shape ``(n, seq_len, input_depth)``.
        labels: Integer array with shape ``(n, seq_len)``.
        record_ids: Source record id per sequence.
        starts: Start beat index of each sequence within its record.
    """

    inputs: np.ndarray
    labels: np.ndarray
    record_ids: np.ndarray
    starts: np.ndarray

    def __len__(self) -> int:
        """Return the number of sequences in the set."""
        return int(len(self.inputs))

    def __post_init__(self) -> None:
        """Validate input and label shapes after initialization.

        Raises:
            ValueError: If inputs are not 3D or labels do not match the first
                two input dimensions.
        """
        if self.inputs.ndim != 3:
            raise ValueError(
                f"inputs must have shape (n, seq_len, input_depth), got {self.inputs.shape}."
            )
        if self.labels.shape != self.inputs.shape[:2]:
            raise ValueError(
                f"labels must have shape {self.inputs.shape[:2]}, got {self.labels.shape}."
            )


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file.

    Args:
        path: File to hash.
        chunk_size: Number of bytes read per iteration.

    Returns:
        Hexadecimal digest string.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_index(symbol: str) -> int:
    """Map an AAMI symbol to its class index."""
    key = str(symbol).strip().upper()
    if key not in AAMI_TO_INDEX:
        raise ValueError(
            f"Invalid AAMI label: {symbol!r}; "
            f"supported labels are {AAMI_CLASSES}."
        )
    return AAMI_TO_INDEX[key]


def _stack_beats(values: Any) -> np.ndarray:
    """Stack beat arrays into a single ``float32`` array."""
    if isinstance(values, np.ndarray) and values.dtype != object:
        array = np.asarray(values, dtype=np.float32)
        return array[None, :] if array.ndim == 1 else array
    flattened = np.asarray(values, dtype=object).reshape(-1)
    return np.stack(
        [np.asarray(value, dtype=np.float32).reshape(-1) for value in flattened],
        axis=0,
    )


def _extract_records(value: Any, split_name: str, source: str) -> List[BeatRecord]:
    """Extract beat records from an object array of split data."""
    records: List[BeatRecord] = []
    for index, item in enumerate(np.asarray(value, dtype=object).reshape(-1)):
        fields = set(getattr(item, "_fieldnames", ()))
        if not {"seg_values", "seg_labels"}.issubset(fields):
            raise ValueError(
                f"{source}: record {index} is missing seg_values/seg_labels "
                f"fields (found {sorted(fields)})."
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
        raise ValueError(f"{source}: no records found in split {split_name}.")
    return records


def load_aami_splits(path: str | Path) -> Dict[str, List[BeatRecord]]:
    """Load the DS1/DS2 splits, or a single ``all`` split, from a MAT file.

    Args:
        path: Path to the ``.mat`` file containing AAMI beat sequences.

    Returns:
        Dict mapping split name (``"DS1"``, ``"DS2"`` or ``"all"``) to its
        list of :class:`BeatRecord` objects.

    Raises:
        ValueError: If the file contains neither the expected splits nor
            exactly one candidate split variable.
    """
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
            f"{source}: could not determine the split; available variables: {candidates}."
        )
    key = candidates[0]
    return {"all": _extract_records(content[key], key, source)}


def split_train_validation(
    records: Sequence[BeatRecord],
    val_records: int,
    seed: int = 42,
) -> Tuple[List[BeatRecord], List[BeatRecord]]:
    """Split records into training and validation sets with a fixed seed.

    Args:
        records: Beat records to split.
        val_records: Number of records reserved for validation.
        seed: Seed for the shuffled record order.

    Returns:
        Tuple ``(train_records, validation_records)``.

    Raises:
        ValueError: If ``val_records`` is less than one or there are not
            enough records to keep at least one for training.
    """
    if val_records < 1:
        raise ValueError("val_records must be >= 1 to select the best checkpoint.")
    if len(records) <= val_records:
        raise ValueError(
            f"Not enough records for a train/validation split: {len(records)} "
            f"records, need > {val_records}."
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
    """Slice beat records into fixed-length sequences.

    Args:
        records: Beat records to sample from.
        seq_len: Number of consecutive beats per sequence.
        stride: Step between sequence starts; defaults to ``seq_len``.
        max_sequences: Optional cap on the number of sequences, sampled
            without replacement when positive.
        seed: Seed for subsampling when ``max_sequences`` is used.

    Returns:
        :class:`SequenceSet` containing the sliced sequences.

    Raises:
        ValueError: If ``seq_len`` or ``stride`` is less than one, or no
            sequence can be created from the given records.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    step = int(seq_len if stride is None else stride)
    if step < 1:
        raise ValueError("stride must be >= 1.")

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
            f"Could not create any sequence with seq_len={seq_len}, stride={step}."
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
    """Resample each synthetic window to one beat and normalize it.

    Args:
        data: Synthetic windows with shape ``(N, seq_len)`` or
            ``(N, seq_len, channels)``.
        input_depth: Number of samples in each output frame.
        channel: Channel index used when ``data`` is three-dimensional.
        normalize: ``"zscore"`` (per frame), ``"global"`` (using supplied
            statistics) or ``"none"``.
        global_mean: Mean used by ``"global"`` normalization.
        global_std: Standard deviation used by ``"global"`` normalization.

    Returns:
        Tuple ``(frames, metadata)`` of contiguous float32 frames and a dict
        describing the source shape, channel and normalization.

    Raises:
        ValueError: If the input shape or arguments are invalid, the input is
            empty, or global statistics are missing for ``"global"`` mode.
    """
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 3:
        if not 0 <= channel < array.shape[2]:
            raise ValueError(
                f"channel={channel} is out of range for {array.shape[2]} channels."
            )
        raw = array[:, :, channel]
        source_channels = int(array.shape[2])
    elif array.ndim == 2:
        raw = array
        source_channels = 1
    else:
        raise ValueError(
            "Synthetic data must have shape (N, seq_len) or "
            f"(N, seq_len, channels), got {array.shape}."
        )

    if len(raw) == 0:
        raise ValueError("Synthetic data is empty.")
    if input_depth < 1:
        raise ValueError("input_depth must be >= 1.")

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
            raise ValueError("normalize='global' requires global_mean and global_std.")
        denom = float(global_std) if abs(float(global_std)) > 1e-12 else 1.0
        frames = (frames - float(global_mean)) / denom
    elif method != "none":
        raise ValueError("normalize must be 'zscore', 'global', or 'none'.")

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
    """Compute accuracy, F1 scores and a per-class classification report.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        classes: Class names in index order.

    Returns:
        Dict with sample count, accuracy, macro and weighted F1, per-class
        precision/recall/f1/support, the confusion matrix and class names.

    Raises:
        ValueError: If the true and predicted arrays have different lengths.
    """
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if len(true) != len(pred):
        raise ValueError(
            f"y_true ({len(true)}) and y_pred ({len(pred)}) have different lengths."
        )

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
    """Write a JSON payload, creating parent directories as needed.

    Args:
        path: Destination file path.
        payload: JSON-serializable object; non-serializable floats are
            converted with ``float``.

    Returns:
        The resolved destination path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    return target


def _cfg_value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a configuration value from a dataclass, mapping or nested section."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for section in sections:
            nested = cfg.get(section)
            if isinstance(nested, dict) and key in nested:
                return nested[key]
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    for section in sections:
        nested = getattr(cfg, section, None)
        if nested is not None and hasattr(nested, key):
            return getattr(nested, key)
    return default


def _resolve_label_output_dir(cfg: Any) -> Path:
    """Resolve the directory where labeling artifacts should be written."""
    value = _cfg_value(
        cfg,
        "output_dir",
        None,
        "label",
        "label_cfg",
        "pipeline",
    )
    if value is None:
        value = Path.cwd() / "data" / "processed" / "mitbih" / "label"
    return Path(value).expanduser().resolve()


# Priority order matters: AAMI classes overlap for some MIT-BIH symbols.
_AAMI_SYMBOL_MAP: Tuple[Tuple[str, frozenset], ...] = (
    ("S", frozenset({"A", "a", "J", "S"})),
    ("V", frozenset({"V", "r", "E"})),
    ("F", frozenset({"F"})),
    ("Q", frozenset({"/", "f", "Q", "?"})),
    (
        "N",
        frozenset(
            {"N", "L", "R", "B", "e", "j", "n", "b", "x", "T", "*", "D", "g"}
        ),
    ),
)


def _symbol_to_aami(symbol: str) -> Optional[str]:
    """Map one MIT-BIH annotation symbol to an AAMI class."""
    text = str(symbol).strip().upper()
    for name, symbols in _AAMI_SYMBOL_MAP:
        if text in symbols:
            return name
    return None


def _discover_record_ids(records_dir: Path) -> List[str]:
    """Discover WFDB record identifiers under a directory or RECORDS file."""
    if records_dir.is_file():
        if records_dir.suffix.lower() in {".csv", ".txt", ".lst"}:
            return [
                line.strip()
                for line in records_dir.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
        return [records_dir.with_suffix("").name]

    records_lists = sorted(records_dir.rglob("RECORDS"))
    if records_lists:
        record_ids: List[str] = []
        for records_file in records_lists:
            for line in records_file.read_text(encoding="utf-8").splitlines():
                value = line.strip()
                if value and not value.startswith("#"):
                    record_ids.append(value)
        if record_ids:
            return sorted(set(record_ids))

    header_files = sorted(records_dir.rglob("*.hea"))
    return sorted({path.with_suffix("").name for path in header_files})


def _split_record_ids(
    record_ids: Sequence[str], train_frac: float, seed: int
) -> Tuple[List[str], List[str]]:
    """Split record identifiers deterministically into DS1 and DS2."""
    ordered = list(dict.fromkeys(record_ids))
    random.Random(seed).shuffle(ordered)
    n_train = int(round(len(ordered) * min(1.0, max(0.0, train_frac))))
    n_train = min(max(n_train, 1), max(len(ordered) - 1, 1))
    return ordered[:n_train], ordered[n_train:]


def _make_mat_struct(
    beats: Sequence[np.ndarray], labels: Sequence[str], record_ids: Sequence[str]
) -> np.ndarray:
    """Build a MATLAB struct array understood by :func:`load_aami_splits`."""
    if not beats:
        return np.empty((0,), dtype=object)
    struct = np.empty((len(beats),), dtype=object)
    for index, (beat, label_text, record_id) in enumerate(
        zip(beats, labels, record_ids)
    ):
        struct[index] = {
            "seg_values": np.asarray(beat, dtype=np.float32),
            "seg_labels": label_text,
            "record_id": str(record_id),
        }
    return struct


def build_aami_mat_from_records(
    records_dir: str | Path,
    output_path: str | Path | None = None,
    cfg: Any = None,
    input_depth: int | None = None,
    train_frac: float | None = None,
    seed: int | None = None,
    max_records: int = 0,
    max_beats_per_record: int = 0,
) -> Path:
    """Build an AAMI-style ``.mat`` file from raw MIT-BIH WFDB records.

    Beat windows are centered on each valid MIT-BIH beat annotation, z-scored
    per beat, flattened, and grouped into ``s2s_mitbih_DS1`` /
    ``s2s_mitbih_DS2`` splits.  This makes raw MIT-BIH data usable by
    :func:`load_aami_splits` and the seq2seq label trainer.

    Args:
        records_dir: Directory containing WFDB ``.hea``/``.dat`` files, a
            ``RECORDS`` file, or a text file listing record identifiers.
        output_path: Destination ``.mat`` file. Defaults to
            ``<label output dir>/aami_from_raw.mat``.
        cfg: Optional configuration providing label and dataset defaults.
        input_depth: Number of samples per flattened beat; defaults to
            ``cfg.label.input_depth`` or 280.
        train_frac: Fraction of records assigned to DS1; defaults to
            ``cfg.label.train_frac`` or 0.8.
        seed: Shuffle seed for the DS1/DS2 split.
        max_records: Optional cap on the number of records processed.
        max_beats_per_record: Optional cap on beats taken per record.

    Returns:
        Path of the written MAT file.

    Raises:
        ImportError: If ``wfdb`` is not installed.
        FileNotFoundError: If no WFDB records are found.
        ValueError: If no valid beats can be extracted.
    """
    if wfdb is None:
        raise ImportError(
            "wfdb is required to build AAMI labels from raw MIT-BIH records."
        )

    source_path = Path(records_dir).expanduser().resolve()
    source_dir = source_path.parent if source_path.is_file() else source_path
    record_ids = _discover_record_ids(source_path)
    if max_records and max_records > 0:
        record_ids = record_ids[: int(max_records)]
    if not record_ids:
        raise FileNotFoundError(f"No WFDB records found under {source_path}.")

    if input_depth is None:
        input_depth = int(
            _cfg_value(cfg, "input_depth", 280, "label", "label_cfg") or 280
        )
    if train_frac is None:
        train_frac = float(
            _cfg_value(cfg, "train_frac", 0.8, "label", "label_cfg", "dataset") or 0.8
        )
    if seed is None:
        seed = int(_cfg_value(cfg, "random_seed", 42) or 42)

    ds1_ids, ds2_ids = _split_record_ids(record_ids, train_frac, seed)
    splits: Dict[str, List[str]] = {"DS1": ds1_ids, "DS2": ds2_ids}

    grouped: Dict[str, List[Dict[str, Any]]] = {name: [] for name in splits}
    used_channels = 0

    for split_name, ids in splits.items():
        for record_id in ids:
            record_base = source_dir / record_id
            if not record_base.with_suffix(".hea").exists():
                candidates = list(source_dir.rglob(f"{record_id}.hea"))
                if not candidates:
                    continue
                record_base = candidates[0].with_suffix("")
            try:
                record = wfdb.rdrecord(str(record_base))
                annotation = wfdb.rdann(str(record_base), "atr")
            except Exception as exc:  # pragma: no cover - depends on raw files.
                print(
                    f"[label-data] Skipping record {record_id}: {type(exc).__name__}: {exc}"
                )
                continue

            signal = np.asarray(record.p_signal, dtype=np.float32)
            if signal.ndim == 1:
                signal = signal[:, None]
            channels = signal.shape[1]
            if used_channels and channels != used_channels:
                raise ValueError(
                    f"Inconsistent channel count in record {record_id}: "
                    f"{channels} vs {used_channels}."
                )
            used_channels = channels
            if int(input_depth) % channels:
                raise ValueError(
                    f"input_depth={input_depth} is not divisible by {channels} channels."
                )
            samples_per_channel = int(input_depth) // channels

            record_beats: List[np.ndarray] = []
            record_labels: List[str] = []
            for sample, symbol in zip(annotation.sample, annotation.symbol):
                aami = _symbol_to_aami(symbol)
                if aami is None:
                    continue
                center = int(sample)
                start = center - samples_per_channel // 2
                stop = start + samples_per_channel
                if start < 0 or stop > signal.shape[0]:
                    continue
                beat = signal[start:stop, :].T.reshape(-1)
                if beat.size != int(input_depth):
                    continue
                mean = beat.mean()
                std = beat.std()
                beat = ((beat - mean) / (std if std > 1e-8 else 1.0)).astype(
                    np.float32, copy=False
                )
                record_beats.append(beat)
                record_labels.append(aami)
                if (
                    max_beats_per_record
                    and len(record_beats) >= int(max_beats_per_record)
                ):
                    break

            if record_beats:
                grouped[split_name].append(
                    {
                        "id": record_id,
                        "beats": record_beats,
                        "labels": record_labels,
                    }
                )

    if not any(grouped[name] for name in grouped):
        raise ValueError(
            f"No valid AAMI beats could be extracted from records under {source_dir}."
        )

    payload: Dict[str, Any] = {}
    summary: Dict[str, Any] = {
        "source_dir": str(source_dir),
        "input_depth": int(input_depth),
        "channels": used_channels,
        "train_frac": float(train_frac),
        "seed": int(seed),
        "splits": {},
    }
    for split_name in ("DS1", "DS2"):
        records = grouped[split_name]
        stacked = [
            np.stack([np.asarray(beat, dtype=np.float32) for beat in record["beats"]])
            for record in records
        ]
        label_texts = ["".join(record["labels"]) for record in records]
        record_ids = [record["id"] for record in records]
        payload[f"s2s_mitbih_{split_name}"] = _make_mat_struct(
            stacked, label_texts, record_ids
        )
        flat_labels = [label for record in records for label in record["labels"]]
        counts = {
            name: sum(label == name for label in flat_labels)
            for name in AAMI_CLASSES
        }
        summary["splits"][split_name] = {
            "records": sorted(record_ids),
            "n_beats": len(flat_labels),
            "class_counts": counts,
        }

    if output_path is None:
        output_path = _resolve_label_output_dir(cfg) / "aami_from_raw.mat"
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(target), payload, do_compression=True)
    save_json(target.with_suffix(".json"), summary)
    return target
