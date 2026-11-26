"""File-system and array helpers for segmentation artifacts and checkpoints."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pathlib import Path

import numpy as np

from src.utils.logging_utils import log


def load_raw_record(
    data_dir: str,
    rec_id: str,
    dataset_name: str = "mitdb",
    leads: Optional[List[int]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Read one raw record and return its signals and lead names.

    Args:
        data_dir: Directory containing the record files.
        rec_id: Record identifier without a file extension.
        dataset_name: Dataset reader to use; only ``"mitdb"`` is supported.
        leads: Optional lead indices to select from the record.

    Returns:
        Tuple of signals with shape ``(T, leads)`` and ordered lead names.

    Raises:
        ValueError: If no reader is defined for ``dataset_name``.
    """
    if dataset_name == "mitdb":
        import wfdb

        rec_path = os.path.join(data_dir, str(rec_id))
        record = wfdb.rdrecord(rec_path)
        signals = record.p_signal              # (T, n_leads)
        lead_names = list(record.sig_name)
    else:
        raise ValueError(f"No reader is defined for dataset '{dataset_name}'.")

    if leads is not None:
        signals = signals[:, leads]
        lead_names = [lead_names[i] for i in leads]

    return signals, lead_names

def load_record_with_ann(rec_id: str, data_dir: str, channel: int = 0):
    """Read one WFDB record and the critical points of its beat annotations.

    Args:
        rec_id: Record identifier, for example ``"100"``.
        data_dir: Directory containing the WFDB record files.
        channel: Index of the signal column to read.

    Returns:
        A tuple ``(signal, critical_points)`` where ``signal`` is a float32
        array and ``critical_points`` contains the sample indices of annotated
        beats.

    Note (Vietnamese): Đọc tín hiệu và vị trí các nhịp (critical point) từ file wfdb.
    """
    import wfdb

    from configs import MITBIH_SPLITS

    BEAT_SYMBOLS = MITBIH_SPLITS["beat_symbols"]

    path = f"{data_dir}/{rec_id}"
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    sig = rec.p_signal[:, channel].astype(np.float32)
    cps = np.array(
        [s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS],
        dtype=np.int64,
    )
    return sig, cps

def to_aami():
    """ beat symbols to aami label """


# ============================================================================
# Shuffle
# ============================================================================
def shuffle_with_trace(
    data: np.ndarray,
    trace: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Shuffle data in place and rewrite ``segment_idx`` in the matching trace.

    Args:
        data: Array whose first axis indexes samples.
        trace: Metadata entries aligned with ``data`` before shuffling.
        seed: Seed controlling the permutation.

    Returns:
        Tuple of permuted data and trace entries with refreshed indices.

    Raises:
        ValueError: If ``data`` and ``trace`` have different lengths.
    """
    if len(data) == 0:
        return data, trace
    if len(data) != len(trace):
        raise ValueError(f"data has {len(data)} samples but trace has {len(trace)} entries")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data))

    shuffled_trace = []
    for new_idx, old_idx in enumerate(perm):
        item = dict(trace[old_idx])
        item["segment_idx"] = new_idx
        shuffled_trace.append(item)

    return data[perm], shuffled_trace

# ============================================================================
# Run folder names
# ============================================================================
# Keys of cfg_dict must match the field names in ProcessingPipeline:
#   dataset_cfg | bandpass_filter_cfg | windowing_cfg | segmentation_cfg
def build_run_folder_name(cfg_dict: Dict[str, Any], timestamp: str) -> str:
    """Build a run folder name encoding the source, dataset, window and filter.

    The result has the form
    ``<source>_<dataset>_<window tag>_bp<low>-<high>_<timestamp>``.

    Args:
        cfg_dict: Serialized ``ProcessingPipeline`` configuration.
        timestamp: Timestamp appended as the final name component.

    Returns:
        A filesystem-safe folder name for the run.
    """
    ds = cfg_dict["dataset_cfg"]
    s = cfg_dict["segmentation_cfg"]
    w = cfg_dict["windowing_cfg"]
    f = cfg_dict["bandpass_filter_cfg"]

    method = w["method"]
    if method == "hard_fixed":
        win_tag = f"hard_fixed_len{w['seq_len']}_str{w['stride']}"
    elif method == "rpeak":
        win_tag = f"rpeak_pre{int(w['pre_peak_ms'])}_post{int(w['post_peak_ms'])}"
    elif method == "adaptive":
        win_tag = (
            f"adaptive_pb{w.get('pb', 0.9)}_bnd{w.get('boundary_method', 'II')}"
            f"_{w.get('arch', 'paper')}"
        )
    else:
        win_tag = str(method)

    return (
        f"{s['data_source']}_{ds['dataset_name']}_{win_tag}"
        f"_bp{f['lowcut']}-{f['highcut']}_{timestamp}"
    )


# ============================================================================
# Artifact persistence
# ============================================================================
def save_segmentation_artifacts(
    save_dir: str,
    train: np.ndarray,
    test: np.ndarray,
    train_trace: List[Dict[str, Any]],
    test_trace: List[Dict[str, Any]],
    cfg_dict: Dict[str, Any],
    timestamp: str,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """Write split arrays, trace CSV files and run metadata to ``save_dir``.

    Empty traces are skipped so no header-only CSV files are produced.

    Args:
        save_dir: Destination directory, created when missing.
        train: Training samples written to ``train.npy``.
        test: Test samples written to ``test.npy``.
        train_trace: Metadata rows for the training split.
        test_trace: Metadata rows for the test split.
        cfg_dict: Serialized pipeline configuration stored in the metadata.
        timestamp: Run timestamp stored in the metadata.
        extra_metadata: Optional additional fields merged into ``metadata.json``.
    """
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "train.npy"), train)
    np.save(os.path.join(save_dir, "test.npy"), test)

    for split_name, trace_data in (("train", train_trace), ("test", test_trace)):
        if trace_data:
            csv_path = os.path.join(save_dir, f"{split_name}_trace.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(trace_data[0].keys()))
                writer.writeheader()
                writer.writerows(trace_data)

    ds = cfg_dict["dataset_cfg"]
    s = cfg_dict["segmentation_cfg"]
    w = cfg_dict["windowing_cfg"]

    metadata = {
        "execution_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": timestamp,
        "data_source": s["data_source"],
        "dataset_name": ds["dataset_name"],
        "fs": ds["fs"],
        "windowing_method": w["method"],
        "seq_len": int(train.shape[1]) if train.ndim == 3 else 0,
        "num_leads": int(train.shape[2]) if train.ndim == 3 else 0,
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "config": cfg_dict,
    }
    if extra_metadata:
        metadata.update(dict(extra_metadata))
    with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False,
            default=lambda obj: sorted(obj) if isinstance(obj, (set, frozenset)) else str(obj),
        )

def save_normalization_traces(
    save_dir: str,
    traces: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Persist aligned adaptive segments before and after normalization.

    For each split the mapping must contain ``before_windows``,
    ``after_windows``, ``before_trace`` and ``after_trace``.  Arrays are saved
    as object arrays of ``(length, leads)`` windows and the matching trace
    tables are written as CSV files.  Existing ``train.npy`` /
    ``train_trace.csv`` artifacts are left untouched so the loader keeps using
    the normalized windows exactly as before.

    Args:
        save_dir: Segmentation artifact directory.
        traces: Per-split trace payloads keyed by ``"train"`` / ``"test"``.

    Returns:
        Metadata describing the written files, suitable for
        ``metadata.json``.
    """
    root = Path(save_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    description: Dict[str, Any] = {
        "saved": True,
        "format": "object arrays of (length, leads) float32 windows",
        "splits": {},
    }

    def as_object_array(windows: Any) -> np.ndarray:
        """Return an object array of contiguous float32 windows."""
        if isinstance(windows, np.ndarray) and windows.dtype == object:
            return windows
        result = np.empty((len(windows),), dtype=object)
        for index, window in enumerate(windows):
            result[index] = np.ascontiguousarray(window, dtype=np.float32)
        return result

    for split_name, payload in traces.items():
        before = as_object_array(payload["before_windows"])
        after = as_object_array(payload["after_windows"])
        before_trace = list(payload["before_trace"])
        after_trace = list(payload["after_trace"])
        if len(before) != len(after) or len(before) != len(before_trace):
            raise ValueError(
                f"{split_name}: normalization traces are not aligned "
                f"({len(before)} before, {len(after)} after, "
                f"{len(before_trace)} trace rows)"
            )

        before_path = root / f"{split_name}_before_normalization.npy"
        after_path = root / f"{split_name}_after_normalization.npy"
        np.save(before_path, before)
        np.save(after_path, after)

        for stage, trace_rows in (
            ("before", before_trace),
            ("after", after_trace),
        ):
            if not trace_rows:
                continue
            csv_path = root / f"{split_name}_{stage}_normalization.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(trace_rows[0].keys())
                )
                writer.writeheader()
                writer.writerows(trace_rows)

        description["splits"][split_name] = {
            "before_normalization": before_path.name,
            "after_normalization": after_path.name,
            "before_trace_csv": f"{split_name}_before_normalization.csv",
            "after_trace_csv": f"{split_name}_after_normalization.csv",
            "n_segments": int(len(before)),
        }

    return description


def save_checkpoint(
    ckpt_path: Path,
    diffusion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
) -> None:
    """Save a checkpoint atomically via a temporary file.

    Writing to ``.tmp`` and then renaming prevents a partially written file
    if the process is interrupted during the write.

    Args:
        ckpt_path: Destination path for the checkpoint.
        diffusion: Model whose state dictionary is stored.
        optimizer: Optimizer whose state dictionary is stored.
        epoch: Training epoch recorded in the checkpoint.
        best_metric: Best metric value recorded in the checkpoint.

    Raises:
        ImportError: If PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to save checkpoints.") from exc

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")

    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "diffusion_state_dict": diffusion.state_dict(),
        "diffusion_optim_state_dict": optimizer.state_dict(),
    }
    torch.save(state, tmp_path)
    tmp_path.replace(ckpt_path)

def load_checkpoint(
    ckpt_path: Path,
    diffusion: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> tuple[int, float]:
    """Restore model and optimizer state, returning the resume point.

    Args:
        ckpt_path: Checkpoint file to read; a missing file returns the initial
            epoch and an infinite best metric.
        diffusion: Model to populate with restored weights.
        optimizer: Optional optimizer to populate with restored state.
        device: Torch device used as the load map location.

    Returns:
        Tuple of the next epoch to train and the best metric seen so far.

    Raises:
        ImportError: If PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to load checkpoints.") from exc

    if not ckpt_path.exists():
        return 0, float("inf")

    log("checkpoint", f"Restoring state from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    diffusion.load_state_dict(ckpt["diffusion_state_dict"])
    if optimizer is not None and "diffusion_optim_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["diffusion_optim_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0))
    best_metric = float(ckpt.get("best_metric", float("inf")))
    log("checkpoint", f"Resuming from epoch {start_epoch} (best_ftd = {best_metric:.4f})")
    return start_epoch, best_metric







