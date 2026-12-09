from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch

# channel_first = True
# if  channel_first :
#     lead  = leads[0]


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

    from configs import beat_symbols

    path = f"{data_dir}/{rec_id}"
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    sig = rec.p_signal[:, channel].astype(np.float32)
    cps = np.array(
        [s for s, sym in zip(ann.sample, ann.symbol) if sym in beat_symbols],
        dtype=np.int64,
    )
    return sig, cps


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


def extract_beats_from_record(
    record_path: str,
    left: int = 90,
    right: int = 110,
    fs: float = 360.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
) -> tuple[list[np.ndarray], list[int]]:
    """Read one record and extract fixed-length beat windows with AAMI labels.

    Defaults to single-channel (channel 0), per-record processing.
    """
    import wfdb

    from configs import AAMI_MAP
    from src.data.processing.preprocess import bandpass_filter

    record = wfdb.rdrecord(record_path, channels=[0])
    annotation = wfdb.rdann(record_path, "atr")

    signal = record.p_signal.astype(np.float32)
    filtered = bandpass_filter(signal=signal, lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    filtered = filtered[:, 0].astype(np.float32)

    beats: list[np.ndarray] = []
    labels: list[int] = []
    beat_len = int(left + right)
    for r_peak, symbol in zip(annotation.sample, annotation.symbol):
        label = AAMI_MAP.get(symbol)
        if label is None:
            continue
        start = int(r_peak) - int(left)
        end = int(r_peak) + int(right)
        if start < 0 or end > len(filtered):
            continue
        beat = filtered[start:end]
        if len(beat) != beat_len:
            continue
        beats.append(beat.astype(np.float32))
        labels.append(int(label))
    return beats, labels


def set_global_seed(seed: int) -> None:

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



