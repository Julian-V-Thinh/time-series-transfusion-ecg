from __future__ import annotations

import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# channel_first = True
# if  channel_first :
#     lead  = leads[0]

DEFAULT_LEAD_NAME = "MLII"


@dataclass(frozen=True)
class LeadSelection:
    """Resolved single-lead selection for one record.

    ``requested`` keeps the original selector so traces can distinguish an
    explicit choice from the default, while ``fallback`` records whether MLII
    was absent and the first available lead was used instead.
    """

    index: int
    name: str
    requested: int | str
    fallback: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "lead": int(self.index),
            "lead_index": int(self.index),
            "lead_name": str(self.name),
            "lead_requested": self.requested,
            "lead_fallback": bool(self.fallback),
        }


def resolve_lead(
    lead_names: Sequence[str],
    lead: int | str,
    *,
    allow_fallback: bool = False,
) -> LeadSelection:
    """Resolve a lead index or name against one record's ordered lead names.

    MIT-BIH records do not share a fixed lead order (for example record 114 is
    ``["V5", "MLII"]`` while record 100 is ``["MLII", "V5"]``), so a name must be
    resolved per record.  String selectors are matched case-insensitively;
    numeric strings are accepted as indices.

    When ``allow_fallback`` is true and the default lead ``"MLII"`` is absent
    (records 102 and 104), the first available lead is selected and
    ``fallback=True`` is recorded.  Any other missing lead raises ``ValueError``.
    """
    names = [str(name) for name in lead_names]
    if not names:
        raise ValueError("Record has no leads to select from")

    if isinstance(lead, str):
        target = lead.strip()
        upper = target.upper()
        for idx, name in enumerate(names):
            if name.strip().upper() == upper:
                return LeadSelection(idx, name, lead)
        if upper.lstrip("+-").isdigit():
            return resolve_lead(names, int(target), allow_fallback=allow_fallback)
        if allow_fallback and upper == DEFAULT_LEAD_NAME.upper():
            return LeadSelection(0, names[0], lead, fallback=True)
        raise ValueError(f"Lead {lead!r} not found in record; available leads: {names}")

    idx = int(lead)
    if idx < 0:
        idx += len(names)
    if not (0 <= idx < len(names)):
        raise ValueError(
            f"Lead index {lead} out of range for record with {len(names)} lead(s)"
        )
    return LeadSelection(idx, names[idx], lead)


def load_raw_record(
    data_dir: str,
    rec_id: str,
    dataset_name: str = "mitdb",
    leads: Sequence[int | str] | None = None,
    *,
    lead_fallback: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Read one raw record and return its signals and lead names.

    Args:
        data_dir: Directory containing the record files.
        rec_id: Record identifier without a file extension.
        dataset_name: Dataset reader to use; only ``"mitdb"`` is supported.
        leads: Optional lead selectors (indices or names) to keep.  Names are
            resolved against each record's own ``sig_name`` order.
        lead_fallback: Allow an MLII->first-lead fallback for records that lack
            the default MLII lead.  See :func:`resolve_lead`.

    Returns:
        Tuple of signals with shape ``(T, leads)`` and ordered selected names.

    Raises:
        ValueError: If no reader is defined for ``dataset_name`` or a requested
            lead cannot be resolved.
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
        selections = [
            resolve_lead(lead_names, lead, allow_fallback=lead_fallback) for lead in leads
        ]
        indices = [selection.index for selection in selections]
        signals = signals[:, indices]
        lead_names = [selection.name for selection in selections]

    return signals, lead_names


def load_record_with_ann(
    rec_id: str, data_dir: str, channel: int | str = DEFAULT_LEAD_NAME
):
    """Read one WFDB record and the critical points of its beat annotations.

    Args:
        rec_id: Record identifier, for example ``"100"``.
        data_dir: Directory containing the WFDB record files.
        channel: Lead index or name to read (default: MLII, resolved per record).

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
    selection = resolve_lead(rec.sig_name, channel, allow_fallback=True)
    sig = rec.p_signal[:, selection.index].astype(np.float32)
    cps = np.array(
        [s for s, sym in zip(ann.sample, ann.symbol) if sym in beat_symbols],
        dtype=np.int64,
    )
    return sig, cps


def shuffle_with_trace(
    data: np.ndarray,
    trace: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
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
    lead: int | str = DEFAULT_LEAD_NAME,
) -> tuple[list[np.ndarray], list[int]]:
    """Read one record and extract fixed-length beat windows with AAMI labels.

    Defaults to single-channel MLII (resolved by name per record, with a
    first-lead fallback on records that do not contain MLII), per-record
    processing.
    """
    import wfdb

    from configs import AAMI_MAP
    from src.data.processing.preprocess import bandpass_filter

    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, "atr")
    selection = resolve_lead(record.sig_name, lead, allow_fallback=True)

    signal = record.p_signal[:, [selection.index]].astype(np.float32)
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



