from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import wfdb
except Exception:  # pragma: no cover - optional at import time
    wfdb = None

from configs.base import beat_symbols
from src.utils.utils import DEFAULT_LEAD_NAME, resolve_lead

M = 512
# 12 valid-beat (VB) alternatives + 12 non-valid-beat (NVB) alternatives.
# VB: windows that keep the R-peak centered/near-centered.
# NVB: windows shifted so the beat is misaligned (used as negative examples).
N_VB = 12
N_NVB = 12
N_ALT = N_VB + N_NVB


def _minmax_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.min(x))
    hi = float(np.max(x))
    denom = hi - lo
    if not np.isfinite(denom) or denom < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / denom).astype(np.float32)


def alternative_bounds(cp_prev: int, cp: int, cp_next: int) -> List[Tuple[int, int]]:
    """Return (start, end) bounds for N_ALT beat alternatives.

    Uses the triple (previous, current, next) beat center points.
    First N_VB are valid-beat windows; remaining are non-valid-beat windows.
    """
    cp_prev, cp, cp_next = int(cp_prev), int(cp), int(cp_next)
    rr_left = max(1, cp - cp_prev)
    rr_right = max(1, cp_next - cp)
    # base half-widths derived from local RR (clipped to keep window meaningful)
    left = int(np.clip(rr_left * 0.5, 60, 256))
    right = int(np.clip(rr_right * 0.5, 60, 256))

    bounds: List[Tuple[int, int]] = []

    # --- VB alternatives (12): centered around cp with small shifts/scales ---
    shifts = [-20, -12, -8, -4, 0, 4, 8, 12, 20, -16, 16, 0]
    scales = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.9, 1.1]
    for s, sc in zip(shifts, scales):
        l = max(30, int(left * sc))
        r = max(30, int(right * sc))
        c = cp + s
        bounds.append((c - l, c + r))

    # --- NVB alternatives (12): misaligned windows (beat off-center / wrong segment) ---
    # shift windows so the R-peak is near edge or outside
    nv_shifts = [
        -int(0.9 * left), int(0.9 * right),
        -int(1.1 * left), int(1.1 * right),
        -int(0.7 * left), int(0.7 * right),
        -int(1.3 * left), int(1.3 * right),
        -int(0.5 * left), int(0.5 * right),
        -int(1.5 * left), int(1.5 * right),
    ]
    for s in nv_shifts:
        c = cp + s
        bounds.append((c - left, c + right))

    assert len(bounds) == N_ALT
    return bounds


def extract_alternative(sig: np.ndarray, start: int, end: int, m: int = M) -> np.ndarray | None:
    """Extract a beat alternative, edge-pad, resample/pad to length m, min-max to [0,1].

    Returns None if the segment is invalid/outside signal.
    """
    sig = np.asarray(sig, dtype=np.float32).reshape(-1)
    start, end = int(start), int(end)
    if end <= start:
        return None
    # edge-pad if slightly out of range
    if start < 0 or end > len(sig):
        pad_left = max(0, -start)
        pad_right = max(0, end - len(sig))
        # reject if too far out
        if pad_left > len(sig) * 0.2 or pad_right > len(sig) * 0.2:
            return None
        s0 = max(0, start)
        e0 = min(len(sig), end)
        seg = sig[s0:e0]
        if seg.size < 10:
            return None
        seg = np.pad(seg, (pad_left, pad_right), mode="edge")
    else:
        seg = sig[start:end]
    if seg.size < 10:
        return None
    # resample to fixed length m
    x_old = np.linspace(0.0, 1.0, num=seg.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=m, dtype=np.float32)
    out = np.interp(x_new, x_old, seg.astype(np.float32)).astype(np.float32)
    return _minmax_01(out)


def load_record(
    data_dir: str | Path,
    record: str,
    bandpass: bool = True,
    fs: float = 360.0,
    lead: int | str = DEFAULT_LEAD_NAME,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one MIT-BIH record and return (signal_1d, beat_center_points).

    Signal is a single lead (default MLII, resolved by name per record because
    MIT-BIH lead order varies), bandpass-filtered (0.5-40 Hz) and min-max scaled
    to [0,1] per record.  Center points are R-peak sample indices from beat
    annotations.
    """
    if wfdb is None:
        raise ImportError("wfdb is required to load MIT-BIH records")

    from scipy.signal import butter, sosfiltfilt

    rec_path = str(Path(data_dir) / str(record))
    rec = wfdb.rdrecord(rec_path)
    selection = resolve_lead(rec.sig_name, lead, allow_fallback=True)
    sig = np.asarray(rec.p_signal[:, selection.index], dtype=np.float32)

    if bandpass:
        nyq = fs / 2.0
        sos = butter(2, [0.5 / nyq, 40.0 / nyq], btype="band", output="sos")
        sig = sosfiltfilt(sos, sig).astype(np.float32)

    # per-record min-max to [0,1] (as described in model comment / paper preprocessing)
    sig = _minmax_01(sig)

    ann = wfdb.rdann(rec_path, "atr")
    symbols = np.asarray(ann.symbol)
    samples = np.asarray(ann.sample, dtype=int)
    mask = np.array([s in beat_symbols for s in symbols], dtype=bool)
    cps = samples[mask]
    cps = cps[(cps >= 0) & (cps < len(sig))]
    cps = np.unique(cps)
    return sig.astype(np.float32), cps.astype(int)


def load_all(
    data_dir: str | Path,
    records: Iterable[str],
    bandpass: bool = True,
    fs: float = 360.0,
    lead: int | str = DEFAULT_LEAD_NAME,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load multiple records into dict[record] = (signal, center_points)."""
    data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for r in records:
        r = str(r)
        try:
            data[r] = load_record(data_dir, r, bandpass=bandpass, fs=fs, lead=lead)
        except Exception as e:
            print(f"[load_all] skip record {r}: {e}")
    return data


class BeatAlternativeDataset(Dataset):
    """Mỗi phần tử = (record, nhịp j, phương án i). Nhịp j dùng bộ ba (cp[j-1], cp[j], cp[j+1])
    nên j chạy 1..n-2 (nhịp đầu/cuối không có đủ láng giềng - "j = 0 undefined" trong bài).

    Tăng cường dữ liệu (dịch / cắt hẹp) được sinh ngay trong __getitem__.
    Nhãn: 1 = valid beat (VB), 0 = non-valid beat (NVB).
    """

    def __init__(self, data: dict, records, max_beats_per_record: int | None = None, seed: int = 0):
        self.sig: List[np.ndarray] = []
        self.cps: List[np.ndarray] = []
        self.beat_ids: List[np.ndarray] = []
        rng = np.random.RandomState(seed)
        for r in records:
            if r not in data:
                continue
            sig, cps = data[r]
            if len(cps) < 3:
                continue
            ids = np.arange(1, len(cps) - 1)
            if max_beats_per_record and len(ids) > max_beats_per_record:
                ids = np.sort(rng.choice(ids, max_beats_per_record, replace=False))
            self.sig.append(np.asarray(sig, dtype=np.float32))
            self.cps.append(np.asarray(cps, dtype=int))
            self.beat_ids.append(ids)
        counts = [len(i) * N_ALT for i in self.beat_ids]
        self.counts = np.array(counts, dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.counts)]) if len(counts) else np.array([0], dtype=np.int64)

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, idx):
        if len(self.cum) < 2:
            return torch.zeros(1, M), -1
        r = int(np.searchsorted(self.cum, idx, side="right") - 1)
        local = int(idx - self.cum[r])
        j = int(self.beat_ids[r][local // N_ALT])
        i = int(local % N_ALT)
        cps = self.cps[r]
        start, end = alternative_bounds(cps[j - 1], cps[j], cps[j + 1])[i]
        x = extract_alternative(self.sig[r], start, end, m=M)
        if x is None:                       # đoạn nằm ngoài tín hiệu -> mẫu rỗng, bị loại bởi collate
            return torch.zeros(1, M), -1
        label = 1 if i < N_VB else 0
        return torch.from_numpy(x).unsqueeze(0), int(label)    # (1, M)


def collate_skip_invalid(batch):
    batch = [b for b in batch if int(b[1]) >= 0]
    if not batch:
        return torch.zeros(0, 1, M), torch.zeros(0, dtype=torch.long)
    xs = torch.stack([b[0] for b in batch])
    ys = torch.tensor([int(b[1]) for b in batch], dtype=torch.long)
    return xs, ys
