"""Load MIT-BIH records and generate positive/negative samples on the fly.

Raw signals stay in memory, but alternative samples are extracted only when
requested, so the ~2.3 million generated samples are never stored in RAM.

Note (Vietnamese): Nạp MIT-BIH và sinh mẫu dương/âm tại chỗ; không lưu ~2.3 triệu mẫu vào RAM.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from configs.data import MITBIHDataset
from src.data.preprocessing.augmentation import M, N_ALT, alternative_bounds, extract_alternative

_MITBIH = MITBIHDataset()
BEAT_SYMBOLS = _MITBIH.beat_symbols

# Skip record 207 because its annotations are unreliable.
# Vietnamese: Bỏ record 207 vì annotation không đúng.
USELESS_RECORDS = frozenset({"207"})

MITBIH_RECORDS = [
    r
    for r in dict.fromkeys(
        _MITBIH.train_records + _MITBIH.test_records + _MITBIH.paced_record
    )
    if r not in USELESS_RECORDS
]


def load_record(rec_id: str, data_dir: str, channel: int = 0):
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

    path = f"{data_dir}/{rec_id}"
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    sig = rec.p_signal[:, channel].astype(np.float32)
    cps = np.array(
        [s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS],
        dtype=np.int64,
    )
    return sig, cps


def load_all(data_dir: str, records=MITBIH_RECORDS, channel: int = 0):
    """Load several records into a mapping keyed by record identifier.

    Args:
        data_dir: Directory containing the WFDB record files.
        records: Iterable of record identifiers to load.
        channel: Index of the signal column to read for each record.

    Returns:
        Dict mapping each record identifier to its
        ``(signal, critical_points)`` tuple.
    """
    return {r: load_record(r, data_dir, channel) for r in records}


def make_folds(records, k: int = 10, seed: int = 0):
    """Split records into ``k`` folds without mixing records across folds.

    Args:
        records: Sequence of record identifiers.
        k: Number of folds.
        seed: Seed for the random permutation.

    Returns:
        List of ``k`` lists of record identifiers.

    Note (Vietnamese): Chia record-wise thành k fold.
    """
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(records))
    return [[records[i] for i in idx[f::k]] for f in range(k)]


class BeatAlternativeDataset(Dataset):
    """Dataset that builds VB/NVB samples on the fly from beat triplets.

    Each item is one of ``N_ALT`` alternative windows around a critical point;
    windows are extracted lazily in ``__getitem__`` instead of being
    precomputed.

    Note (Vietnamese): Dataset tạo mẫu VB/NVB on-the-fly từ bộ ba critical points.
    """

    def __init__(self, data: dict, records, max_beats_per_record: int | None = None, seed: int = 0):
        """Index the beats used to generate alternative samples.

        Args:
            data: Mapping from record identifier to
                ``(signal, critical_points)``.
            records: Record identifiers to include in the dataset.
            max_beats_per_record: Optional cap on the number of sampled beats
                per record; beats are subsampled with ``seed`` when set.
            seed: Seed used for beat subsampling.
        """
        self.sig, self.cps, self.beat_ids = [], [], []
        rng = np.random.RandomState(seed)
        for r in records:
            sig, cps = data[r]
            ids = np.arange(1, len(cps) - 1)
            if max_beats_per_record and len(ids) > max_beats_per_record:
                ids = np.sort(rng.choice(ids, max_beats_per_record, replace=False))
            self.sig.append(sig)
            self.cps.append(cps)
            self.beat_ids.append(ids)
        self.counts = np.array([len(i) * N_ALT for i in self.beat_ids])
        self.cum = np.concatenate([[0], np.cumsum(self.counts)])

    def __len__(self):
        """Return the total number of alternative samples across all records."""
        return int(self.cum[-1])

    def __getitem__(self, idx):
        """Extract one alternative window by flat index.

        Args:
            idx: Flat sample index in ``[0, len(self))``.

        Returns:
            A tuple ``(tensor, label)``. Windows that are too short are
            returned as ``(zeros(1, M), -1)`` so collation can drop them.
        """
        r = int(np.searchsorted(self.cum, idx, side="right") - 1)
        local = idx - self.cum[r]
        j, i = self.beat_ids[r][local // N_ALT], local % N_ALT
        cps = self.cps[r]
        start, end = alternative_bounds(cps[j - 1], cps[j], cps[j + 1])[i]
        x = extract_alternative(self.sig[r], start, end)
        if x is None:
            return torch.zeros(1, M), -1
        label = 1 if i < 12 else 0
        return torch.from_numpy(x).unsqueeze(0), label


def collate_skip_invalid(batch):
    """Stack a batch after dropping samples marked invalid with label ``-1``.

    Args:
        batch: Sequence of ``(tensor, label)`` pairs produced by
            :class:`BeatAlternativeDataset`.

    Returns:
        A tuple of stacked tensors. When every sample is invalid, empty tensors
        are returned so callers can skip the batch instead of failing on
        ``torch.stack([])``.

    Note (Vietnamese): Một batch có thể toàn mẫu bị cắt quá ngắn; trả về tensor rỗng để train/evaluate tự bỏ qua.
    """
    batch = [b for b in batch if b[1] >= 0]
    if not batch:
        # A batch can contain only samples that were cut too short; return
        # empty tensors so callers skip it instead of failing on torch.stack([]).
        return torch.zeros(0, 1, M), torch.zeros(0, dtype=torch.long)
    xs = torch.stack([b[0] for b in batch])
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return xs, ys
