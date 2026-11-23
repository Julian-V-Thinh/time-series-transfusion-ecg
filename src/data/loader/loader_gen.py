from __future__ import annotations

import csv
import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

curr_dir = Path(__file__).resolve()
root_dir = curr_dir.parents[3]          
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.utils.logging_utils import log


#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# Static batching (with length-group aware sampling for adaptive segments)

class ECGDataset(Dataset):
    """Read processed ECG windows from ``<processed_dir>/{split}.npy``.

    The array can be dense with shape ``(N, seq_len, leads)`` or an object
    array of variable-length ``(seq_len, leads)`` segments. ``__getitem__``
    returns ``(leads, seq_len)`` when ``channel_first`` is true and
    ``(seq_len, leads)`` otherwise.

    Note (Vietnamese): Đọc <processed_dir>/{split}.npy; hỗ trợ segment dài khác nhau.
    """

    def __init__(
        self,
        processed_dir: str | Path,
        split: Literal["train", "test"] = "train",
        channel_first: bool = True,
    ):
        """Load the numpy array, trace table and metadata for one split.

        Args:
            processed_dir: Directory holding ``{split}.npy``, the trace CSV
                and an optional ``metadata.json``.
            split: Split name, either ``"train"`` or ``"test"``.
            channel_first: Whether to transpose samples to ``(leads, seq_len)``.

        Raises:
            FileNotFoundError: If the split's ``.npy`` file is missing.
            ValueError: If the array has an unsupported shape, is empty, or
                the trace table length does not match the data.
        """
        self.processed_dir = str(processed_dir)
        self.split = split
        self.channel_first = channel_first

        npy_path = os.path.join(self.processed_dir, f"{split}.npy")
        trace_path = os.path.join(self.processed_dir, f"{split}_trace.csv")
        meta_path = os.path.join(self.processed_dir, "metadata.json")

        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Data not found: {npy_path}")

        self.data = np.load(npy_path, allow_pickle=True)
        self._ragged = self.data.ndim == 1 and self.data.dtype == object

        if self._ragged:
            if len(self.data) == 0:
                raise ValueError(f"{npy_path}: data is empty")
            for i, sample in enumerate(self.data):
                arr = np.asarray(sample)
                if arr.ndim != 2:
                    raise ValueError(
                        f"{npy_path}[{i}]: expected (seq_len, leads), got {arr.shape}"
                    )
            self.seq_len = max(int(np.asarray(s).shape[0]) for s in self.data)
            self.num_leads = int(np.asarray(self.data[0]).shape[1])
        elif self.data.ndim == 3:
            self.data = self.data.astype(np.float32)
            self.seq_len = int(self.data.shape[1])
            self.num_leads = int(self.data.shape[2])
        else:
            raise ValueError(
                f"{npy_path}: expected (N, seq_len, leads) or an object array, "
                f"got {self.data.shape}"
            )

        self.trace = []
        if os.path.exists(trace_path):
            with open(trace_path, "r", encoding="utf-8") as f:
                self.trace = list(csv.DictReader(f))
            if len(self.trace) != len(self.data):
                raise ValueError(
                    f"{split}: trace has {len(self.trace)} rows but data has "
                    f"{len(self.data)} samples"
                )

        self.metadata: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.windowing_method = str(
            self.metadata.get("windowing_method", "")
        ).lower()
        if not self.windowing_method:
            self.windowing_method = str(
                self.metadata.get("config", {})
                .get("windowing_cfg", {})
                .get("method", "")
            ).lower()
        self.is_adaptive = "adaptive" in self.windowing_method
        self.lengths = self._resolve_lengths()

    def _resolve_lengths(self) -> np.ndarray:
        """Return the effective length of every sample, including ragged batches."""
        n = len(self.data)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if self._ragged:
            return np.asarray(
                [int(np.asarray(s).shape[0]) for s in self.data], dtype=np.int64
            )

        if not self.is_adaptive or not self.trace:
            return np.full(n, self.seq_len, dtype=np.int64)

        lengths = np.full(n, self.seq_len, dtype=np.int64)
        for i, row in enumerate(self.trace):
            value = None
            for key in ("length", "valid_length", "seq_len"):
                raw = row.get(key)
                if raw not in (None, ""):
                    value = float(raw)
                    break
            if value is None:
                start, end = row.get("start_sample"), row.get("end_sample")
                if start not in (None, "") and end not in (None, ""):
                    value = float(end) - float(start)
            if value is not None and value > 0:
                lengths[i] = int(value)
        return np.clip(lengths, 1, self.seq_len)

    def __len__(self) -> int:
        """Return the number of windows in this split."""
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return one window as a tensor in the requested channel layout.

        Args:
            idx: Window index in ``[0, len(self))``.

        Returns:
            Tensor of shape ``(leads, seq_len)`` when ``channel_first`` is true,
            otherwise ``(seq_len, leads)``.
        """
        sample = self.data[idx]
        arr = np.asarray(sample, dtype=np.float32) if self._ragged else sample
        x = torch.from_numpy(arr)                     # (seq_len, leads)
        if self.channel_first:
            x = x.transpose(0, 1).contiguous()        # (leads, seq_len)
        return x

    def get_lengths(self) -> np.ndarray:
        """Return the effective length of each segment for group-aware batching.

        Returns:
            Integer array of lengths clipped to ``[1, seq_len]``.
        """
        return self.lengths

    def get_groups(self) -> np.ndarray | None:
        """Return explicit group ids from the trace table when available.

        Recognized columns are ``group_id``, ``gid`` and ``group``. When none
        is present, the batch sampler derives length groups from
        :meth:`get_lengths` instead.

        Returns:
            Integer group ids aligned with the samples, or ``None`` when the
            trace table has no group information.
        """
        if not self.trace:
            return None
        for key in ("group_id", "gid", "group"):
            raw = [row.get(key) for row in self.trace]
            if any(value in (None, "") for value in raw):
                continue
            try:
                return np.asarray([int(float(value)) for value in raw], dtype=np.int64)
            except (TypeError, ValueError):
                continue
        return None

    def get_trace(self, idx: int) -> Dict[str, Any]:
        """Return the trace row that maps a window to its source record.

        Args:
            idx: Window index in ``[0, len(self))``.

        Returns:
            Dictionary of trace fields, empty when no trace CSV was provided.
        """
        return self.trace[idx]

# Group-aware static batching

class ECGGroupAwareBatchSampler(Sampler):
    """Yield fixed-size batches whose members share a length group.

    Adaptive segments have different lengths, so a plain static loader would
    mix short and long segments in one batch and waste computation on padding.
    This sampler keeps the static batch size (no token-budget / variable-size
    batches) but forms each batch inside one group:

    * explicit group ids are used when the trace table provides them
      (``group_id`` / ``gid`` / ``group`` columns);
    * otherwise samples are split into equal-count buckets of sorted length,
      so every bucket contains segments of comparable length.

    Group membership is fixed for the whole run; only the order of samples
    inside each group and the order of batches change between epochs.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        groups: np.ndarray | None = None,
        num_groups: int = 8,
        shuffle: bool = True,
        seed: int = 2021,
        drop_last: bool = False,
    ):
        """Configure the group assignment and the static batch size.

        Args:
            lengths: Effective length of every sample.
            batch_size: Number of samples in every batch (except a short tail
                when ``drop_last`` is false).
            groups: Optional explicit group id per sample; inferred from
                ``lengths`` when omitted.
            num_groups: Number of length buckets used when ``groups`` is None.
            shuffle: Whether to reshuffle samples and batches every epoch.
            seed: Base random seed, incremented once per epoch.
            drop_last: Whether to discard incomplete batches.

        Raises:
            ValueError: If ``lengths`` is not a non-empty 1D array, contains
                non-positive values, or ``groups`` does not match its length.
        """
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.ndim != 1 or len(lengths) == 0:
            raise ValueError("lengths must be a non-empty 1D array")
        if (lengths <= 0).any():
            raise ValueError("lengths must be positive")
        if num_groups < 1:
            raise ValueError("num_groups must be >= 1")

        self.lengths = lengths
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.groups = self._resolve_groups(groups, num_groups)
        self.group_indices = [
            np.flatnonzero(self.groups == gid) for gid in np.unique(self.groups)
        ]

    def _resolve_groups(self, groups: np.ndarray | None, num_groups: int) -> np.ndarray:
        """Return a compact group id per sample.

        Args:
            groups: Explicit group ids, or ``None`` to bucket by length.
            num_groups: Maximum number of buckets when inferring groups.

        Returns:
            Integer codes in ``[0, n_groups)`` aligned with :attr:`lengths`.

        Raises:
            ValueError: If ``groups`` is not a 1D array matching ``lengths``.
        """
        if groups is not None:
            values = np.asarray(groups)
            if values.ndim != 1 or len(values) != len(self.lengths):
                raise ValueError("groups must be a 1D array matching lengths")
            return np.unique(values, return_inverse=True)[1].astype(np.int64)

        order = np.argsort(self.lengths, kind="stable")
        n_buckets = min(int(num_groups), len(self.lengths))
        codes = np.empty(len(self.lengths), dtype=np.int64)
        for gid, members in enumerate(np.array_split(order, n_buckets)):
            codes[members] = gid
        return codes

    def _build_batches(self, shuffle: bool, seed: int) -> list[list[int]]:
        """Split every group into batches of at most ``batch_size`` samples.

        Args:
            shuffle: Whether to shuffle samples inside groups and batch order.
            seed: Seed for this epoch's random generator.

        Returns:
            List of batches, each a list of sample indices.
        """
        rng = np.random.default_rng(seed)
        batches: list[list[int]] = []
        for members in self.group_indices:
            order = rng.permutation(members) if shuffle else members
            for start in range(0, len(order), self.batch_size):
                chunk = order[start : start + self.batch_size]
                if len(chunk) == self.batch_size or not self.drop_last:
                    batches.append(chunk.tolist())
        if shuffle and batches:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        """Yield batches for the current epoch and advance the epoch counter."""
        seed = self.seed + self.epoch
        self.epoch += 1
        return iter(self._build_batches(self.shuffle, seed))

    def __len__(self) -> int:
        """Return the number of batches produced for one epoch."""
        if self.drop_last:
            return sum(len(g) // self.batch_size for g in self.group_indices)
        return sum(
            (len(g) + self.batch_size - 1) // self.batch_size
            for g in self.group_indices
        )


def ecg_collate_fn(
    batch: list[torch.Tensor],
    channel_first: bool = True,
) -> torch.Tensor:
    """Stack a batch, padding along the time axis when lengths differ.

    Args:
        batch: Tensors of shape ``(leads, seq_len)`` when ``channel_first`` is
            true, otherwise ``(seq_len, leads)``.
        channel_first: Layout of the inputs; selects the padding axis.

    Returns:
        A single tensor containing all samples padded to the longest one.

    Raises:
        ValueError: If ``batch`` is empty.
    """
    if not batch:
        raise ValueError("Batch is empty")

    shapes = {tuple(x.shape) for x in batch}
    if len(shapes) == 1:
        return torch.stack(batch, dim=0)

    seq_dim = -1 if channel_first else 0
    max_len = max(int(x.shape[seq_dim]) for x in batch)
    padded: list[torch.Tensor] = []
    for x in batch:
        pad = max_len - int(x.shape[seq_dim])
        if pad > 0:
            x = F.pad(x, (0, pad)) if channel_first else F.pad(x, (0, 0, 0, pad))
        padded.append(x)
    return torch.stack(padded, dim=0)



#==============================================================================
# END-POINT
#==============================================================================

def dataloader(
    processed_data_dir,
    cfg,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Build train and test loaders for fixed or adaptive segmentation.

    Both modes use a static batch size. For adaptive segmentation the batch
    sampler additionally keeps length-homogeneous segments together, so static
    batches need little or no padding; the collate function still pads the
    ragged tail of each batch.

    Args:
        processed_data_dir: Directory with processed ``train.npy``/``test.npy``.
        cfg: Configuration with ``channel_first``, ``pin_memory``,
            ``random_seed``, ``batch_size``, ``shuffle_train`` and
            ``num_workers`` fields. ``num_length_groups`` is optional and
            defaults to 8 buckets for adaptive data.

    Returns:
        Tuple ``(train_loader, test_loader, metadata)`` where ``metadata`` also
        reports the selected ``"batching"`` mode.
    """
    train_dataset = ECGDataset(processed_data_dir, split="train", channel_first=cfg.channel_first)
    test_dataset = ECGDataset(processed_data_dir, split="test", channel_first=cfg.channel_first)

    pin = cfg.pin_memory and torch.cuda.is_available()
    gen = torch.Generator().manual_seed(cfg.random_seed)
    adaptive = train_dataset.is_adaptive or test_dataset.is_adaptive
    num_groups = getattr(cfg, "num_length_groups", 8)
    collate = partial(ecg_collate_fn, channel_first=cfg.channel_first)

    if adaptive:
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=ECGGroupAwareBatchSampler(
                train_dataset.get_lengths(),
                batch_size=cfg.batch_size,
                groups=train_dataset.get_groups(),
                num_groups=num_groups,
                shuffle=cfg.shuffle_train,
                seed=cfg.random_seed,
            ),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            collate_fn=collate,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_sampler=ECGGroupAwareBatchSampler(
                test_dataset.get_lengths(),
                batch_size=cfg.batch_size,
                groups=test_dataset.get_groups(),
                num_groups=num_groups,
                shuffle=False,
                seed=cfg.random_seed,
            ),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            collate_fn=collate,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            shuffle=cfg.shuffle_train,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            generator=gen,
            collate_fn=collate,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            collate_fn=collate,
        )

    metadata = dict(train_dataset.metadata)
    metadata["batching"] = "group_aware_static" if adaptive else "static"
    if adaptive:
        metadata["num_length_groups"] = int(num_groups)
        log(
            "loader",
            f"windowing={train_dataset.windowing_method or 'unknown'} -> "
            f"{metadata['batching']} batching "
            f"(batch_size={cfg.batch_size}, groups={num_groups})",
        )
    else:
        log(
            "loader",
            f"windowing={train_dataset.windowing_method or 'unknown'} -> "
            f"{metadata['batching']} batching",
        )
    return train_loader, test_loader, metadata

def load_data(
    dataset_name,
    processed_data_dir,
    cfg,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Dispatch to the data loader for a named dataset.

    Args:
        dataset_name: Dataset identifier; only ``"mitdb"`` is supported.
        processed_data_dir: Directory with processed data, or ``None``.
        cfg: Configuration object forwarded to :func:`dataloader`.

    Returns:
        Tuple ``(train_loader, test_loader, metadata)``.

    Raises:
        ValueError: If ``processed_data_dir`` is ``None`` or the dataset name
            is unknown.
    """
    if processed_data_dir is None:
        raise ValueError(f"Processed data not found: {processed_data_dir}")
    if dataset_name == "mitdb":
        log("loader", "Loading MIT-BIH dataset")
        return dataloader(processed_data_dir, cfg)
    raise ValueError(f"Unknown dataset: {dataset_name}")
