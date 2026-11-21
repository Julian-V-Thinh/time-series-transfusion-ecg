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

# Static Batching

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
        """Return the effective length of each segment for dynamic batching.

        Returns:
            Integer array of lengths clipped to ``[1, seq_len]``.
        """
        return self.lengths

    def get_trace(self, idx: int) -> Dict[str, Any]:
        """Return the trace row that maps a window to its source record.

        Args:
            idx: Window index in ``[0, len(self))``.

        Returns:
            Dictionary of trace fields, empty when no trace CSV was provided.
        """
        return self.trace[idx]

# Dynamic Batching

class ECGDynamicBatchSampler(Sampler):
    """Batch sampler for adaptive segmentation.

    Groups segments of similar length to reduce padding and lets the number of
    samples per batch vary with a token budget (``max_tokens``) instead of
    staying fixed.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        max_batch_size: int,
        max_tokens: int | None = None,
        shuffle: bool = True,
        seed: int = 2021,
        drop_last: bool = False,
    ):
        """Configure the batching budget and shuffling behavior.

        Args:
            lengths: Effective length of every sample.
            max_batch_size: Upper bound on samples per batch.
            max_tokens: Upper bound on ``batch_size * max_length``; defaults to
                ``max_batch_size`` times the median length.
            shuffle: Whether to sort by length and shuffle the resulting
                batches each epoch.
            seed: Base random seed, incremented once per epoch.
            drop_last: Whether to discard a final batch that is smaller than
                ``max_batch_size``.

        Raises:
            ValueError: If ``lengths`` is not a non-empty 1D array or contains
                non-positive values.
        """
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.ndim != 1 or len(lengths) == 0:
            raise ValueError("lengths must be a non-empty 1D array")
        if (lengths <= 0).any():
            raise ValueError("lengths must be positive")

        self.lengths = lengths
        self.max_batch_size = max(1, int(max_batch_size))
        if max_tokens is None:
            max_tokens = self.max_batch_size * int(np.median(lengths))
        self.max_tokens = max(1, int(max_tokens))
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0

    def _build_batches(self, order: np.ndarray) -> list[list[int]]:
        """Group indices in ``order`` into batches under both size budgets.

        Args:
            order: Sample indices, usually sorted by length.

        Returns:
            List of batches, each a list of sample indices.
        """
        batches: list[list[int]] = []
        current: list[int] = []
        current_max = 0

        for idx in order:
            length = int(self.lengths[int(idx)])
            next_max = max(current_max, length)
            next_tokens = (len(current) + 1) * next_max
            full = len(current) >= self.max_batch_size
            over_budget = bool(current) and next_tokens > self.max_tokens
            if current and (full or over_budget):
                batches.append(current)
                current = []
                current_max = 0
            current.append(int(idx))
            current_max = max(current_max, length)

        if current:
            if not self.drop_last or len(current) == self.max_batch_size:
                batches.append(current)
        return batches

    def __iter__(self):
        """Yield batches for the current epoch and advance the epoch counter."""
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        order = rng.permutation(len(self.lengths))
        if self.shuffle:
            order = order[np.argsort(self.lengths[order], kind="stable")]
        batches = self._build_batches(order)

        if self.shuffle and batches:
            batches = [batches[i] for i in rng.permutation(len(batches)).tolist()]
        return iter(batches)

    def __len__(self) -> int:
        """Return the number of batches produced for one epoch."""
        order = np.arange(len(self.lengths))
        if self.shuffle:
            order = order[np.argsort(self.lengths[order], kind="stable")]
        return len(self._build_batches(order))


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

    Fixed segmentation uses a constant batch size and regular shuffling.
    Adaptive segmentation batches by segment length; the batch size can vary
    between epochs and the collate function pads each batch.

    Args:
        processed_data_dir: Directory with processed ``train.npy``/``test.npy``.
        cfg: Configuration with ``channel_first``, ``pin_memory``,
            ``random_seed``, ``batch_size``, ``shuffle_train`` and
            ``num_workers`` fields.

    Returns:
        Tuple ``(train_loader, test_loader, metadata)`` where ``metadata`` also
        reports the selected ``"batching"`` mode.
    """
    train_dataset = ECGDataset(processed_data_dir, split="train", channel_first=cfg.channel_first)
    test_dataset = ECGDataset(processed_data_dir, split="test", channel_first=cfg.channel_first)

    pin = cfg.pin_memory and torch.cuda.is_available()
    gen = torch.Generator().manual_seed(cfg.random_seed)
    dynamic = train_dataset.is_adaptive or test_dataset.is_adaptive
    collate = partial(ecg_collate_fn, channel_first=cfg.channel_first)

    if dynamic:
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=ECGDynamicBatchSampler(
                train_dataset.get_lengths(),
                max_batch_size=cfg.batch_size,
                shuffle=cfg.shuffle_train,
                seed=cfg.random_seed,
            ),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            collate_fn=collate,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_sampler=ECGDynamicBatchSampler(
                test_dataset.get_lengths(),
                max_batch_size=cfg.batch_size,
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
    metadata["batching"] = "dynamic" if dynamic else "static"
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
