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

try:
    from configs.genModel.data import ProcessDataConfig
except Exception:
    from configs.gn_cfgs.data import ProcessDataConfig


# class ECGDataset(Dataset):
#     def __init__(
#         self,
#         processed_dir: str,
#         split: Literal["train", "test"] = "train",
#         channel_first: bool = True,
#     ):
#         self.processed_dir = processed_dir
#         self.split = split
#         self.channel_first = channel_first
#
#         npy_path = os.path.join(processed_dir, f"{split}.npy")
#         trace_path = os.path.join(processed_dir, f"{split}_trace.csv")
#         meta_path = os.path.join(processed_dir, "metadata.json")
#
#         # Load data: shape (N, seq_len, leads)
#         self.data = np.load(npy_path).astype(np.float32)
#
#         self.trace = []
#         if os.path.exists(trace_path):
#             with open(trace_path, "r", encoding="utf-8") as f:
#                 self.trace = list(csv.DictReader(f))
#
#         self.metadata = {}
#         if os.path.exists(meta_path):
#             with open(meta_path, "r", encoding="utf-8") as f:
#                 self.metadata = json.load(f)
#
#     def __len__(self) -> int:
#         return len(self.data)
#
#     def __getitem__(self, idx: int) -> torch.Tensor:
#         # sample: (seq_len, leads)
#         x = torch.from_numpy(self.data[idx])
#         if self.channel_first:
#             x = x.transpose(0, 1).contiguous()
#         return x
#
#     def get_trace(self, idx: int) -> Dict[str, Any]:
#         """ Trace back the idx sample to its original record and sample number"""
#         return self.trace[idx]
#
#
# # @dataclass(eq=False)
# # class ECGDataset(Dataset):
# #     """Wraps (N, seq_len, leads) tensor. __getitem__ -> (seq_len, leads)."""
# #     samples: torch.Tensor = field(repr=False)
# #
# #     @classmethod
# #     def from_numpy(cls, arr: np.ndarray) -> "ECGDataset":
# #         return cls(torch.from_numpy(np.ascontiguousarray(arr)).float())
# #
# #     @property
# #     def num_samples(self) -> int: return self.samples.shape[0]
# #     @property
# #     def seq_len(self)     -> int: return self.samples.shape[1]
# #     @property
# #     def num_leads(self)   -> int: return self.samples.shape[2]
# #
# #     def __len__(self) -> int:
# #         return self.samples.shape[0]
# #
# #     def __getitem__(self, idx: int) -> torch.Tensor:
# #         return self.samples[idx]
# #
# #     def __repr__(self) -> str:
# #         return (f"ECGDataset(n={self.num_samples}, "
# #                 f"seq_len={self.seq_len}, leads={self.num_leads})")
# #
# # def build_datasets(cfg: DataConfig) -> tuple[ECGDataset, ECGDataset]:
# #     train_arr, test_arr = build_ecg(cfg)
# #     train_ds = ECGDataset.from_numpy(train_arr)
# #     test_ds  = ECGDataset.from_numpy(test_arr)
# #     print(f"[dataset_builder] method='{cfg.ecg.windowing.method}'  "
# #           f"train={train_ds}  test={test_ds}")
# #     return train_ds, test_ds
#
#
# def dataloader(
#     processed_data_dir: Path | str,
#     processing_pipeline_config: PreprocessingConfig,
#     dataset_config: DatasetConfig,
#     return_meta: bool = False,
# )->Tuple[DataLoader, DataLoader, Dict[any,any]]:
#
#
#     channel_first = bool(processing_pipeline_config)
#
#     # setup processer for dataloader 
#     batch_size = int(dataset_config.batch_size)
#     num_workers = int(dataset_config.num_workers)
#     shuffle = bool(dataset_config.shuffle)
#
#      ECGDataset()      
#
#     train_dataset = ECGDataset(
#         data_dir=processed_run_dir,
#         split="train",
#         channel_first=channel_first,
#         # return_meta=return_meta,
#     )
#     test_dataset = ECGDataset(
#         data_dir=processed_run_dir,
#         split="test",
#         channel_first=channel_first,
#         # return_meta=return_meta,
#     )
#
#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=batch_size,
#         shuffle=shuffle,
#         num_workers=num_workers,
#         pin_memory=torch.cuda.is_available(),
#     )
#     test_loader = DataLoader(
#         test_dataset,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=num_workers,
#         pin_memory=torch.cuda.is_available(),
#     )
#
#     return train_loader, test_loader, train_dataset.metadata
#
# def load_data(
#         dataset_name,
#         processed_data_dir,
#         cfg: ProcessDataConfig,
# ):
#     if processed_data_dir is None:
#         raise ValueError(
#             print("PLEASE!!!: update direction of processed data")
#         )
#
#     if dataset_name == "mitdb":        
#         print("********************LOADING MIT-BIH Datasets********************")
#         return dataloader(processed_data_dir,cfg)
#     else:
#         raise ValueError(
#             f"UNKNOWN Dataset: {dataset_name}"
#         )




class ECGDataset(Dataset):
    """Đọc <processed_dir>/{split}.npy, shape (N, seq_len, leads) hoặc object array
    chứa các segment dài khác nhau. __getitem__ -> (leads, seq_len) nếu channel_first,
    ngược lại (seq_len, leads)."""

    def __init__(
        self,
        processed_dir: str | Path,
        split: Literal["train", "test"] = "train",
        channel_first: bool = True,
    ):
        self.processed_dir = str(processed_dir)
        self.split = split
        self.channel_first = channel_first

        npy_path = os.path.join(self.processed_dir, f"{split}.npy")
        trace_path = os.path.join(self.processed_dir, f"{split}_trace.csv")
        meta_path = os.path.join(self.processed_dir, "metadata.json")

        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Không thấy dữ liệu: {npy_path}")

        self.data = np.load(npy_path, allow_pickle=True)
        self._ragged = self.data.ndim == 1 and self.data.dtype == object

        if self._ragged:
            if len(self.data) == 0:
                raise ValueError(f"{npy_path}: dữ liệu rỗng")
            for i, sample in enumerate(self.data):
                arr = np.asarray(sample)
                if arr.ndim != 2:
                    raise ValueError(
                        f"{npy_path}[{i}]: cần (seq_len, leads), nhận {arr.shape}"
                    )
            self.seq_len = max(int(np.asarray(s).shape[0]) for s in self.data)
            self.num_leads = int(np.asarray(self.data[0]).shape[1])
        elif self.data.ndim == 3:
            self.data = self.data.astype(np.float32)
            self.seq_len = int(self.data.shape[1])
            self.num_leads = int(self.data.shape[2])
        else:
            raise ValueError(
                f"{npy_path}: cần (N, seq_len, leads) hoặc object array, "
                f"nhận {self.data.shape}"
            )

        self.trace = []
        if os.path.exists(trace_path):
            with open(trace_path, "r", encoding="utf-8") as f:
                self.trace = list(csv.DictReader(f))
            if len(self.trace) != len(self.data):
                raise ValueError(
                    f"{split}: trace ({len(self.trace)}) không khớp data ({len(self.data)})"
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
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        sample = self.data[idx]
        arr = np.asarray(sample, dtype=np.float32) if self._ragged else sample
        x = torch.from_numpy(arr)                     # (seq_len, leads)
        if self.channel_first:
            x = x.transpose(0, 1).contiguous()        # (leads, seq_len)
        return x

    def get_lengths(self) -> np.ndarray:
        """Độ dài hiệu dụng của từng segment, dùng cho dynamic batching."""
        return self.lengths

    def get_trace(self, idx: int) -> Dict[str, Any]:
        """Truy ngược sample idx về record gốc và vị trí sample."""
        return self.trace[idx]

# class ECGDatasetWithMeta(ECGDataset):
#     """ECGDataset nhưng __getitem__ trả về (x, meta) thay vì chỉ x."""
#
#     def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
#         x = super().__getitem__(idx)
#         meta = self.get_trace(idx) if self.trace else {}
#         return x, meta

class ECGDynamicBatchSampler(Sampler):
    """Batch sampler cho adaptive segmentation.

    Gom các segment có độ dài gần nhau để giảm padding, cho phép số mẫu mỗi
    batch thay đổi theo ngân sách token (`max_tokens`) thay vì cố định.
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
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.ndim != 1 or len(lengths) == 0:
            raise ValueError("lengths phải là mảng 1 chiều không rỗng")
        if (lengths <= 0).any():
            raise ValueError("lengths phải > 0")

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
        order = np.arange(len(self.lengths))
        if self.shuffle:
            order = order[np.argsort(self.lengths[order], kind="stable")]
        return len(self._build_batches(order))


def ecg_collate_fn(
    batch: list[torch.Tensor],
    channel_first: bool = True,
) -> torch.Tensor:
    """Stack batch; tự padding theo trục thời gian nếu các segment khác độ dài.

    batch: list tensor shape (leads, seq_len) nếu channel_first, ngược lại
    (seq_len, leads). Trả về tensor đã stack cùng shape.
    """
    if not batch:
        raise ValueError("Batch rỗng")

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


def dataloader(
    processed_data_dir: str | Path,
    cfg: ProcessDataConfig,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Tạo train/test loader.

    - Fixed segmentation: batch_size cố định, shuffle thông thường.
    - Adaptive segmentation: dynamic batching theo độ dài segment, batch size
      thay đổi giữa các epoch và collate tự padding.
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
    print(
        f"[loader] windowing={train_dataset.windowing_method or 'unknown'} "
        f"-> {metadata['batching']} batching"
    )
    return train_loader, test_loader, metadata


def load_data(
    dataset_name: str,
    processed_data_dir: str | Path | None,
    cfg: ProcessDataConfig | None = None,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    if processed_data_dir is None:
        raise ValueError("PLEASE!!!: update direction of processed data")
    cfg = cfg or ProcessDataConfig()

    if dataset_name == "mitdb":
        print("******************** LOADING MIT-BIH Dataset ********************")
        return dataloader(processed_data_dir, cfg)
    raise ValueError(f"UNKNOWN Dataset: {dataset_name}") 
