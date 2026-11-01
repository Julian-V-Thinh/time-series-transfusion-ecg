from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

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
#
#




class ECGDataset(Dataset):
    """Đọc <processed_dir>/{split}.npy, shape (N, seq_len, leads).
    __getitem__ -> (leads, seq_len) nếu channel_first, ngược lại (seq_len, leads)."""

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
        self.data = np.load(npy_path).astype(np.float32)
        if self.data.ndim != 3:
            raise ValueError(f"{npy_path}: cần (N, seq_len, leads), nhận {self.data.shape}")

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

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        x = torch.from_numpy(self.data[idx])          # (seq_len, leads)
        if self.channel_first:
            x = x.transpose(0, 1).contiguous()        # (leads, seq_len)
        return x

    def get_trace(self, idx: int) -> Dict[str, Any]:
        """Truy ngược sample idx về record gốc và vị trí sample."""
        return self.trace[idx]


def dataloader(
    processed_data_dir: str | Path,
    cfg: ProcessDataConfig,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    train_dataset = ECGDataset(processed_data_dir, split="train", channel_first=cfg.channel_first)
    test_dataset = ECGDataset(processed_data_dir, split="test", channel_first=cfg.channel_first)

    pin = cfg.pin_memory and torch.cuda.is_available()
    gen = torch.Generator().manual_seed(cfg.random_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_train,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        generator=gen,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    return train_loader, test_loader, train_dataset.metadata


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
