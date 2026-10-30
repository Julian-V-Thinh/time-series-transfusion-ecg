from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from pathlib import Path

import numpy as np

# NOTE: wandb / torch chỉ import khi thật sự dùng (xem phần TODO cuối file), để pipeline tiền xử lý không bắt buộc phải cài chúng.
# TODO : wandb_setup, global_seed, summary, save/load_checkpoint,
# list_runs ... Khi cần, import torch / wandb bên trong từng hàm.

# def load_raw_record(
#     data_dir: str,
#     rec_id: str,
#     dataset_name: str = "mitdb",
#     leads: Optional[List[int]] = None,
# ) -> Tuple[np.ndarray, List[str]]:
#     """Đọc bản ghi thô (T, leads) và danh sách tên kênh."""
#     if dataset_name == "mitdb":
#         rec_path = os.path.join(data_dir, str(rec_id))
#         record = wfdb.rdrecord(rec_path)
#         signals = record.p_signal  # (T, leads)
#         lead_names = list(record.sig_name)
#     else:
#         raise ValueError(f"Dataset '{dataset_name}' chưa được định nghĩa cách đọc.")
#
#     if leads is not None:
#         signals = signals[:, leads]
#         lead_names = [lead_names[i] for i in leads]
#
#     return signals, lead_names
#
#
# def shuffle_with_trace(
#     data: np.ndarray,
#     trace: List[Dict[str, Any]],
#     seed: int = 42,
# ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
#     """Xáo trộn dữ liệu và cập nhật lại segment_idx trong trace."""
#     if len(data) == 0:
#         return data, trace
#
#     rng = np.random.default_rng(seed)
#     perm = rng.permutation(len(data))
#     shuffled_trace = []
#
#     for new_idx, old_idx in enumerate(perm):
#         item = dict(trace[old_idx])
#         item["segment_idx"] = new_idx
#         shuffled_trace.append(item)
#
#     return data[perm], shuffled_trace
#
#
# def build_run_folder_name(cfg_dict: Dict[str, Any], timestamp: str) -> str:
#     """Tạo tên thư mục phân biệt rõ nguồn, dataset, phương thức cắt, bộ lọc và ngày chạy."""
#     ds = cfg_dict["dataset_cfg"]
#     s = cfg_dict["segment_cfg"]
#     w = cfg_dict["window_cfg"]
#     f = cfg_dict["filter_cfg"]
#
#     method = w["method"]
#     if method == "hard_fixed":
#         win_tag = f"hard_fixed_len{w['seq_len']}_str{w['stride']}"
#     elif method == "rpeak":
#         win_tag = f"rpeak_pre{int(w['pre_peak_ms'])}_post{int(w['post_peak_ms'])}"
#     elif method == "adaptive":
#         win_tag = f"adaptive_len{w['target_len']}_{w['formula']}"
#     else:
#         win_tag = method
#
#     return (
#         f"{s['data_source']}_{ds['dataset_name']}_{win_tag}"
#         f"_bp{f['lowcut']}-{f['highcut']}_{timestamp}"
#     )
#
#
# def save_segmentation_artifacts(
#     save_dir: str,
#     train: np.ndarray,
#     test: np.ndarray,
#     train_trace: List[Dict[str, Any]],
#     test_trace: List[Dict[str, Any]],
#     cfg_dict: Dict[str, Any],
#     timestamp: str,
# ) -> None:
#     """Lưu train.npy, test.npy, file trace.csv và metadata.json."""
#     os.makedirs(save_dir, exist_ok=True)
#     np.save(os.path.join(save_dir, "train.npy"), train)
#     np.save(os.path.join(save_dir, "test.npy"), test)
#
#     for split_name, trace_data in [("train", train_trace), ("test", test_trace)]:
#         if trace_data:
#             csv_path = os.path.join(save_dir, f"{split_name}_trace.csv")
#             with open(csv_path, "w", newline="", encoding="utf-8") as f:
#                 writer = csv.DictWriter(f, fieldnames=list(trace_data[0].keys()))
#                 writer.writeheader()
#                 writer.writerows(trace_data)
#
#     ds = cfg_dict["dataset_cfg"]
#     s = cfg_dict["segment_cfg"]
#     w = cfg_dict["window_cfg"]
#
#     metadata = {
#         "execution_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "timestamp": timestamp,
#         "data_source": s["data_source"],
#         "dataset_name": ds["dataset_name"],
#         "fs": ds["fs"],
#         "windowing_method": w["method"],
#         "seq_len": int(train.shape[1]) if train.ndim == 3 else 0,
#         "num_leads": int(train.shape[2]) if train.ndim == 3 else 0,
#         "train_shape": list(train.shape),
#         "test_shape": list(test.shape),
#         "config": cfg_dict,
#     }
#     with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as f:
#         json.dump(metadata, f, indent=4, ensure_ascii=False)
#
# # def global_seed():
# #     random = INF
# #     return random
# # def summary():
# # def visual_data():
# # def save_processed():
# # def load_processed():
# # def list_runs():
# #
# #
# #
# # def save_checkpoint(path, model, optimizer, scheduler, scaler,
# #                     epoch, global_step, best_metric):
# #     ckpt = {
# #         "model_state_dict": model.state_dict(),
# #         "optimizer_state_dict": optimizer.state_dict(),
# #         "scheduler_state_dict": scheduler.state_dict(),
# #         "scaler_state_dict": scaler.state_dict() if scaler else None,
# #         "epoch": epoch,
# #         "global_step": global_step,
# #         "best_metric": best_metric,
# #         "torch_rng_state": torch.get_rng_state(),
# #         "cuda_rng_state": torch.cuda.get_rng_state_all(),
# #         "numpy_rng_state": np.random.get_state(),
# #         "python_rng_state": random.getstate(),
# #     }
# #     tmp = path + ".tmp"
# #     torch.save(ckpt, tmp)
# #     os.replace(tmp, path)   # atomic write, tránh file hỏng khi ngắt giữa chừng
# #
# # def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
# #     ckpt = torch.load(path, map_location=device)
# #     model.load_state_dict(ckpt["model_state_dict"])
# #     optimizer.load_state_dict(ckpt["optimizer_state_dict"])
# #     scheduler.load_state_dict(ckpt["scheduler_state_dict"])
# #     if scaler and ckpt.get("scaler_state_dict"):
# #         scaler.load_state_dict(ckpt["scaler_state_dict"])
# #     torch.set_rng_state(ckpt["torch_rng_state"])
# #     if torch.cuda.is_available():
# #         torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
# #     np.random.set_state(ckpt["numpy_rng_state"])
# #     random.setstate(ckpt["python_rng_state"])
# #     return ckpt["epoch"], ckpt["global_step"], ckpt["best_metric"]
# #
# #
# #
# # start_epoch, global_step, best_metric = 0, 0, -1.0
# # resume_path = "ckpt/last.pt"
# #
# # if os.path.exists(resume_path):
# #     start_epoch, global_step, best_metric = load_checkpoint(
# #         resume_path, model, optimizer, scheduler, scaler, device
# #     )
# #     print(f"Resumed from epoch {start_epoch}")
# #
# # for epoch in range(start_epoch, TOTAL_EPOCHS):   # ví dụ TOTAL_EPOCHS=12000
# #     train_one_epoch(...)
# #     val_metric = validate(...)
# #     scheduler.step()
# #
# #     # Lưu "last" mỗi epoch (hoặc mỗi N step)
# #     save_checkpoint("ckpt/last.pt", model, optimizer, scheduler,
# #                     scaler, epoch + 1, global_step, best_metric)
# #
# #     # Lưu "best" khi cải thiện
# #     if val_metric > best_metric:
# #         best_metric = val_metric
# #         save_checkpoint("ckpt/best.pt", model, optimizer, scheduler,
# #                         scaler, epoch + 1, global_step, best_metric)
# #
# #     # Lưu milestone định kỳ (ví dụ mỗi 1000 epoch)
# #     if (epoch + 1) % 1000 == 0:
# #         save_checkpoint(f"ckpt/epoch_{epoch+1}.pt", ...)
#
#

def load_raw_record(
    data_dir: str,
    rec_id: str,
    dataset_name: str = "mitdb",
    leads: Optional[List[int]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Đọc bản ghi thô -> (signals (T, leads), lead_names)."""
    if dataset_name == "mitdb":
        import wfdb

        rec_path = os.path.join(data_dir, str(rec_id))
        record = wfdb.rdrecord(rec_path)
        signals = record.p_signal              # (T, n_leads)
        lead_names = list(record.sig_name)
    else:
        raise ValueError(f"Dataset '{dataset_name}' chưa được định nghĩa cách đọc.")

    if leads is not None:
        signals = signals[:, leads]
        lead_names = [lead_names[i] for i in leads]

    return signals, lead_names


# ============================================================================
# Shuffle
# ============================================================================
def shuffle_with_trace(
    data: np.ndarray,
    trace: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Xáo trộn dữ liệu và cập nhật lại segment_idx trong trace."""
    if len(data) == 0:
        return data, trace
    if len(data) != len(trace):
        raise ValueError(f"data ({len(data)}) và trace ({len(trace)}) không khớp")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data))

    shuffled_trace = []
    for new_idx, old_idx in enumerate(perm):
        item = dict(trace[old_idx])
        item["segment_idx"] = new_idx
        shuffled_trace.append(item)

    return data[perm], shuffled_trace


# ============================================================================
# Tên thư mục chạy
# ============================================================================
# Key của cfg_dict phải trùng với tên field trong ProcessingPipeline (data.py):
#   dataset_cfg | bandpass_filter_cfg | windowing_cfg | segmentation_cfg
def build_run_folder_name(cfg_dict: Dict[str, Any], timestamp: str) -> str:
    """Tên thư mục: <source>_<dataset>_<window tag>_bp<low>-<high>_<timestamp>."""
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
        win_tag = f"adaptive_len{w['target_len']}_{w.get('formula', 'default')}"
    else:
        win_tag = str(method)

    return (
        f"{s['data_source']}_{ds['dataset_name']}_{win_tag}"
        f"_bp{f['lowcut']}-{f['highcut']}_{timestamp}"
    )


# ============================================================================
# Lưu artifacts
# ============================================================================
def save_segmentation_artifacts(
    save_dir: str,
    train: np.ndarray,
    test: np.ndarray,
    train_trace: List[Dict[str, Any]],
    test_trace: List[Dict[str, Any]],
    cfg_dict: Dict[str, Any],
    timestamp: str,
) -> None:
    """Lưu train.npy, test.npy, {split}_trace.csv và metadata.json."""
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
    with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

def save_checkpoint(
    ckpt_path: Path,
    diffusion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
) -> None:
    try: 
        import torch 
    except:
        print("Utils: Please install torch for load checkpoint")
    """
    Lưu checkpoint an toàn thông qua tệp tạm (.tmp) rồi ghi đè nguyên tử,
    tránh hỏng tệp khi VM bị ngắt nguồn đột ngột giữa lúc đang ghi đĩa.
    """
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
    try: 
        import torch 
    except:
        print("Utils: Please install torch for load checkpoint")

    """Khôi phục trạng thái mô hình, trả về (start_epoch, best_metric)."""
    if not ckpt_path.exists():
        return 0, float("inf")

    print(f"[checkpoint] Đang khôi phục từ: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    diffusion.load_state_dict(ckpt["diffusion_state_dict"])
    if optimizer is not None and "diffusion_optim_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["diffusion_optim_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0))
    best_metric = float(ckpt.get("best_metric", float("inf")))
    print(f"[checkpoint] Tiếp tục từ epoch {start_epoch} (best_ftd = {best_metric:.4f})")
    return start_epoch, best_metric
