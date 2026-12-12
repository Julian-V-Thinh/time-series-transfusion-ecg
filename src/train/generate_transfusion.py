#!/usr/bin/env python3
"""

"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import signal
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

warnings.filterwarnings("ignore")

# W&B is intentionally disabled for this pipeline.
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
HAS_WANDB = False
wandb = None


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import SplitConfig, build_dataset_split, load_cfgs
from src.data.loader.loader_gen import DataLoaderConfig, dataloader
from src.data.processing.preprocessing import PreprocessConfig
from src.data.segmentation.seg_gen import (
    FixedWindowConfig,
    SegmentationConfig,
    run_fixed_segmentation,
)
from src.evaluation.evl_gen import evaluate_training_step
from src.models.transfusion import GaussianDiffusion1D, TransEncoder
from src.utils.logging_utils import log
from src.utils.utils import DEFAULT_LEAD_NAME


class GracefulKiller:
    """Request a clean stop from termination and interrupt signals.

    The handler only sets :attr:`stop_requested` instead of exiting at once,
    allowing the training loop to finish the current step and save a checkpoint.
    """

    def __init__(self):
        """Register handlers for SIGTERM, SIGINT and SIGUSR1 when available."""
        self.stop_requested = False
        try:
            signal.signal(signal.SIGTERM, self._handler)
            signal.signal(signal.SIGINT, self._handler)
            if hasattr(signal, "SIGUSR1"):
                signal.signal(signal.SIGUSR1, self._handler)
        except Exception:
            pass

    def _handler(self, signum, frame):
        """Mark a stop as requested after receiving a signal.

        Args:
            signum: Numeric identifier of the received signal.
            frame: Current stack frame supplied by :mod:`signal`.
        """
        sig_name = (
            signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
        )
        log(
            "generate",
            f"Received {sig_name}; saving a checkpoint and exiting after the current step.",
            logging.WARNING,
        )
        self.stop_requested = True


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Transfusion training.

    Returns:
        Parsed arguments as an :class:`argparse.Namespace`.
    """
    _ = load_cfgs()
    parser = argparse.ArgumentParser(description="Train Transfusion 1D diffusion model.")

    parser.add_argument(
        "--dataset_name", choices=["mitdb", "ptbxl", "cinc"], default="mitdb", type=str
    )

    # model
    parser.add_argument(
        "--beta_schedule",
        choices=["cosine", "linear", "quadratic", "sigmoid"],
        default="cosine",
        type=str,
    )
    parser.add_argument(
        "--objective",
        choices=["pred_x0", "pred_v", "pred_noise"],
        default="pred_v",
        type=str,
    )
    parser.add_argument("--loss_type", choices=["l1", "l2"], default="l2", type=str)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument(
        "--optimizer",
        "--opimizer",
        dest="optimizer",
        choices=["adam", "adamW", "adamw"],
        default="adamW",
        type=str,
    )
    parser.add_argument("--n_head", default=8, type=int)
    parser.add_argument("--hidden_dim", default=256, type=int)
    parser.add_argument("--num_of_layers", default=6, type=int)

    # hyperparams
    parser.add_argument("--training_epoch", default=5, type=int)
    parser.add_argument("--timesteps", default=1000, type=int)
    parser.add_argument(
        "--sampling_timesteps",
        default=0,
        type=int,
        help="DDIM sampling steps (0 = use --timesteps)",
    )
    parser.add_argument("--seq_len", default=512, type=int)
    parser.add_argument("--stride", default=512, type=int)
    parser.add_argument("--features", default=1, type=int)
    parser.add_argument("--fs", default=360.0, type=float)
    parser.add_argument(
        "--lead",
        default=DEFAULT_LEAD_NAME,
        type=str,
        help="Lead index or name used when generating fixed segmentation (default: MLII)",
    )
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--log_every", default=10, type=int)
    parser.add_argument("--eval_every", default=50, type=int)
    parser.add_argument("--seed", default=42, type=int)

    # training
    parser.add_argument("--checkpoint", default="./checkpoints", type=str)
    parser.add_argument("--save_dir", default="./artifacts/experiments", type=str)
    parser.add_argument("--resume_ckpt", default=None, type=str)
    parser.add_argument(
        "--data_dir",
        default="./1_data/mitbih",
        type=str,
        help="Raw WFDB directory used when fixed segmentation has to be generated",
    )
    parser.add_argument("--processed_dir", default=None, type=str)
    parser.add_argument("--segment", action="store_true", default=True)
    parser.add_argument("--no_segment", action="store_true", default=False)
    parser.add_argument(
        "--benchmark_generation",
        default=0,
        type=int,
        help="Generate one batch of this size after training to time sampling (0 = skip)",
    )
    parser.add_argument(
        "--max_train_batches",
        default=0,
        type=int,
        help="Maximum number of batches per epoch (0 = unlimited)",
    )
    parser.add_argument(
        "--max_eval_samples",
        default=250,
        type=int,
        help="Maximum number of samples used for final evaluation/sampling",
    )
    parser.add_argument(
        "--context_fid_checkpoint",
        default=None,
        type=str,
        help="Pretrained Context-FID checkpoint path (fit TS2Vec only once)",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_dataset(
    dataset: Any,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    counts: Optional[tuple[int, int, int]] = None,
    seed: int = 42,
) -> tuple[Any, Any, Any]:
    """Split a dataset into train, validation, and test subsets.

    Supports either explicit sample counts ``(n_train, n_val, n_test)`` or
    ratio-based splitting.


####
strict patient-disjoint
split trước khi vào segmentation, Hai phương pháp segmentation sử dụng cùng split.

De Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering.
ANSI/AAMI EC57:1998/(R)2008. Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms.
A systematic review of ECG arrhythmia classification: embedded feasibility, adherence to standards, and fair evaluation (2026) — đặc biệt hữu ích vì đã phân tích trực tiếp vấn đề 201/202 trong split kinh điển.


    """
    n_total = len(dataset)
    if n_total == 0:
        raise ValueError("Dataset is empty; cannot split.")

    if counts is not None:
        n_train, n_val, n_test = counts
        if n_train + n_val + n_test > n_total:
            raise ValueError(
                f"Requested split counts ({n_train}, {n_val}, {n_test}) exceed dataset size ({n_total})."
            )
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_total)
        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val : n_train + n_val + n_test]
        return (
            Subset(dataset, train_idx.tolist()),
            Subset(dataset, val_idx.tolist()),
            Subset(dataset, test_idx.tolist()),
        )

    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Invalid train_ratio or val_ratio.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.0.")

    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio)) if n_total - n_train > 1 else 0
    n_test = max(0, n_total - n_train - n_val)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_total)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val : n_train + n_val + n_test]

    return (
        Subset(dataset, train_idx.tolist()),
        Subset(dataset, val_idx.tolist()),
        Subset(dataset, test_idx.tolist()),
    )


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


????
NOTE: ý tưởng 
experiment_manifest.json:
Dataset version và record split.
Segmentation method, sequence length, stride.
Preprocessing configuration.
Model architecture và parameter count.
Optimizer, scheduler, loss configuration.
Random seed.
Software versions và hardware.
Evaluation protocol.

last.pt	Resume training	Mỗi epoch
best.pt	Model có validation performance tốt nhất	Khi cải thiện
milestone_*.pt	Phân tích sự tiến triển của mô hình	Mỗi 1.000 epochs hoặc theo budget
checkpoint = {
    # Training progress
    "epoch": epoch,
    "global_step": global_step,
    "best_metric": best_metric,

    # Model
    "model_state_dict": model.state_dict(),

    # Optimization
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "scaler_state_dict": scaler.state_dict() if scaler else None,

    # EMA (if applicable)
    "ema_state_dict": ema.state_dict() if ema else None,

    # Random states
    "torch_rng_state": torch.get_rng_state(),
    "cuda_rng_state": (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() else None
    ),
    "numpy_rng_state": np.random.get_state(),
    "python_rng_state": random.getstate(),

    # Experiment metadata
    "config": config,
    "seed": seed,
}

### 


Checkpoint: lựa chọn checkpoint như thế nào ? Vì không phải epoch và loss thấp là tốt nhất
\[
\boxed{
\theta^*
=
\arg\min_{\theta_k}
L_{\text{selection}}(D_{val},G_{\theta_k})
}
\]

Fidelity: statistical, time-domain (morphology, RR interval, QRS duration, aplitude distribution, beat duration, temporal correlation, autcorrelation function), frequency -domain (PSD, spectral distance)
Diversity: pairwise distance distribution, coverage, density, feature-space spread, nearest-neighbor statistics:  đánh giá toàn bộ dataset chứ không chỉ một vài sample


    """
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp")

    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "diffusion_state_dict": diffusion.state_dict(),
        "diffusion_optim_state_dict": optimizer.state_dict(),
    }
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(
    ckpt_path: Path,
    diffusion: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str | torch.device = "cpu",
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
    ckpt_path = Path(ckpt_path)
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


def _extract_batch_tensor(batch: Any, device: torch.device) -> torch.Tensor:
    """Extract input signal tensor from tuple/dict/tensor batch outputs."""
    if isinstance(batch, (tuple, list)):
        x = batch[0]
    elif isinstance(batch, dict):
        x = batch.get("x", batch.get("signal", batch.get("data")))
    else:
        x = batch

    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    return x.to(device=device, dtype=torch.float32)


def trainer(args: argparse.Namespace) -> None:
    killer = GracefulKiller()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{args.dataset_name}_{args.objective}_{args.beta_schedule}_h{args.hidden_dim}_l{args.num_of_layers}"
    ckpt_dir = Path(args.checkpoint) / run_name
    save_dir = Path(args.save_dir) / run_name
    tb_dir = save_dir / "tensorboard"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(tb_dir))
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    log("generate", f"Using device: {device} | run_dir: {save_dir}")

    # 1. Load & prepare data
    #
    # The fixed-segment branch is produced by ``scripts/02_segment.py`` and
    # stored as ``{train,val,test}.npy`` under ``processed_dir``.  Splitting
    # already happened at *record* level during segmentation, so windows are
    # never re-split here (that would leak records across splits).
    use_segment = bool(args.segment and not args.no_segment)
    processed_dir = (
        Path(args.processed_dir)
        if args.processed_dir
        else ROOT / "artifacts" / "data" / "processed" / "real" / args.dataset_name
    )

    if not processed_dir.exists():
        if not use_segment:
            raise FileNotFoundError(
                f"Processed data not found: {processed_dir}. "
                "Run scripts/02_segment.py first or pass --processed_dir."
            )
        log(
            "generate",
            f"Processed data missing at {processed_dir}; running fixed segmentation "
            f"from {args.data_dir} (seq_len={args.seq_len}, stride={args.stride}).",
        )
        run_fixed_segmentation(
            SegmentationConfig(
                raw_data_dir=str(args.data_dir),
                processed_root_dir=str(processed_dir),
                split=build_dataset_split(SplitConfig()),
                preprocess=PreprocessConfig(fs=args.fs),
                windowing=FixedWindowConfig(
                    seq_len=args.seq_len, stride=args.stride
                ),
                lead=args.lead,
                dataset_name=args.dataset_name,
                data_source="real",
                smoke=False,
            )
        )

    dl_cfg = DataLoaderConfig(
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        shuffle_train=True,
        channel_first=True,
        seed=args.seed,
        num_length_groups=8,
        drop_last=False,
    )
    # DS2 is hard-locked during training: do not even open test.npy.  The test
    # loader is built separately for the one-shot final evaluation.
    train_loader, val_loader, test_loader, metadata = dataloader(
        processed_dir, dl_cfg, include_test=False
    )

    windowing_method = str(
        metadata.get("windowing", {}).get("method", "")
    ).lower()
    if use_segment and windowing_method and windowing_method != "hard_fixed":
        raise ValueError(
            f"Expected the fixed-segment branch (hard_fixed), found {windowing_method!r} "
            f"in {processed_dir / 'metadata.json'}."
        )

    data_seq_len = int(train_loader.dataset.seq_len)
    data_channels = int(train_loader.dataset.num_leads)
    if data_seq_len != args.seq_len:
        log(
            "generate",
            f"Using seq_len={data_seq_len} from processed data "
            f"(requested {args.seq_len}).",
            logging.WARNING,
        )
        args.seq_len = data_seq_len
    if args.features != data_channels:
        log(
            "generate",
            f"Using features={data_channels} from processed data "
            f"(requested {args.features}).",
            logging.WARNING,
        )
    features = data_channels

    n_test = len(test_loader.dataset) if test_loader is not None else 0
    log(
        "generate",
        f"Data: train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"test={n_test} (DS2 locked={'yes' if test_loader is None else 'no'}) | "
        f"seq_len={data_seq_len} channels={data_channels} "
        f"windowing={windowing_method or 'unknown'}",
    )

    # 2. Build model & diffusion
    model = TransEncoder(
        features=features,
        latent_dim=args.hidden_dim,
        num_heads=args.n_head,
        num_layers=args.num_of_layers,
    )

    diffusion = GaussianDiffusion1D(
        model,
        seq_length=args.seq_len,
        timesteps=args.timesteps,
        sampling_timesteps=(args.sampling_timesteps or None),
        objective=args.objective,
        loss_type=args.loss_type,
        beta_schedule=args.beta_schedule,
    ).to(device)

    # 3. Optimizer
    if args.optimizer.lower() in ("adamw", "adam_w"):
        optimizer = torch.optim.AdamW(
            diffusion.parameters(), lr=args.lr, betas=(0.9, 0.99)
        )
    else:
        optimizer = torch.optim.Adam(
            diffusion.parameters(), lr=args.lr, betas=(0.9, 0.99)
        )

    start_epoch = 0
    best_metric = float("inf")
    if args.resume_ckpt:
        start_epoch, best_metric = load_checkpoint(
            Path(args.resume_ckpt), diffusion, optimizer=optimizer, device=device
        )

    global_step = start_epoch * max(1, len(train_loader))
    latest_ckpt_path = ckpt_dir / "latest.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    timing: dict[str, Any] = {
        "device": str(device),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "features": int(features),
        "hidden_dim": int(args.hidden_dim),
        "num_of_layers": int(args.num_of_layers),
        "n_head": int(args.n_head),
        "timesteps": int(args.timesteps),
        "sampling_timesteps": int(diffusion.sampling_timesteps),
        "epochs": [],
        "generation": None,
    }

    # 4. Training loop
    try:
        for epoch in range(start_epoch, args.training_epoch):
            if killer.stop_requested:
                break

            diffusion.train()
            epoch_losses: list[float] = []
            batch_times: list[float] = []
            epoch_start = time.perf_counter()

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{args.training_epoch}",
                leave=False,
            )
            for step_idx, batch in enumerate(pbar):
                if args.max_train_batches > 0 and step_idx >= args.max_train_batches:
                    break
                if killer.stop_requested:
                    break

                batch_start = time.perf_counter()
                x = _extract_batch_tensor(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = diffusion(x)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(diffusion.parameters(), max_norm=1.0)
                optimizer.step()
                batch_times.append(time.perf_counter() - batch_start)

                loss_val = float(loss.detach().item())
                epoch_losses.append(loss_val)
                global_step += 1

                if args.log_every > 0 and global_step % args.log_every == 0:
                    writer.add_scalar("train/loss", loss_val, global_step)
                    pbar.set_postfix(loss=f"{loss_val:.4f}")

                if (
                    args.eval_every > 0
                    and global_step % args.eval_every == 0
                    and len(val_loader.dataset) > 0
                ):
                    diffusion.eval()
                    with torch.no_grad():
                        eval_metrics = evaluate_training_step(
                            diffusion=diffusion,
                            val_loader=val_loader,
                            device=device,
                            max_samples=args.max_eval_samples,
                            context_fid_checkpoint=args.context_fid_checkpoint,
                            save_dir=save_dir,
                            step=global_step,
                        )
                    diffusion.train()

                    if isinstance(eval_metrics, dict):
                        for k, v in eval_metrics.items():
                            if isinstance(v, (int, float)) and np.isfinite(v):
                                writer.add_scalar(f"val/{k}", float(v), global_step)
                        metric_val = eval_metrics.get(
                            "ftd",
                            eval_metrics.get(
                                "context_fid", eval_metrics.get("val_loss", float("inf"))
                            ),
                        )
                        if isinstance(metric_val, (int, float)) and metric_val < best_metric:
                            best_metric = float(metric_val)
                            save_checkpoint(
                                best_ckpt_path,
                                diffusion,
                                optimizer,
                                epoch=epoch + 1,
                                best_metric=best_metric,
                            )
                            log(
                                "checkpoint",
                                f"New best checkpoint saved ({best_metric:.4f}) at step {global_step}",
                            )

            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
            elapsed = time.perf_counter() - epoch_start
            mean_batch_s = (
                float(np.mean(batch_times)) if batch_times else float("nan")
            )
            writer.add_scalar("train/epoch_loss", mean_loss, epoch + 1)
            timing["epochs"].append(
                {
                    "epoch": epoch + 1,
                    "n_batches": len(batch_times),
                    "epoch_seconds": round(elapsed, 4),
                    "mean_batch_seconds": round(mean_batch_s, 6),
                    "batches_per_second": (
                        round(len(batch_times) / elapsed, 4) if elapsed > 0 else None
                    ),
                    "mean_loss": mean_loss,
                }
            )
            log(
                "generate",
                f"Epoch [{epoch + 1}/{args.training_epoch}] done in {elapsed:.1f}s | "
                f"mean_loss={mean_loss:.4f} | {len(batch_times)} batches | "
                f"{mean_batch_s * 1000:.1f} ms/batch | best_metric={best_metric:.4f}",
            )

            save_checkpoint(
                latest_ckpt_path,
                diffusion,
                optimizer,
                epoch=epoch + 1,
                best_metric=best_metric,
            )

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 5. Optional generation benchmark (one batch, no training param updates)
        if args.benchmark_generation > 0 and not killer.stop_requested:
            diffusion.eval()
            log(
                "generate",
                f"Benchmarking generation of {args.benchmark_generation} samples "
                f"({diffusion.sampling_timesteps} steps) on {device}.",
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            gen_start = time.perf_counter()
            with torch.no_grad():
                samples = diffusion.sample(args.benchmark_generation)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gen_seconds = time.perf_counter() - gen_start
            timing["generation"] = {
                "batch_size": int(args.benchmark_generation),
                "sampling_timesteps": int(diffusion.sampling_timesteps),
                "seconds": round(gen_seconds, 4),
                "ms_per_sample": round(gen_seconds / args.benchmark_generation * 1000, 4),
                "shape": [int(v) for v in samples.shape],
            }
            log(
                "generate",
                f"Generation batch: {tuple(samples.shape)} in {gen_seconds:.2f}s "
                f"({gen_seconds / args.benchmark_generation * 1000:.1f} ms/sample).",
            )

    finally:
        save_checkpoint(
            latest_ckpt_path,
            diffusion,
            optimizer,
            epoch=min(args.training_epoch, start_epoch + 1)
            if killer.stop_requested
            else args.training_epoch,
            best_metric=best_metric,
        )
        timing_path = save_dir / "timing.json"
        with open(timing_path, "w", encoding="utf-8") as f:
            json.dump(timing, f, indent=2, ensure_ascii=False)
        writer.flush()
        writer.close()
        log("generate", f"Timing written to {timing_path}")
        log("generate", f"Finished. Latest checkpoint at {latest_ckpt_path}")


if __name__ == "__main__":
    parsed_args = parse_args()
    trainer(parsed_args)
