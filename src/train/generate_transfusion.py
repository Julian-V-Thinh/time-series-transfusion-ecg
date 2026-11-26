#!/usr/bin/env python
"""Train a 1D Transfusion diffusion model for ECG signal synthesis.

The script prepares (or reuses) segmented data, trains the diffusion model,
checkpoints it on graceful shutdown, and writes synthetic samples plus
evaluation artifacts to a timestamped experiment directory.

Note (Vietnamese): Huấn luyện mô hình khuếch tán Transfusion để tổng hợp tín hiệu ECG.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
from functools import partial

warnings.filterwarnings('ignore')

# W&B is intentionally disabled for this pipeline.
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
HAS_WANDB = False
wandb = None

curr_dir = Path(__file__).resolve()
root_dir = curr_dir.parents[2]

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from configs import load_config, normalize_config, update_config
from src.data.loader.ld_gen import load_data
from src.data.segmentation.seg_gen import segment
from src.evaluation.evl_gen import evaluate_training_step
from src.models.transfusion import TransEncoder, GaussianDiffusion1D
from src.utils.logging_utils import log
from src.utils.utils import load_checkpoint, save_checkpoint
from src.utils.wandb import check_nan, log_metrics, setup_wandb, watch_model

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
        sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
        log(
            "generate",
            f"Received {sig_name}; saving a checkpoint and exiting after the current step.",
            logging.WARNING,
        )
        self.stop_requested = True


def parse_args(argv=None):
    """Parse command-line arguments for Transfusion training.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments as an :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', choices=['mitdb', 'ptbxl', 'cinc'], default='mitdb', type=str)

    # model
    parser.add_argument('--beta_schedule', choices=['cosine', 'linear', 'quadratic', 'sigmoid'], default='cosine', type=str)
    parser.add_argument('--objective', choices=['pred_x0', 'pred_v', 'pred_noise'], default='pred_v', type=str)
    parser.add_argument('--loss_type', choices=['l1', 'l2'], default='l2', type=str)
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--opimizer', choices=['adam', 'adamW'], default='adamW', type=str)
    parser.add_argument('--n_head', default=8, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--num_of_layers', default=6, type=int)

    # hyperparams
    parser.add_argument('--training_epoch', default=5, type=int)
    parser.add_argument('--timesteps', default=1000, type=int)
    parser.add_argument('--seq_len', default=512, type=int)
    parser.add_argument('--features', default=1, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--log_every', default=10, type=int)
    parser.add_argument('--eval_every', default=50, type=int)

    # training
    parser.add_argument('--checkpoint', default='./checkpoints', type=str)
    parser.add_argument('--save_dir', default='./artifacts/experiments', type=str)
    parser.add_argument(
        '--output_dir', default=None, type=str,
        help='Canonical run directory used by the end-to-end pipeline',
    )
    parser.add_argument('--config', default=None, type=str)
    parser.add_argument('--resume_ckpt', default=None, type=str)
    parser.add_argument('--data_dir', default='./datasets/mitdb/1.0.0', type=str)
    parser.add_argument('--processed_dir', default=None, type=str)
    parser.add_argument('--segment', action='store_true', default=True)
    parser.add_argument('--no_segment', action='store_true', default=False)
    parser.add_argument('--max_train_batches', default=0, type=int,
                        help='Maximum number of batches per epoch (0 = unlimited)')
    parser.add_argument('--max_eval_samples', default=250, type=int,
                        help='Maximum number of samples used for final evaluation/sampling')
    parser.add_argument('--context_fid_checkpoint', default=None, type=str,
                        help='Pretrained Context-FID checkpoint path (fit TS2Vec only once)')

    return parser.parse_args(argv)




def _fit_sequence_length(data: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Pad or crop a ``(B, C, T)`` batch to the model's fixed sequence length."""
    if data.ndim == 2:
        data = data.unsqueeze(1)
    current = data.shape[-1]
    if current < seq_len:
        return F.pad(data, (0, seq_len - current))
    if current > seq_len:
        return data[..., :seq_len]
    return data


def trainer(cfg, args):
    """Train the diffusion model and write checkpoints, samples and metrics.

    Args:
        cfg: Preprocessing/data configuration describing the dataset.
        args: Parsed CLI arguments controlling the model, optimisation and I/O.

    Raises:
        ValueError: If no processed-data directory can be found.
    """
    killer = GracefulKiller()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    do_segment = not args.no_segment
    processed_path = args.processed_dir
    if do_segment and processed_path is None:
        segmenter = segment(cfg)
        _, _, processed_path = segmenter.run()
    elif processed_path is None:
        # Try to find the most recent processed run for this configuration.
        base = Path(cfg.segmentation_cfg.processed_root_dir) / cfg.segmentation_cfg.data_source
        if base.exists():
            candidates = sorted(
                [p for p in base.iterdir() if p.is_dir()],
                key=lambda x: x.stat().st_mtime,
            )
            if candidates:
                processed_path = str(candidates[-1])

    if processed_path is None:
        raise ValueError(
            "No processed-data path found. Provide --processed_dir or run with segmentation enabled."
        )

    loader_cfg = cfg.dataloader
    loader_cfg.batch_size = int(args.batch_size)
    train_loader, test_loader, metadata = load_data(
        args.dataset_name,
        processed_path,
        cfg=loader_cfg,
    )
    
    # For evaluation during training, use the test set as real evaluation data.
    # Adaptive windows may be ragged, so pad/crop every batch to seq_len first.
    real_eval_list = []
    for batch in test_loader:
        data = batch[0] if isinstance(batch, (tuple, list)) else batch
        real_eval_list.append(_fit_sequence_length(data, args.seq_len))
    real_eval_data = (
        torch.cat(real_eval_list, dim=0).cpu().numpy()
        if real_eval_list
        else np.empty((0, 1, args.seq_len), dtype=np.float32)
    )

    sampling_rate = metadata.get('fs', getattr(cfg.dataset_cfg, 'fs', 360))

    architecture = "transfusion"
    segment_method = getattr(cfg.windowing_cfg, 'method', 'hard_fixed')
    run_id = (
        f"{architecture}-{args.dataset_name}-{segment_method}-"
        f"{args.loss_type}-{args.beta_schedule}-len{args.seq_len}-{args.objective}"
    )

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        exp_dir = Path(args.resume_ckpt).parent.parent
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        exp_dir = Path(args.save_dir) / f"{timestamp}_{run_id}"

    ckpt_dir = exp_dir / "checkpoints"
    eval_dir = exp_dir / "eval_outputs"
    synth_dir = exp_dir / "synthetic_samples"
    for d in (ckpt_dir, eval_dir, synth_dir):
        d.mkdir(parents=True, exist_ok=True)

    wandb_run_id = os.environ.get("WANDB_RUN_ID") or run_id

    params_record = {
        "train_args": vars(args),
        "segment_method": segment_method,
        "sampling_rate": sampling_rate,
        "processed_path": str(processed_path),
        "wandb_run_id": wandb_run_id,
    }
    with open(exp_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(params_record, f, indent=2)

    writer = SummaryWriter(log_dir=str(exp_dir / "tb_logs"), comment=run_id, flush_secs=45)

    if HAS_WANDB:
        wb_run = setup_wandb(cfg, args, wandb_run_id, exp_dir, params_record)
    else:
        wb_run = type('Dummy', (), {'finish': lambda self, exit_code=0: None, 'summary': {}})()

    # Determine features from data
    features = args.features
    try:
        sample_batch = next(iter(train_loader))
        sb = sample_batch[0] if isinstance(sample_batch, (tuple, list)) else sample_batch
        if sb.ndim == 3:  # (B, C, L)
            features = sb.shape[1]
        elif sb.ndim == 2:  # (B, L)
            features = 1
    except Exception:
        pass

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
        objective=args.objective,
        loss_type=args.loss_type,
        beta_schedule=args.beta_schedule,
    ).to(device)

    if args.opimizer.lower() in ("adamw", "adam_w"):
        optimizer = torch.optim.AdamW(
            diffusion.parameters(), lr=args.lr, betas=(0.9, 0.99)
        )
    else:
        optimizer = torch.optim.Adam(
            diffusion.parameters(), lr=args.lr, betas=(0.9, 0.99)
        )


    if HAS_WANDB and os.environ.get("WANDB_WATCH_GRAD", "0") == "1":
        try:
            watch_model(diffusion)
        except Exception:
            pass

    last_ckpt_path = Path(args.resume_ckpt) if args.resume_ckpt else (ckpt_dir / "last.pt")
    start_epoch, best_ftd = load_checkpoint(last_ckpt_path, diffusion, optimizer, device=device)
    global_step = start_epoch * max(1, len(train_loader))

    try:
        for epoch in tqdm(range(start_epoch, args.training_epoch), initial=start_epoch, total=args.training_epoch):
            diffusion.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch in train_loader:
                data = batch[0] if isinstance(batch, (tuple, list)) else batch
                data = _fit_sequence_length(data, args.seq_len).to(
                    device, non_blocking=True
                )

                optimizer.zero_grad(set_to_none=True)
                loss = diffusion(data)
                if HAS_WANDB and check_nan(loss, global_step):
                    save_checkpoint(ckpt_dir / f"nan_dump_step{global_step}.pt", diffusion, optimizer, epoch, best_metric=best_ftd)
                    raise RuntimeError(f"NaN loss at global_step={global_step}")

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1

                if args.max_train_batches and num_batches >= args.max_train_batches:
                    break

                if global_step % 50 == 0:
                    writer.add_scalar("train/loss_step", loss.item(), global_step)
                    if HAS_WANDB:
                        log_metrics(global_step, {"loss_step": loss.item()}, prefix="train/")

                if killer.stop_requested:
                    save_checkpoint(ckpt_dir / "last.pt", diffusion, optimizer, epoch, best_metric=best_ftd)
                    writer.flush()
                    writer.close()
                    log(
                        "generate",
                        f"Saved state at epoch {epoch} to {ckpt_dir / 'last.pt'}; exiting safely.",
                    )
                    sys.exit(0)

            mean_loss = epoch_loss / max(1, num_batches)
            current_epoch = epoch + 1
            writer.add_scalar("train/loss", mean_loss, current_epoch)

            if current_epoch % args.log_every == 0 or current_epoch == 1:
                log(
                    "generate",
                    f"Epoch {current_epoch}/{args.training_epoch} - mean loss: {mean_loss:.6f}",
                )

            if current_epoch % args.eval_every == 0 or current_epoch == args.training_epoch:
                diffusion.eval()
                with torch.no_grad():
                    n_eval = min(len(real_eval_data), max(1, args.max_eval_samples))
                    if n_eval == 0:
                        continue
                    synth_tensor = diffusion.sample(batch_size=n_eval)
                    synth_np = synth_tensor.cpu().numpy()

                    # Canonical evaluation layout is (N, seq_len, features).
                    if (
                        synth_np.ndim == 3
                        and synth_np.shape[1] == features
                        and synth_np.shape[2] == args.seq_len
                    ):
                        synth_np_eval = np.transpose(synth_np, (0, 2, 1))
                    elif (
                        synth_np.ndim == 3
                        and synth_np.shape[2] == features
                        and synth_np.shape[1] == args.seq_len
                    ):
                        synth_np_eval = synth_np
                    elif synth_np.ndim == 2:
                        synth_np_eval = synth_np[:, :, np.newaxis]
                    else:
                        synth_np_eval = synth_np

                    np.save(synth_dir / f"synth_ep{current_epoch:04d}.npy", synth_np_eval)

                    # Prepare real eval data in same format
                    if real_eval_data.ndim == 3 and real_eval_data.shape[1] == features and real_eval_data.shape[2] == args.seq_len:
                        real_eval_formatted = np.transpose(real_eval_data[:n_eval], (0, 2, 1))
                    elif real_eval_data.ndim == 3 and real_eval_data.shape[2] == features and real_eval_data.shape[1] == args.seq_len:
                        real_eval_formatted = real_eval_data[:n_eval]
                    else:
                        real_eval_formatted = real_eval_data[:n_eval]
                        if real_eval_formatted.ndim == 2:
                            real_eval_formatted = real_eval_formatted[:, :, np.newaxis]

                try:
                    step_metrics = evaluate_training_step(
                        real=real_eval_formatted,
                        generated=synth_np_eval,
                        cfg=cfg,
                        output_dir=eval_dir,
                        step=current_epoch,
                    )
                    if HAS_WANDB:
                        log_metrics(current_epoch, step_metrics, prefix="eval/")
                    metric_values = step_metrics.get("metrics", {})
                    current_score = metric_values.get("compute_fft_mae", {}).get("value")
                    current_ftd = (
                        float(current_score)
                        if current_score is not None
                        else float("inf")
                    )
                    if current_ftd < best_ftd:
                        best_ftd = current_ftd
                        save_checkpoint(ckpt_dir / "best.pt", diffusion, optimizer, current_epoch, best_metric=best_ftd)
                        log("generate", f"New best FFT-MAE: {best_ftd:.4f} at epoch {current_epoch}")
                except Exception as e:
                    log("generate", f"Step evaluation at epoch {current_epoch} failed: {e}", logging.WARNING)

                save_checkpoint(ckpt_dir / "last.pt", diffusion, optimizer, current_epoch, best_metric=best_ftd)
                del synth_tensor, synth_np, synth_np_eval
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    except Exception:
        if (ckpt_dir / "last.pt").exists():
            log("generate", f"Latest checkpoint is available at {ckpt_dir / 'last.pt'}")
        raise

    save_checkpoint(ckpt_dir / f"{run_id}-final.pt", diffusion, optimizer, args.training_epoch, best_metric=best_ftd)

    if (ckpt_dir / "best.pt").exists():
        load_checkpoint(ckpt_dir / "best.pt", diffusion, device=device)

    diffusion.eval()
    try:
        with torch.no_grad():
            final_n = min(len(real_eval_data), max(1, args.max_eval_samples)) if len(real_eval_data) > 0 else 100
            final_samples = diffusion.sample(batch_size=final_n).cpu().numpy()
            if final_samples.ndim == 3 and final_samples.shape[1] == features and final_samples.shape[2] == args.seq_len:
                final_samples_out = np.transpose(final_samples, (0, 2, 1))
            elif final_samples.ndim == 3 and final_samples.shape[2] == args.seq_len:
                final_samples_out = final_samples
            else:
                final_samples_out = final_samples
            np.save(exp_dir / "final_best_synthetic.npy", final_samples_out)
            canonical_dir = Path(args.output_dir).resolve() if args.output_dir else exp_dir
            canonical_dir.mkdir(parents=True, exist_ok=True)
            np.save(canonical_dir / "synthetic.npy", final_samples_out)
            np.save(canonical_dir / "generated_samples.npy", final_samples_out)
    except Exception as e:
        log("generate", f"Final sampling/evaluation failed: {e}", logging.WARNING)

    writer.close()

    log("generate", f"All results and weights were saved to: {exp_dir}")
    return exp_dir


def run_training(cfg, args) -> Path:
    """Train the diffusion model and return its experiment directory."""
    return Path(trainer(cfg, args)).resolve()


if __name__ == "__main__":
    train_args = parse_args()
    train_cfg = normalize_config(load_config(train_args.config))
    overrides = {
        "dataset_cfg.dataset_name": train_args.dataset_name,
        "dataset_cfg.data_dir": train_args.data_dir,
        "windowing_cfg.seq_len": train_args.seq_len,
        "dataloader.batch_size": train_args.batch_size,
    }
    update_config(train_cfg, overrides)
    if train_args.output_dir:
        train_args.save_dir = str(Path(train_args.output_dir).parent)
    trainer(train_cfg, train_args)




    
