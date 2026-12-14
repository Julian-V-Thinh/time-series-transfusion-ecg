
#!/usr/bin/env python3
"""Module 2 (WP3 + WP4): Training & DDIM-50 Sampling CLI for Masked Conditional TransFusion.

Fixes included over initial draft:
  1. Exact per-window gradient accumulation divisor (unbiased final partial accum window).
  2. GradScaler skipped-step guard (only advances LR scheduler, EMA, and global_step when
     optimizer.step() actually executed without overflow).
  3. Full resume state persistence (GradScaler state + Python/NumPy/PyTorch RNG states).
  4. Inter-bucket shuffled GlobalBucketBatchSampler (eliminating short-to-long epoch drift).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader.bucket_dataset import (  # noqa: E402
    DEFAULT_BUCKET_BOUNDARIES,
    ECGBeatDataset,
    EmpiricalConditionSampler,
    GlobalBucketBatchSampler,
    collate_variable_ecg,
    load_ecg_beats_npz,
    make_synthetic_ecg_smoke_dataset,
    save_ecg_beats_npz,
)
from src.models.cond_transfusion import (  # noqa: E402
    NULL_CLASS_ID,
    CosineDiffusion,
    ExponentialMovingAverage,
    MaskedConditionalTransFusion,
    TransFusionConfig,
)
from src.utils.utils import set_global_seed  # noqa: E402


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.005):
    warmup = max(int(warmup_steps), 1)
    total = max(int(total_steps), warmup + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(total - warmup, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def parse_boundaries(raw: str) -> Tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return tuple(sorted(vals)) if vals else DEFAULT_BUCKET_BOUNDARIES


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _mirror_file_atomic(src: Path, backup_dir: Optional[Path]) -> None:
    if backup_dir is None or not src.exists():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        dst = backup_dir / src.name
        tmp = backup_dir / f".{src.name}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception as exc:
        print(f"[WP3][WARN] Failed to mirror {src.name} to {backup_dir}: {exc}", flush=True)


def _atomic_torch_save(
    payload: Dict[str, Any],
    path: Path,
    backup_dir: Optional[Path] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _mirror_file_atomic(path, backup_dir)


def train_transfusion(args: argparse.Namespace) -> Dict[str, Any]:
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backup_dir_arg = getattr(args, "backup_dir", None)
    backup_dir = Path(backup_dir_arg) if backup_dir_arg else None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)

    save_last_every = max(int(getattr(args, "save_last_every", 1)), 0)
    auto_resume = bool(getattr(args, "auto_resume", False))

    dataset = ECGBeatDataset.from_npz(args.data)
    ds_summary = dataset.summary()
    boundaries = parse_boundaries(args.buckets)

    batch_sampler = GlobalBucketBatchSampler(
        lengths=dataset.lengths,
        batch_size=args.batch_size,
        boundaries=boundaries,
        drop_last=args.drop_last,
        shuffle=True,
        seed=args.seed,
    )
    bucket_info = batch_sampler.bucket_summary(
        global_max_len=max(int(dataset.lengths.max()), 512)
    )

    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_variable_ecg,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    max_seq_len = max(int(args.max_seq_len), int(dataset.lengths.max()) + 16)
    config = TransFusionConfig(
        in_channels=1,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_seq_len=max_seq_len,
        num_classes=args.num_classes,
        label_dropout=args.label_dropout,
        use_r_ratio=not args.no_r_ratio,
        timesteps=args.timesteps,
        cosine_s=args.cosine_s,
    )

    model = MaskedConditionalTransFusion(config).to(device)
    diffusion = CosineDiffusion(model).to(device)
    ema = ExponentialMovingAverage(model, decay=args.ema_decay)

    condition_bank = EmpiricalConditionSampler.from_dataset(
        dataset, num_classes=args.num_classes
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )

    grad_accum = max(int(args.grad_accum), 1)
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_frac * total_opt_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_cosine_lr_lambda(warmup_steps, total_opt_steps)
    )

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    resume_path: Optional[Path] = Path(args.resume) if getattr(args, "resume", None) else None
    if resume_path is None and auto_resume:
        local_last = out_dir / "checkpoint_last.pt"
        backup_last = (backup_dir / "checkpoint_last.pt") if backup_dir is not None else None
        if local_last.exists():
            resume_path = local_last
        elif backup_last is not None and backup_last.exists():
            resume_path = backup_last

    start_epoch = 0
    global_step = 0
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema.load_state_dict(ckpt["ema_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and ckpt["scaler_state"] is not None and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state"])
        _restore_rng_state(ckpt.get("rng_state"))
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        print(
            f"[WP3] Resumed from {resume_path} at epoch={start_epoch}, global_step={global_step}",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[WP3] Training MaskedConditionalTransFusion ({n_params:,} params) on {device}\n"
        f"      Dataset: {args.data} | n_beats={ds_summary['n_beats']} | "
        f"len=[{ds_summary['min_len']}, {ds_summary['max_len']}] (median={ds_summary['median_len']:.1f})\n"
        f"      Class counts: {ds_summary['class_counts']} | "
        f"Buckets: {bucket_info['n_active_buckets']} | "
        f"Padding waste: {bucket_info['bucketed_padding_waste_pct']:.2f}% "
        f"(vs naive {bucket_info['naive_padding_waste_pct']:.2f}%)\n"
        f"      Fixed schedule: epochs={args.epochs}, bs={args.batch_size}, "
        f"grad_accum={grad_accum}, lr={args.lr}, p_drop={args.label_dropout}, ema={args.ema_decay}\n"
        f"      Checkpointing: save_last_every={save_last_every}, save_every={args.save_every}, "
        f"auto_resume={auto_resume}, backup_dir={backup_dir}",
        flush=True,
    )

    history_path = out_dir / "train_history.csv"
    history_fields = [
        "epoch",
        "global_step",
        "masked_mse",
        "dropped_frac",
        "lr",
        "tokens_per_sec",
        "epoch_sec",
        "skipped_steps",
    ]
    history_rows: List[Dict[str, Any]] = []
    if start_epoch == 0 and not history_path.exists():
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_fields)
            writer.writeheader()
    elif start_epoch == 0 and resume_path is None:
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_fields)
            writer.writeheader()
    elif not history_path.exists():
        if backup_dir is not None and (backup_dir / "train_history.csv").exists():
            shutil.copy2(backup_dir / "train_history.csv", history_path)
        else:
            with history_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=history_fields)
                writer.writeheader()

    def _build_ckpt_payload(completed_epochs: int, interrupted: bool = False) -> Dict[str, Any]:
        return {
            "config": asdict(config),
            "model_state": model.state_dict(),
            "ema_state": ema.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            "rng_state": _capture_rng_state(),
            "epoch": int(completed_epochs),
            "global_step": int(global_step),
            "interrupted_mid_epoch": bool(interrupted),
            "condition_bank": condition_bank.to_dict(),
            "train_meta": {
                "data_path": str(args.data),
                "dataset_summary": ds_summary,
                "bucket_summary": bucket_info,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": grad_accum,
                "lr": args.lr,
                "ema_decay": args.ema_decay,
            },
        }

    # Graceful SIGINT / SIGTERM handling so Colab stop or runtime preemption saves checkpoint_last.pt
    stop_state = {"requested": False, "signal": None, "count": 0}
    prev_handlers: Dict[int, Any] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        stop_state["count"] += 1
        stop_state["requested"] = True
        stop_state["signal"] = signum
        sig_name = signal.Signals(signum).name if signum in signal.Signals._value2member_map_ else str(signum)
        if stop_state["count"] == 1:
            print(
                f"\n[WP3] Received {sig_name}: saving emergency checkpoint_last.pt after current batch "
                f"and exiting cleanly... (send again to force quit)",
                flush=True,
            )
        else:
            raise KeyboardInterrupt(f"Force quit on repeated {sig_name}")

    if is_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_stop_signal)
            except (ValueError, OSError):
                pass

    t_train_start = time.perf_counter()
    n_loader_batches = len(loader)
    completed_epochs = start_epoch
    stopped_early = False

    try:
        if start_epoch >= args.epochs:
            print(
                f"[WP3] Checkpoint already at epoch {start_epoch}/{args.epochs}; nothing left to train.",
                flush=True,
            )

        for epoch in range(start_epoch, args.epochs):
            t_ep = time.perf_counter()
            batch_sampler.set_epoch(epoch)
            model.train()
            diffusion.train()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss_sum = 0.0
            epoch_drop_sum = 0.0
            epoch_tokens = 0.0
            n_batches = 0
            epoch_skipped = 0
            nonfinite_warned = 0

            for step_idx, batch in enumerate(loader):
                # Exact divisor for current accumulation window (fixes final partial window bias)
                group_start = (step_idx // grad_accum) * grad_accum
                accum_divisor = min(grad_accum, max(1, n_loader_batches - group_start))

                x0 = batch["x0"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                padding_mask = batch["padding_mask"].to(device, non_blocking=True)
                y = batch["y"].to(device, non_blocking=True)
                r_ratio = batch["r_ratio"].to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    loss, stats = diffusion.compute_loss(
                        x0=x0,
                        lengths=lengths,
                        padding_mask=padding_mask,
                        y=y,
                        r_ratio=r_ratio,
                    )
                    scaled_loss = loss / float(accum_divisor)

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    epoch_skipped += 1
                    nonfinite_warned += 1
                    if nonfinite_warned <= 3:
                        print(
                            f"[WP3][WARN] Non-finite loss at epoch {epoch + 1} batch {step_idx + 1}; "
                            f"skipping micro-batch.",
                            flush=True,
                        )
                    continue

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                epoch_loss_sum += stats["loss"]
                epoch_drop_sum += stats["dropped_frac"]
                epoch_tokens += stats["valid_tokens"]
                n_batches += 1

                is_update_step = ((step_idx + 1) % grad_accum == 0) or (
                    (step_idx + 1) == n_loader_batches
                )
                if is_update_step:
                    step_skipped = False
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        step_skipped = scaler.get_scale() < scale_before
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        if torch.isfinite(grad_norm):
                            optimizer.step()
                        else:
                            step_skipped = True

                    optimizer.zero_grad(set_to_none=True)
                    if step_skipped:
                        epoch_skipped += 1
                    else:
                        scheduler.step()
                        ema.update(model)
                        global_step += 1

                if stop_state["requested"]:
                    stopped_early = True
                    last_path = out_dir / "checkpoint_last.pt"
                    payload = _build_ckpt_payload(completed_epochs=epoch, interrupted=True)
                    _atomic_torch_save(payload, last_path, backup_dir=backup_dir)
                    _mirror_file_atomic(history_path, backup_dir)
                    print(
                        f"[WP3] Emergency checkpoint saved -> {last_path} "
                        f"(completed_epochs={epoch}, global_step={global_step}, "
                        f"interrupted at epoch {epoch + 1} batch {step_idx + 1}/{n_loader_batches}).",
                        flush=True,
                    )
                    break

            if stopped_early:
                break

            completed_epochs = epoch + 1
            epoch_sec = time.perf_counter() - t_ep
            avg_mse = epoch_loss_sum / max(n_batches, 1)
            avg_drop = epoch_drop_sum / max(n_batches, 1)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            tok_per_sec = epoch_tokens / max(epoch_sec, 1e-6)

            row = {
                "epoch": completed_epochs,
                "global_step": global_step,
                "masked_mse": round(avg_mse, 6),
                "dropped_frac": round(avg_drop, 4),
                "lr": cur_lr,
                "tokens_per_sec": round(tok_per_sec, 1),
                "epoch_sec": round(epoch_sec, 2),
                "skipped_steps": epoch_skipped,
            }
            history_rows.append(row)
            with history_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=history_fields)
                writer.writerow(row)
                f.flush()
            _mirror_file_atomic(history_path, backup_dir)

            if completed_epochs == 1 or completed_epochs % args.log_every == 0 or completed_epochs == args.epochs:
                print(
                    f"  Epoch {completed_epochs:03d}/{args.epochs:03d} | "
                    f"Masked MSE={avg_mse:.5f} | p_drop_obs={avg_drop:.3f} | "
                    f"lr={cur_lr:.2e} | {tok_per_sec:,.0f} tok/s ({epoch_sec:.1f}s)",
                    flush=True,
                )

            should_save_last = (
                (save_last_every > 0 and completed_epochs % save_last_every == 0)
                or completed_epochs == args.epochs
            )
            should_save_periodic = (args.save_every > 0) and (completed_epochs % args.save_every == 0)
            if should_save_last or should_save_periodic:
                ckpt_payload = _build_ckpt_payload(completed_epochs=completed_epochs, interrupted=False)
                last_path = out_dir / "checkpoint_last.pt"
                _atomic_torch_save(ckpt_payload, last_path, backup_dir=backup_dir)
                if should_save_periodic and completed_epochs != args.epochs:
                    _atomic_torch_save(
                        ckpt_payload,
                        out_dir / f"checkpoint_ep{completed_epochs:03d}.pt",
                        backup_dir=backup_dir,
                    )
    except KeyboardInterrupt:
        stopped_early = True
        last_path = out_dir / "checkpoint_last.pt"
        payload = _build_ckpt_payload(completed_epochs=completed_epochs, interrupted=True)
        _atomic_torch_save(payload, last_path, backup_dir=backup_dir)
        _mirror_file_atomic(history_path, backup_dir)
        print(
            f"\n[WP3] KeyboardInterrupt caught: emergency checkpoint saved -> {last_path} "
            f"(completed_epochs={completed_epochs}, global_step={global_step}).",
            flush=True,
        )
    finally:
        if is_main_thread:
            for sig, handler in prev_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    total_sec = time.perf_counter() - t_train_start
    status = "interrupted" if stopped_early else "completed"
    summary = {
        "status": status,
        "checkpoint": str(out_dir / "checkpoint_last.pt"),
        "history_csv": str(history_path),
        "n_params": n_params,
        "epochs_completed": completed_epochs,
        "global_step": global_step,
        "final_masked_mse": history_rows[-1]["masked_mse"] if history_rows else None,
        "total_train_sec": round(total_sec, 2),
        "dataset_summary": ds_summary,
        "bucket_summary": bucket_info,
    }
    summary_path = out_dir / "train_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    _mirror_file_atomic(summary_path, backup_dir)
    print(
        f"[WP3] {status.capitalize()} in {total_sec:.1f}s (epochs_completed={completed_epochs}/{args.epochs}). "
        f"Latest checkpoint: {out_dir / 'checkpoint_last.pt'}",
        flush=True,
    )
    return summary


def _sample_single_pool(
    diffusion: CosineDiffusion,
    cond_dict: Dict[str, np.ndarray],
    batch_size: int,
    ddim_steps: int,
    eta: float,
    cfg_scale: float,
    clip_x0: Optional[float],
    device: torch.device,
    seed: int,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
    lengths_all = cond_dict["lengths"]
    r_ratio_all = cond_dict["r_ratio"]
    y_all = cond_dict["y"]
    n_total = len(lengths_all)

    sort_order = np.argsort(lengths_all, kind="stable")
    inv_order = np.empty_like(sort_order)
    inv_order[sort_order] = np.arange(n_total)

    lengths_sorted = lengths_all[sort_order]
    r_ratio_sorted = r_ratio_all[sort_order]
    y_sorted = y_all[sort_order]

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    beats_sorted: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        l_t = torch.from_numpy(lengths_sorted[start:end]).to(device=device, dtype=torch.long)
        r_t = torch.from_numpy(r_ratio_sorted[start:end]).to(device=device, dtype=torch.float32)
        y_t = torch.from_numpy(y_sorted[start:end]).to(device=device, dtype=torch.long)

        y_arg = None if bool((y_t == NULL_CLASS_ID).all().item()) else y_t
        batch_beats = diffusion.sample_ddim(
            lengths=l_t,
            y=y_arg,
            r_ratio=r_t,
            num_steps=ddim_steps,
            eta=eta,
            cfg_scale=cfg_scale if y_arg is not None else 1.0,
            clip_x0=clip_x0,
            generator=gen,
        )
        for b_tensor in batch_beats:
            beats_sorted.append(b_tensor.numpy().astype(np.float32, copy=False))

    elapsed = time.perf_counter() - t0
    beats_restored = [beats_sorted[int(inv_order[i])] for i in range(n_total)]
    return beats_restored, y_all.copy(), r_ratio_all.copy(), elapsed


def sample_transfusion(args: argparse.Namespace) -> Dict[str, Any]:
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = TransFusionConfig(**ckpt["config"])
    model = MaskedConditionalTransFusion(config).to(device)
    if args.use_raw_weights or "ema_state" not in ckpt:
        model.load_state_dict(ckpt["model_state"])
        weight_source = "raw_model"
    else:
        ema = ExponentialMovingAverage(model)
        ema.load_state_dict(ckpt["ema_state"])
        ema.copy_to(model)
        weight_source = "ema"

    model.eval()
    diffusion = CosineDiffusion(model).to(device)
    diffusion.eval()

    if "condition_bank" in ckpt:
        condition_bank = EmpiricalConditionSampler.from_dict(ckpt["condition_bank"])
    elif args.condition_data:
        ds = ECGBeatDataset.from_npz(args.condition_data)
        condition_bank = EmpiricalConditionSampler.from_dataset(ds, num_classes=config.num_classes)
    else:
        raise ValueError(
            "Checkpoint lacks `condition_bank` and `--condition-data` was not provided."
        )

    n_samples = len(condition_bank.lengths) if args.match_ds1 else int(args.n_samples)
    custom_prior = None
    if args.class_prior:
        custom_prior = [float(v.strip()) for v in args.class_prior.split(",") if v.strip()]

    pools_to_run = ["u", "c_matched"] if args.pool == "both" else [args.pool]
    manifest: Dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "weight_source": weight_source,
        "ddim_steps": args.ddim_steps,
        "eta": args.eta,
        "cfg_scale": args.cfg_scale,
        "clip_x0": args.clip_x0,
        "seed": args.seed,
        "n_samples_per_pool": n_samples,
        "ds1_natural_prior": [round(float(p), 6) for p in condition_bank.natural_prior],
        "pools": {},
    }

    for pool_name in pools_to_run:
        if pool_name == "u":
            cond = condition_bank.sample_pool_u(n_samples=n_samples, seed=args.seed)
            out_file = out_dir / "pool_u.npz"
            pool_cfg = 1.0
        elif pool_name == "c_matched":
            cond = condition_bank.sample_pool_c_matched(
                n_samples=n_samples,
                seed=args.seed + 1000,
                class_prior=custom_prior,
            )
            out_file = out_dir / "pool_c_matched.npz"
            pool_cfg = args.cfg_scale
        else:
            raise ValueError(f"Unsupported pool: {pool_name}")

        beats, y_arr, r_arr, elapsed = _sample_single_pool(
            diffusion=diffusion,
            cond_dict=cond,
            batch_size=args.batch_size,
            ddim_steps=args.ddim_steps,
            eta=args.eta,
            cfg_scale=pool_cfg,
            clip_x0=args.clip_x0,
            device=device,
            seed=args.seed + (0 if pool_name == "u" else 2000),
        )

        lengths_gen = np.asarray([len(b) for b in beats], dtype=np.int32)
        unique_y, counts_y = np.unique(y_arr, return_counts=True)
        class_counts = {int(k): int(v) for k, v in zip(unique_y, counts_y)}
        r_idx_est = np.round(r_arr * lengths_gen).astype(np.int32)

        pool_meta = {
            "pool": pool_name,
            "checkpoint": str(args.checkpoint),
            "weight_source": weight_source,
            "ddim_steps": args.ddim_steps,
            "eta": args.eta,
            "cfg_scale": pool_cfg,
            "seed": args.seed,
            "class_counts": class_counts,
        }
        save_ecg_beats_npz(
            path=out_file,
            beats=beats,
            y_binary=y_arr,
            r_idx=r_idx_est,
            r_ratio=r_arr,
            extra_meta=pool_meta,
        )

        beats_per_sec = n_samples / max(elapsed, 1e-6)
        manifest["pools"][pool_name] = {
            "path": str(out_file),
            "n_samples": n_samples,
            "class_counts": class_counts,
            "min_len": int(lengths_gen.min()),
            "median_len": float(np.median(lengths_gen)),
            "max_len": int(lengths_gen.max()),
            "elapsed_sec": round(elapsed, 2),
            "beats_per_sec": round(beats_per_sec, 2),
        }
        print(
            f"[WP4] Saved {pool_name} -> {out_file} | n={n_samples} | "
            f"classes={class_counts} | len=[{lengths_gen.min()}, {lengths_gen.max()}] | "
            f"{beats_per_sec:.1f} beats/s ({elapsed:.1f}s)"
        )

    manifest_path = out_dir / "sampling_manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run_sanity_check(device_arg: str = "auto") -> None:
    """6-point self-contained verification suite for Module 2."""
    set_global_seed(42)
    device = resolve_device(device_arg)
    print(f"=== Module 2 Sanity Check (device={device}) ===")

    cfg = TransFusionConfig()
    model = MaskedConditionalTransFusion(cfg).to(device)
    diffusion = CosineDiffusion(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 5_000_000, f"Unexpectedly small parameter count: {n_params}"
    print(
        f"[PASS 1/6] MaskedConditionalTransFusion instantiated: {n_params:,} params "
        f"(layers={cfg.num_layers}, d_model={cfg.d_model}, nhead={cfg.nhead}, T={cfg.timesteps})"
    )

    model.eval()
    B, L_max = 4, 320
    lengths = torch.tensor([144, 210, 285, 320], device=device, dtype=torch.long)
    positions = torch.arange(L_max, device=device).unsqueeze(0)
    padding_mask = positions >= lengths.unsqueeze(1)
    t = torch.tensor([10, 250, 600, 999], device=device, dtype=torch.long)
    y = torch.tensor([0, 1, NULL_CLASS_ID, 0], device=device, dtype=torch.long)
    r_ratio = torch.tensor([0.42, 0.39, 0.44, 0.41], device=device, dtype=torch.float32)

    orig_w = model.output_proj.weight.detach().clone()
    orig_b = model.output_proj.bias.detach().clone()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.02)
        torch.nn.init.normal_(model.output_proj.bias, std=0.02)

    x_clean = torch.randn((B, L_max, 1), device=device)
    x_clean = x_clean.masked_fill(padding_mask.unsqueeze(-1), 0.0)
    x_garbage = x_clean.clone()
    x_garbage[padding_mask.unsqueeze(-1)] = 1e6

    with torch.no_grad():
        out_clean = model(x_clean, t=t, lengths=lengths, y=y, r_ratio=r_ratio, padding_mask=padding_mask)
        out_garbage = model(x_garbage, t=t, lengths=lengths, y=y, r_ratio=r_ratio, padding_mask=padding_mask)

    valid_diff = (out_clean[~padding_mask] - out_garbage[~padding_mask]).abs().max().item()
    pad_max = out_garbage[padding_mask].abs().max().item()
    assert valid_diff == 0.0, f"Padding leakage detected on valid tokens: {valid_diff}"
    assert pad_max == 0.0, f"Non-zero output on padded tokens: {pad_max}"

    with torch.no_grad():
        model.output_proj.weight.copy_(orig_w)
        model.output_proj.bias.copy_(orig_b)
    print(
        f"[PASS 2/6] Padding-mask invariance verified: valid_max_diff={valid_diff:.1e}, "
        f"padded_output_max={pad_max:.1e}"
    )

    ds_adapt = make_synthetic_ecg_smoke_dataset(mode="adaptive", n_samples=256, seed=42)
    sampler_adapt = GlobalBucketBatchSampler(ds_adapt.lengths, batch_size=32, seed=42)
    binfo_adapt = sampler_adapt.bucket_summary(global_max_len=540)
    loader_adapt = DataLoader(ds_adapt, batch_sampler=sampler_adapt, collate_fn=collate_variable_ecg)
    first_batch_adapt = next(iter(loader_adapt))
    assert first_batch_adapt["x0"].ndim == 3 and first_batch_adapt["x0"].shape[-1] == 1
    assert int(first_batch_adapt["padding_mask"].shape[1]) == int(first_batch_adapt["lengths"].max().item())

    ds_fixed = make_synthetic_ecg_smoke_dataset(mode="fixed512", n_samples=128, seed=42)
    sampler_fixed = GlobalBucketBatchSampler(ds_fixed.lengths, batch_size=32, seed=42)
    binfo_fixed = sampler_fixed.bucket_summary(global_max_len=512)
    assert binfo_fixed["n_active_buckets"] == 1
    assert binfo_fixed["bucketed_padding_waste_pct"] == 0.0
    print(
        f"[PASS 3/6] Bucketing verified: Adaptive RR active_buckets={binfo_adapt['n_active_buckets']}, "
        f"padding_waste={binfo_adapt['bucketed_padding_waste_pct']:.2f}% "
        f"(vs naive-540 {binfo_adapt['naive_padding_waste_pct']:.2f}%) | "
        f"Fixed-512 active_buckets={binfo_fixed['n_active_buckets']}, "
        f"padding_waste={binfo_fixed['bucketed_padding_waste_pct']:.2f}%"
    )

    model.train()
    diffusion.train()
    drop_rates = []
    for batch in loader_adapt:
        _, st = diffusion.compute_loss(
            x0=batch["x0"].to(device),
            lengths=batch["lengths"].to(device),
            padding_mask=batch["padding_mask"].to(device),
            y=batch["y"].to(device),
            r_ratio=batch["r_ratio"].to(device),
        )
        drop_rates.append(st["dropped_frac"])
    mean_drop = float(np.mean(drop_rates))
    assert 0.08 <= mean_drop <= 0.35, f"Unexpected empirical label dropout rate: {mean_drop}"
    print(f"[PASS 4/6] Label dropout active: target={cfg.label_dropout:.2f}, observed_mean={mean_drop:.3f}")

    small_cfg = TransFusionConfig(
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.0,
        max_seq_len=600,
    )
    small_model = MaskedConditionalTransFusion(small_cfg).to(device)
    small_diff = CosineDiffusion(small_model).to(device)
    ema = ExponentialMovingAverage(small_model, decay=0.95)
    opt = torch.optim.AdamW(small_model.parameters(), lr=3e-3, weight_decay=0.0)

    mini_batch = collate_variable_ecg([ds_adapt[i] for i in range(16)])
    x0_mb = mini_batch["x0"].to(device)
    len_mb = mini_batch["lengths"].to(device)
    mask_mb = mini_batch["padding_mask"].to(device)
    y_mb = mini_batch["y"].to(device)
    r_mb = mini_batch["r_ratio"].to(device)

    small_model.train()
    small_diff.train()
    losses = []
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss, _ = small_diff.compute_loss(
            x0=x0_mb, lengths=len_mb, padding_mask=mask_mb, y=y_mb, r_ratio=r_mb
        )
        assert torch.isfinite(loss), "Encountered non-finite Masked MSE loss!"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(small_model.parameters(), 1.0)
        opt.step()
        ema.update(small_model)
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Mini-overfit loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(
        f"[PASS 5/6] Mini-overfit Masked MSE converged: step1={losses[0]:.4f} -> step30={losses[-1]:.4f} "
        f"(EMA tracked {len(ema.shadow)} tensors)"
    )

    cond_bank = EmpiricalConditionSampler.from_dataset(ds_adapt, num_classes=2)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "smoke_ckpt.pt"
        torch.save(
            {
                "config": asdict(small_cfg),
                "model_state": small_model.state_dict(),
                "ema_state": ema.state_dict(),
                "condition_bank": cond_bank.to_dict(),
            },
            ckpt_path,
        )
        sample_args = argparse.Namespace(
            checkpoint=str(ckpt_path),
            out_dir=str(tmp / "samples"),
            pool="both",
            n_samples=16,
            match_ds1=False,
            class_prior=None,
            condition_data=None,
            ddim_steps=50,
            eta=0.0,
            cfg_scale=1.0,
            clip_x0=15.0,
            batch_size=8,
            use_raw_weights=False,
            device=device_arg,
            seed=123,
        )
        manifest = sample_transfusion(sample_args)

        loaded_u = load_ecg_beats_npz(tmp / "samples" / "pool_u.npz")
        loaded_c = load_ecg_beats_npz(tmp / "samples" / "pool_c_matched.npz")
        assert len(loaded_u["beats"]) == 16 and len(loaded_c["beats"]) == 16
        assert bool((loaded_u["y_binary"] == NULL_CLASS_ID).all())
        assert set(np.unique(loaded_c["y_binary"]).tolist()).issubset({0, 1})
        assert all(np.isfinite(b).all() for b in loaded_u["beats"])
        assert all(np.isfinite(b).all() for b in loaded_c["beats"])
        assert all(len(b) == int(L) for b, L in zip(loaded_u["beats"], loaded_u["lengths"]))
        assert all(len(b) == int(L) for b, L in zip(loaded_c["beats"], loaded_c["lengths"]))

    print(
        f"[PASS 6/6] DDIM-50 Pool U & Pool C-Matched + .npz round-trip verified: "
        f"Pool U len=[{manifest['pools']['u']['min_len']}, {manifest['pools']['u']['max_len']}], "
        f"Pool C-Matched classes={manifest['pools']['c_matched']['class_counts']}"
    )
    print("=== ALL 6 MODULE 2 SANITY CHECKS PASSED ===")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Module 2 (WP3+WP4): Masked Conditional TransFusion Training & DDIM-50 Sampling"
    )
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run self-contained 6-point verification suite without needing MIT-BIH data.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for --sanity-check (auto, cpu, cuda).",
    )

    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="WP3: Train Masked Conditional TransFusion on full DS1.")
    p_train.add_argument("--data", type=str, required=True, help="Path to DS1 .npz file from Module 1.")
    p_train.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & logs.")
    p_train.add_argument("--epochs", type=int, default=120)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--grad-accum", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=2e-4)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--warmup-frac", type=float, default=0.05)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--ema-decay", type=float, default=0.999)
    p_train.add_argument("--d-model", type=int, default=256)
    p_train.add_argument("--nhead", type=int, default=8)
    p_train.add_argument("--num-layers", type=int, default=6)
    p_train.add_argument("--dim-feedforward", type=int, default=1024)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--max-seq-len", type=int, default=600)
    p_train.add_argument("--num-classes", type=int, default=2)
    p_train.add_argument("--label-dropout", type=float, default=0.20)
    p_train.add_argument("--no-r-ratio", action="store_true")
    p_train.add_argument("--timesteps", type=int, default=1000)
    p_train.add_argument("--cosine-s", type=float, default=0.008)
    p_train.add_argument("--buckets", type=str, default="220,280,340,420")
    p_train.add_argument("--drop-last", action="store_true")
    p_train.add_argument("--num-workers", type=int, default=2)
    p_train.add_argument("--amp", action="store_true")
    p_train.add_argument("--save-every", type=int, default=30)
    p_train.add_argument("--save-last-every", type=int, default=1)
    p_train.add_argument("--log-every", type=int, default=5)
    p_train.add_argument("--resume", type=str, default=None)
    p_train.add_argument("--auto-resume", action="store_true")
    p_train.add_argument("--backup-dir", type=str, default=None)
    p_train.add_argument("--device", type=str, default="auto")
    p_train.add_argument("--seed", type=int, default=42)

    p_sample = sub.add_parser("sample", help="WP4: Sample Pool U and/or Pool C-Matched via DDIM-50.")
    p_sample.add_argument("--checkpoint", type=str, required=True)
    p_sample.add_argument("--out-dir", type=str, required=True)
    p_sample.add_argument("--pool", type=str, choices=["u", "c_matched", "both"], default="both")
    p_sample.add_argument("--n-samples", type=int, default=10000)
    p_sample.add_argument("--match-ds1", action="store_true")
    p_sample.add_argument("--class-prior", type=str, default=None)
    p_sample.add_argument("--condition-data", type=str, default=None)
    p_sample.add_argument("--ddim-steps", type=int, default=50)
    p_sample.add_argument("--eta", type=float, default=0.0)
    p_sample.add_argument("--cfg-scale", type=float, default=1.0)
    p_sample.add_argument("--clip-x0", type=float, default=15.0)
    p_sample.add_argument("--batch-size", type=int, default=256)
    p_sample.add_argument("--use-raw-weights", action="store_true")
    p_sample.add_argument("--device", type=str, default="auto")
    p_sample.add_argument("--seed", type=int, default=42)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.sanity_check:
        run_sanity_check(device_arg=args.device)
        return

    if args.command == "train":
        train_transfusion(args)
    elif args.command == "sample":
        sample_transfusion(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

