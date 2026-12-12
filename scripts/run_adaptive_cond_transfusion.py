from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import (
    AAMI_MAP,
    DatasetSplit,
    SplitConfig,
    assert_training_uses_ds1_only,
    binary_label,
    build_dataset_split,
)
from scripts._common import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR, ensure_dir, write_json
from src.data.loader.loader_gen import ECGDataset, ECGGroupAwareBatchSampler, collate_pad
from src.data.processing.preprocessing import PreprocessConfig
from src.data.segmentation.seg_gen import (
    AdaptiveWindowConfig,
    FixedWindowConfig,
    RPeakConfig,
    SegmentationConfig,
    run_segmentation,
)
from src.evaluation.metrics.diversity import SpectralEntropy
from src.evaluation.metrics.fidelity import ACF, FFTMAE, MMD, PSD, RMSE
from src.evaluation.metrics.mathematical_primitives import KSTest
from src.evaluation.metrics.utils import flatten_metrics
from src.models.cond_transfusion import CosineDiffusion, MaskedConditionalTransFusion, TransFusionConfig
from src.utils.utils import DEFAULT_LEAD_NAME


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end: segmentation (fixed|adaptive) -> train cond_transfusion -> cheap eval."
    )
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument(
        "--processed-dir",
        default=str(ROOT / "artifacts/data/processed/fixed_rpeak/mitdb"),
        help="Output dir for segmentation artifacts.",
    )
    p.add_argument("--lead", default=DEFAULT_LEAD_NAME)
    p.add_argument("--fs", type=float, default=360.0)

    # Segmentation (default: fixed R-peak aligned)
    p.add_argument(
        "--segmentation",
        choices=["adaptive", "fixed"],
        default="fixed",
        help="Windowing family. 'fixed' uses FixedWindowConfig; 'adaptive' uses AdaptiveWindowConfig.",
    )
    # Fixed-window knobs
    p.add_argument("--fixed-mode", choices=["rpeak_aligned", "hard"], default="rpeak_aligned")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--stride", type=int, default=512, help="Only used when --fixed-mode hard.")
    p.add_argument("--r-peak-offset", type=int, default=256, help="Only used when --fixed-mode rpeak_aligned.")
    p.add_argument("--step-beats", type=int, default=2, help="Only used when --fixed-mode rpeak_aligned.")
    # Adaptive-window knobs
    p.add_argument("--adaptive-method", choices=["I", "II"], default="II")

    p.add_argument("--skip-segment", action="store_true", help="Reuse existing processed-dir.")
    p.add_argument("--max-records-per-split", type=int, default=0, help="Smoke option: limit records per split.")
    p.add_argument("--rpeak-strategy", choices=["ann", "detector", "cnn"], default="ann")

    # Training
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-groups", type=int, default=8, help="Only used for adaptive ragged batching.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--dim-feedforward", type=int, default=1024)
    p.add_argument("--max-train-batches", type=int, default=0, help="0 = all batches (full epoch).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Sampling / eval
    p.add_argument("--sample-steps", type=int, default=50, help="DDIM steps.")
    p.add_argument("--n-eval-samples", type=int, default=256, help="Number of real/fake windows for eval.")
    p.add_argument(
        "--output-dir",
        default=str(ROOT / "artifacts/runs/cond_transfusion_seg_e2e"),
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 1: segmentation (fixed OR adaptive)
# ---------------------------------------------------------------------------
def build_windowing_config(args: argparse.Namespace) -> FixedWindowConfig | AdaptiveWindowConfig:
    if args.segmentation == "fixed":
        return FixedWindowConfig(
            seq_len=args.seq_len,
            stride=args.stride,
            mode=args.fixed_mode,
            r_peak_offset=args.r_peak_offset,
            step_beats=args.step_beats,
        )
    return AdaptiveWindowConfig(method=args.adaptive_method)


def run_segmentation_stage(args: argparse.Namespace) -> dict[str, Any]:
    split = build_dataset_split(SplitConfig())
    # Validate the locked protocol: inner train/val come from DS1 and are
    # patient-disjoint from the locked DS2 test pool.
    assert_training_uses_ds1_only(split, allow_ds2=True)
    if args.max_records_per_split and args.max_records_per_split > 0:
        n = args.max_records_per_split
        split = DatasetSplit(
            train=split.train[:n],
            val=split.val[:n],
            test=split.test[:n],
            paced=split.paced[:n],
        )

    windowing = build_windowing_config(args)
    cfg = SegmentationConfig(
        raw_data_dir=str(args.raw_dir),
        processed_root_dir=str(args.processed_dir),
        split=split,
        preprocess=PreprocessConfig(fs=args.fs),
        windowing=windowing,
        rpeak=RPeakConfig(strategy=args.rpeak_strategy),
        lead=args.lead,
        lead_fallback=True,
        dataset_name="mitdb",
        data_source="real",
        smoke=bool(args.max_records_per_split),
        save_cache=True,
    )
    return run_segmentation(cfg)


# ---------------------------------------------------------------------------
# Labels / r_ratio derivation (works for both fixed and adaptive traces)
# ---------------------------------------------------------------------------
def _load_record_annotations(raw_dir: Path, record_id: str) -> tuple[np.ndarray, list[str]]:
    import wfdb

    ann = wfdb.rdann(str(raw_dir / str(record_id)), "atr")
    return np.asarray(ann.sample, dtype=np.int64), list(ann.symbol)


def build_labels_and_r_ratio(
    ds: ECGDataset, raw_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary labels and r_ratio.

    Prefers the per-beat fields persisted by the WP1/WP2 segmentation
    (``y_bin`` and ``r_ratio``) and falls back to annotation lookup for old
    artefacts.  Q / paced / non-beat annotations are dropped, not treated as
    abnormal.
    """
    ann_cache: dict[str, tuple[np.ndarray, list[str]]] = {}
    labels = np.zeros(len(ds), dtype=np.int64)
    r_ratios = np.full(len(ds), 0.5, dtype=np.float32)

    for i in range(len(ds)):
        trace = ds.get_trace(i)
        rec = str(trace.get("record_id", ""))

        persisted = trace.get("y_bin")
        if persisted not in (None, ""):
            labels[i] = int(float(persisted))
        elif rec:
            if rec not in ann_cache:
                try:
                    ann_cache[rec] = _load_record_annotations(raw_dir, rec)
                except Exception:
                    ann_cache[rec] = (np.empty(0, dtype=np.int64), [])
            samples, symbols = ann_cache[rec]
            if samples.size:
                start = int(float(trace.get("start_sample", 0)))
                end = int(float(trace.get("end_sample", start + 1)))
                in_win = (samples >= start) & (samples < end)
                win_labels = [
                    binary_label(sym)
                    for sym, ok in zip(symbols, in_win.tolist())
                    if ok
                ]
                labels[i] = 1 if any(v == 1 for v in win_labels) else 0

        persisted_r = trace.get("r_ratio")
        if persisted_r not in (None, ""):
            r_ratios[i] = float(persisted_r)
        else:
            start = int(float(trace.get("start_sample", 0)))
            end = int(float(trace.get("end_sample", start + 1)))
            length = max(int(float(trace.get("length", end - start))), 1)
            anchor = trace.get("anchor_rpeak", None)
            if anchor not in (None, "", -1, "-1"):
                anchor_i = int(float(anchor))
                if start <= anchor_i < end:
                    r_ratios[i] = float((anchor_i - start) / length)

    r_ratios = np.clip(r_ratios, 1e-3, 1.0 - 1e-3)
    return labels, r_ratios


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def make_adaptive_sampler(ds: ECGDataset, batch_size: int, num_groups: int, seed: int, shuffle: bool):
    return ECGGroupAwareBatchSampler(
        lengths=ds.get_lengths(),
        batch_size=batch_size,
        groups=ds.get_groups(),
        num_groups=num_groups,
        shuffle=shuffle,
        seed=seed,
        drop_last=False,
    )


def iter_train_batches(
    ds: ECGDataset,
    args: argparse.Namespace,
    epoch: int,
):
    """Yield (padded, lengths, indices) tuples.

    - adaptive: use the group-aware sampler so ragged windows are padded per batch.
    - fixed:    use a standard shuffled DataLoader (all windows share seq_len).
    """
    if ds.is_adaptive:
        sampler = make_adaptive_sampler(
            ds, args.batch_size, args.num_groups, args.seed + epoch, shuffle=True
        )
        for batch_indices in sampler:
            batch_x = [ds[int(i)] for i in batch_indices]
            padded, lengths = collate_pad(batch_x)
            yield padded, lengths, np.asarray(batch_indices, dtype=np.int64)
        return

    # fixed: preload into a tensor for fast shuffling
    idx = np.arange(len(ds))
    rng = np.random.default_rng(args.seed + epoch)
    rng.shuffle(idx)
    for start in range(0, len(idx), args.batch_size):
        batch_indices = idx[start : start + args.batch_size]
        batch_x = [ds[int(i)] for i in batch_indices]
        padded, lengths = collate_pad(batch_x)  # collate_pad handles fixed tensors too
        yield padded, lengths, batch_indices


def batch_to_model_inputs(
    padded: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor, r_ratios: torch.Tensor, device: torch.device
) -> dict[str, torch.Tensor]:
    x0 = padded.transpose(1, 2).contiguous().to(device)
    lengths = lengths.to(device=device, dtype=torch.long)
    y = labels.to(device=device, dtype=torch.long)
    r_ratio = r_ratios.to(device=device, dtype=torch.float32)
    positions = torch.arange(x0.size(1), device=device).unsqueeze(0)
    padding_mask = positions >= lengths.unsqueeze(1)
    return {"x0": x0, "lengths": lengths, "y": y, "r_ratio": r_ratio, "padding_mask": padding_mask}


@torch.no_grad()
def sample_synthetic(
    diffusion: CosineDiffusion,
    lengths: np.ndarray,
    labels: np.ndarray,
    r_ratios: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_steps: int,
    seed: int,
) -> list[np.ndarray]:
    diffusion.eval()
    out: list[np.ndarray] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    for start in range(0, len(lengths), batch_size):
        l = torch.as_tensor(lengths[start : start + batch_size], device=device, dtype=torch.long)
        y = torch.as_tensor(labels[start : start + batch_size], device=device, dtype=torch.long)
        rr = torch.as_tensor(r_ratios[start : start + batch_size], device=device, dtype=torch.float32)
        samples = diffusion.sample_ddim(
            lengths=l,
            y=y,
            r_ratio=rr,
            num_steps=num_steps,
            eta=0.0,
            cfg_scale=1.0,
            clip_x0=15.0,
            generator=gen,
        )
        for s in samples:
            out.append(s.detach().cpu().numpy().astype(np.float32))
    return out


def pad_to_fixed(windows: list[np.ndarray], max_len: int | None = None) -> np.ndarray:
    if not windows:
        raise ValueError("No windows to pad")
    normed: list[np.ndarray] = []
    for w in windows:
        a = np.asarray(w, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        elif a.ndim != 2:
            raise ValueError(f"Expected 1D/2D window, got {a.shape}")
        normed.append(a)
    c = int(normed[0].shape[-1])
    L = int(max_len or max(w.shape[0] for w in normed))
    out = np.zeros((len(normed), L, c), dtype=np.float32)
    for i, w in enumerate(normed):
        n = min(int(w.shape[0]), L)
        out[i, :n, :] = w[:n, :c]
    return out


def compute_cheap_metrics(real: np.ndarray, fake: np.ndarray, fs: float, seed: int) -> dict[str, float]:
    metrics: dict[str, Any] = {
        "mmd": MMD(max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "acf": ACF(max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "psd": PSD(fs=fs, max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "fft_mae": FFTMAE(max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "rmse": RMSE(max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "ks_test": KSTest(max_samples=min(len(real), len(fake), 256), seed=seed).compute(real, fake),
        "spectral_entropy": SpectralEntropy(fs=fs, max_samples=min(len(fake), 256), seed=seed).compute(fake),
    }
    return flatten_metrics(metrics)


def get_real_windows(ds: ECGDataset, indices: np.ndarray) -> list[np.ndarray]:
    """Return real windows as list of (L, C) arrays, works for fixed and adaptive."""
    out: list[np.ndarray] = []
    for i in indices:
        sample = ds[int(i)]
        arr = sample.detach().cpu().numpy() if isinstance(sample, torch.Tensor) else np.asarray(sample)
        # ds uses channel_first=True -> (C, L); metrics expect (L, C)
        if arr.ndim == 2 and arr.shape[0] == int(ds.num_leads):
            arr = arr.T
        out.append(arr.astype(np.float32))
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = ensure_dir(Path(args.output_dir))

    # 1) SEGMENT
    processed_dir = Path(args.processed_dir)
    has_data = (processed_dir / "train.npy").exists()
    if args.skip_segment and not has_data:
        raise FileNotFoundError(f"--skip-segment set but no data at {processed_dir}")
    if not args.skip_segment:
        print(
            f"[e2e] Stage 1/4: {args.segmentation} segmentation "
            f"(mode={args.fixed_mode if args.segmentation == 'fixed' else args.adaptive_method}) "
            f"-> {processed_dir}"
        )
        seg_result = run_segmentation_stage(args)
        write_json(out_dir / "segment_report.json", {"stage": "segment", **seg_result})
        print(f"[e2e] segmentation counts: {seg_result.get('counts', {})}")
    else:
        print(f"[e2e] Stage 1/4: reuse existing segmentation at {processed_dir}")

    # 2) LOAD
    print("[e2e] Stage 2/4: build loader + labels")
    ds_train = ECGDataset(processed_dir, split="train", channel_first=True)
    flags = ds_train.metadata.get("flags", {})
    print(
        f"[e2e] dataset.is_adaptive={ds_train.is_adaptive} n={len(ds_train)} "
        f"leads={ds_train.num_leads} | DS2 locked={flags.get('ds2_locked')} "
        f"record232={flags.get('record_232')}"
    )

    labels_all, rratio_all = build_labels_and_r_ratio(ds_train, Path(args.raw_dir))
    n_abn = int(labels_all.sum())
    lengths = ds_train.get_lengths()
    print(
        f"[e2e] train windows={len(ds_train)} abnormal={n_abn} normal={len(ds_train)-n_abn} "
        f"len[min/med/max]={int(lengths.min())}/{int(np.median(lengths))}/{int(lengths.max())}"
    )

    # 3) TRAIN
    print(f"[e2e] Stage 3/4: train MaskedConditionalTransFusion for {args.epochs} epoch(s) on {device}")
    config = TransFusionConfig(
        in_channels=int(ds_train.num_leads),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=0.1,
        max_seq_len=max(int(lengths.max()) + 16, 600),
        num_classes=2,
        label_dropout=0.20,
        use_r_ratio=True,
        timesteps=args.timesteps,
    )
    model = MaskedConditionalTransFusion(config).to(device)
    diffusion = CosineDiffusion(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    labels_t = torch.from_numpy(labels_all)
    rratio_t = torch.from_numpy(rratio_all)

    history: list[dict[str, Any]] = []
    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for padded, lengths_b, batch_indices in iter_train_batches(ds_train, args, epoch):
            y = labels_t[torch.from_numpy(batch_indices)]
            rr = rratio_t[torch.from_numpy(batch_indices)]
            inp = batch_to_model_inputs(padded, lengths_b, y, rr, device)

            optimizer.zero_grad(set_to_none=True)
            loss, stats = diffusion.compute_loss(
                x0=inp["x0"],
                lengths=inp["lengths"],
                padding_mask=inp["padding_mask"],
                y=inp["y"],
                r_ratio=inp["r_ratio"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1
            global_step += 1
            if global_step % 20 == 0 or n_batches == 1:
                print(
                    f"[train] epoch={epoch} step={global_step} batch={n_batches} "
                    f"loss={loss.item():.6f} valid_tokens={int(stats['valid_tokens'])} "
                    f"dropped={stats['dropped_frac']:.2f}"
                )
            if args.max_train_batches and n_batches >= args.max_train_batches:
                break

        mean_loss = epoch_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "mean_loss": mean_loss, "batches": n_batches})
        print(f"[train] epoch={epoch} done mean_loss={mean_loss:.6f} batches={n_batches}")

    train_seconds = time.time() - t0
    ckpt_path = out_dir / "cond_transfusion_ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "epoch": args.epochs,
            "history": history,
            "seed": args.seed,
            "segmentation": args.segmentation,
            "windowing": (
                {
                    "type": "fixed",
                    "mode": args.fixed_mode,
                    "seq_len": args.seq_len,
                    "stride": args.stride,
                    "r_peak_offset": args.r_peak_offset,
                    "step_beats": args.step_beats,
                }
                if args.segmentation == "fixed"
                else {"type": "adaptive", "method": args.adaptive_method}
            ),
        },
        ckpt_path,
    )
    print(f"[e2e] checkpoint saved: {ckpt_path}")

    # 4) SAMPLE + CHEAP EVAL
    print("[e2e] Stage 4/4: sample + cheap evaluation (no context-FID)")
    model.eval()
    rng = np.random.default_rng(args.seed)
    n_eval = min(args.n_eval_samples, len(ds_train))
    eval_idx = rng.choice(len(ds_train), size=n_eval, replace=False)

    real_windows = get_real_windows(ds_train, eval_idx)
    eval_lengths = lengths[eval_idx]
    eval_labels = labels_all[eval_idx]
    eval_rr = rratio_all[eval_idx]

    t_sample = time.time()
    fake_windows = sample_synthetic(
        diffusion=diffusion,
        lengths=eval_lengths,
        labels=eval_labels,
        r_ratios=eval_rr,
        device=device,
        batch_size=args.batch_size,
        num_steps=args.sample_steps,
        seed=args.seed + 999,
    )
    sample_seconds = time.time() - t_sample

    max_len = max(max(w.shape[0] for w in real_windows), max(w.shape[0] for w in fake_windows))
    real_arr = pad_to_fixed(real_windows, max_len=max_len)
    fake_arr = pad_to_fixed(fake_windows, max_len=max_len)

    metrics = compute_cheap_metrics(real_arr, fake_arr, fs=args.fs, seed=args.seed)
    metrics["sanity/real_mean"] = float(real_arr.mean())
    metrics["sanity/fake_mean"] = float(fake_arr.mean())
    metrics["sanity/real_std"] = float(real_arr.std())
    metrics["sanity/fake_std"] = float(fake_arr.std())
    metrics["sanity/n_eval"] = float(n_eval)
    metrics["sanity/mean_real_len"] = float(np.mean(eval_lengths))
    metrics["sanity/mean_fake_len"] = float(np.mean([w.shape[0] for w in fake_windows]))

    report = {
        "stage": "cond_transfusion_seg_e2e",
        "config": {
            "segmentation": args.segmentation,
            "fixed_mode": args.fixed_mode if args.segmentation == "fixed" else None,
            "adaptive_method": args.adaptive_method if args.segmentation == "adaptive" else None,
            "seq_len": args.seq_len if args.segmentation == "fixed" else None,
            "stride": args.stride if args.segmentation == "fixed" else None,
            "r_peak_offset": args.r_peak_offset if args.segmentation == "fixed" else None,
            "step_beats": args.step_beats if args.segmentation == "fixed" else None,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "timesteps": args.timesteps,
            "sample_steps": args.sample_steps,
            "max_train_batches": args.max_train_batches,
            "n_eval_samples": n_eval,
            "device": str(device),
            "seed": args.seed,
            "processed_dir": str(processed_dir),
            "raw_dir": str(args.raw_dir),
        },
        "data": {
            "is_adaptive": bool(ds_train.is_adaptive),
            "train_windows": len(ds_train),
            "abnormal_windows": n_abn,
            "normal_windows": len(ds_train) - n_abn,
            "len_min": int(lengths.min()),
            "len_median": int(np.median(lengths)),
            "len_max": int(lengths.max()),
        },
        "training": {
            "history": history,
            "train_seconds": train_seconds,
            "global_steps": global_step,
        },
        "evaluation": {
            "sample_seconds": sample_seconds,
            "metrics_note": "Cheap metrics only. No Context-FID. No expensive clinical validity pipeline.",
            "metrics": metrics,
        },
        "artifacts": {"checkpoint": str(ckpt_path)},
    }
    write_json(out_dir / "e2e_report.json", report)

    print("\n[e2e] DONE")
    print(f"  seg={args.segmentation} windows={len(ds_train)} abnormal={n_abn} steps={global_step} train_sec={train_seconds:.1f}")
    print(f"  eval_n={n_eval} sample_sec={sample_seconds:.1f}")
    print("  metrics (cheap):")
    for k, v in metrics.items():
        print(f"    - {k}: {v}")
    print(f"  report: {out_dir / 'e2e_report.json'}")


if __name__ == "__main__":
    main()
