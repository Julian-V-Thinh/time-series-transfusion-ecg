#!/usr/bin/env python3
"""Unified CLI for the end-to-end ECG_TransFusion pipeline (WP1 -> WP5).

Subcommands:
  prepare   - Module 1 (WP1/WP2): Preprocess, R-peak detect, segment MIT-BIH DS1/DS2,
              and export canonical .npz files (ds1_full.npz, ds2_test.npz, DS2 slices).
  train     - Module 2 (WP3): Train Masked Conditional TransFusion on DS1_Full with
              Cosine diffusion, AdaLN-Zero, strict padding masks, EMA, and full resume.
  sample    - Module 2 (WP4): Generate Pool U (unconditional) and Pool C-Matched
              (conditional) synthetic ECG beat pools via DDIM-50.
  evaluate  - Module 3 (WP5): Evaluate generated pools across fidelity, spectral,
              clinical morphology, diversity, DS2-slice detection utility, and retrieval.
  verify    - Run self-contained offline end-to-end verification (synthetic MIT-BIH
              records -> prepare -> train -> resume -> sample -> evaluate).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import (
    DatasetSplit,
    SplitConfig,
    build_dataset_split,
)
from src.data.loader.bucket_dataset import load_ecg_beats_npz
from src.data.processing import PreprocessConfig
from src.data.segmentation.segmenter import (
    AdaptiveWindowConfig,
    FixedWindowConfig,
    RPeakConfig,
    SegmentationConfig,
    run_segmentation,
)
from src.data.segmentation.windowing.adaptive_rr import AdaptiveRRConfig
from src.evaluation.metrics.utility import DetectionUtility, RetrievalUtility
from src.evaluation.runner import evaluate_generation
from src.train.generate_cond_transfusion import (
    run_sanity_check,
    sample_transfusion,
    train_transfusion,
)

DEFAULT_FS = 360.0


def _build_windowing_cfg(args: argparse.Namespace):
    if args.windowing == "adaptive_rr":
        return AdaptiveWindowConfig(
            rr=AdaptiveRRConfig(
                fs=args.fs,
                fifo_k=args.fifo_k,
                min_len=args.min_len,
                max_len=args.max_len,
                guard_samples=args.guard_samples,
            )
        )
    if args.windowing == "b1a_fixed_512":
        return FixedWindowConfig(mode="rpeak_aligned", seq_len=512, r_peak_offset=180)
    if args.windowing == "b1b_single_beat_512":
        return FixedWindowConfig(
            mode="single_beat", seq_len=512, before=108, after=180, r_peak_offset=180
        )
    raise ValueError(f"Unsupported windowing preset: {args.windowing}")


def cmd_prepare(args: argparse.Namespace) -> Dict[str, Any]:
    if args.smoke:
        tr = tuple(args.smoke_train.split(",")) if args.smoke_train else ("101", "201")
        va = tuple(args.smoke_val.split(",")) if args.smoke_val else ("106",)
        te = tuple(args.smoke_test.split(",")) if args.smoke_test else ("100", "202", "232")
        split = DatasetSplit(train=tr, val=va, test=te, paced=())
    else:
        split = build_dataset_split(SplitConfig())
    cfg = SegmentationConfig(
        raw_data_dir=args.raw_dir,
        processed_root_dir=args.out_dir,
        split=split,
        lead=args.lead,
        preprocess=PreprocessConfig(
            fs=args.fs,
            norm_method=args.norm_method,
        ),
        rpeak=RPeakConfig(
            strategy=args.rpeak_strategy,
            checkpoint=args.cnn_checkpoint,
        ),
        windowing=_build_windowing_cfg(args),
        drop_unlabeled=not args.keep_unlabeled,
        save_cache=not args.no_cache,
        export_canonical_npz=True,
        smoke=args.smoke,
    )
    result = run_segmentation(cfg)
    print(
        json.dumps(
            {
                "output_dir": result["output_dir"],
                "counts": result["counts"],
                "canonical_files": (result.get("canonical_npz") or {}).get("files", {}),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return result


def _as_beat_list_2d(beats: List[np.ndarray]) -> List[np.ndarray]:
    out = []
    for b in beats:
        arr = np.asarray(b, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        out.append(arr)
    return out


def cmd_evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds2 = load_ecg_beats_npz(args.real_test)
    real_test_beats = _as_beat_list_2d(ds2["beats"])
    report: Dict[str, Any] = {"real_test": str(args.real_test), "pools": {}}

    if args.pool_u:
        pool_u = load_ecg_beats_npz(args.pool_u)
        fake_u_beats = _as_beat_list_2d(pool_u["beats"])
        report["pools"]["pool_u"] = evaluate_generation(
            real=real_test_beats,
            fake=fake_u_beats,
            fs=args.fs,
            output_dir=out_dir / "pool_u",
            max_samples=args.max_samples,
            clinical_max_samples=args.clinical_max_samples,
            save_visuals=not args.no_visuals,
            include_projection=not args.no_projection,
            include_dtw=args.include_dtw,
            include_prdc=True,
            include_discriminative=True,
            include_pearson=True,
            seed=args.seed,
        )

    if args.pool_c:
        pool_c = load_ecg_beats_npz(args.pool_c)
        fake_c_beats = _as_beat_list_2d(pool_c["beats"])
        report["pools"]["pool_c_matched"] = evaluate_generation(
            real=real_test_beats,
            fake=fake_c_beats,
            fs=args.fs,
            output_dir=out_dir / "pool_c_matched",
            max_samples=args.max_samples,
            clinical_max_samples=args.clinical_max_samples,
            save_visuals=not args.no_visuals,
            include_projection=not args.no_projection,
            include_dtw=args.include_dtw,
            include_prdc=True,
            include_discriminative=True,
            include_pearson=True,
            seed=args.seed,
        )

        if args.real_train:
            ds1 = load_ecg_beats_npz(args.real_train)
            ds1_beats = _as_beat_list_2d(ds1["beats"])
            ds2_rec_ids = ds2.get("record_ids")

            det_metric = DetectionUtility(abnormal_classes=(1,), seed=args.seed)
            det_res = det_metric.compute(
                ds1_real_x=ds1_beats,
                ds1_real_y=ds1["y_binary"],
                ds2_real_x=real_test_beats,
                ds2_real_y=ds2["y_binary"],
                synth_x=fake_c_beats,
                synth_y=pool_c["y_binary"],
                ds2_record_ids=ds2_rec_ids,
                include_tr_plus_s=True,
            )

            ks_valid = tuple(
                k for k in (1, 5, 10, 20) if k <= min(len(ds1_beats), len(fake_c_beats))
            )
            ret_res = None
            if ks_valid:
                ret_metric = RetrievalUtility(
                    ks=ks_valid,
                    max_queries=min(args.max_samples, len(real_test_beats)),
                    max_gallery=min(args.max_samples * 2, max(len(ds1_beats), len(fake_c_beats))),
                    seed=args.seed,
                )
                ret_res = ret_metric.compute(
                    ds2_x=real_test_beats,
                    ds2_y=ds2["y_binary"],
                    ds1_real_x=ds1_beats,
                    ds1_real_y=ds1["y_binary"],
                    synth_x=fake_c_beats,
                    synth_y=pool_c["y_binary"],
                )

            report["downstream"] = {
                "detection_ds2_slices": det_res,
                "retrieval_knn": ret_res,
            }

    summary_path = out_dir / "wp5_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[evaluate] Saved WP5 evaluation summary -> {summary_path}")
    return report


def _make_synthetic_mitbih_record(
    path: Path,
    *,
    fs: float = 360.0,
    n_beats: int = 36,
    hr_bpm: float = 72.0,
    abnormal_frac: float = 0.25,
    include_nonbeat_and_q: bool = True,
    seed: int = 0,
) -> None:
    """Create a realistic synthetic single-lead MLII ECG record (.npz) with annotations."""
    rng = np.random.default_rng(seed)
    rr_mean = int(round(fs * 60.0 / hr_bpm))
    total_len = (n_beats + 4) * rr_mean
    t = np.arange(total_len, dtype=np.float64)
    sig = 0.015 * rng.standard_normal(total_len)

    ann_samples: List[int] = []
    ann_symbols: List[str] = []

    cursor = rr_mean
    for i in range(n_beats):
        rr = int(np.clip(rng.normal(rr_mean, rr_mean * 0.05), int(0.45 * fs), int(1.35 * fs)))
        r = cursor + rr
        if r >= total_len - int(0.6 * fs):
            break
        cursor = r

        is_abn = rng.random() < abnormal_frac
        if include_nonbeat_and_q and i == 3:
            sym = "Q"
        elif is_abn:
            sym = "V" if rng.random() < 0.6 else "A"
        else:
            sym = "N"

        # Add P-QRS-T morphology around r
        def _gauss(center: float, amp: float, sigma_ms: float) -> None:
            sigma = max(1.0, (sigma_ms / 1000.0) * fs)
            lo = max(0, int(center - 4 * sigma))
            hi = min(total_len, int(center + 4 * sigma) + 1)
            idx = np.arange(lo, hi, dtype=np.float64)
            sig[lo:hi] += amp * np.exp(-0.5 * ((idx - center) / sigma) ** 2)

        if sym == "V":
            _gauss(r, 1.35, 22.0)
            _gauss(r + 0.045 * fs, -0.55, 20.0)
            _gauss(r + 0.24 * fs, -0.25, 45.0)
        else:
            _gauss(r - 0.16 * fs, 0.12, 22.0)
            _gauss(r - 0.032 * fs, -0.15, 8.0)
            _gauss(r, 1.25, 11.0)
            _gauss(r + 0.030 * fs, -0.25, 9.0)
            _gauss(r + 0.24 * fs, 0.30, 38.0)

        if include_nonbeat_and_q and i in (2, 7):
            # Co-located or near rhythm change annotation '+' to test beat-only search
            ann_samples.append(max(0, r - 2))
            ann_symbols.append("+")
        ann_samples.append(int(r))
        ann_symbols.append(sym)

    order = np.argsort(ann_samples, kind="stable")
    ann_samples_arr = np.asarray(ann_samples, dtype=np.int64)[order]
    ann_symbols_arr = np.asarray(ann_symbols, dtype=object)[order]

    np.savez_compressed(
        path,
        signal=sig.astype(np.float32)[:, None],
        sig_name=np.asarray(["MLII"], dtype=object),
        fs=np.float32(fs),
        ann_sample=ann_samples_arr,
        ann_symbol=ann_symbols_arr,
    )


def cmd_verify(args: argparse.Namespace) -> Dict[str, Any]:
    print("=== [1/2] Running Module 2 6-point Sanity Check ===")
    run_sanity_check(device_arg=args.device)

    print("\n=== [2/2] Running Full End-to-End Offline Pipeline Verification (WP1 -> WP5) ===")
    ctx = (
        tempfile.TemporaryDirectory(prefix="ecg_tf_verify_")
        if not args.work_dir
        else None
    )
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else Path(ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_dir = work_dir / "raw_mitbih"
        raw_dir.mkdir(parents=True, exist_ok=True)
        # Include 201 (DS1), 202 (DS2), 232 (DS2), and other DS1/DS2 records
        specs = [
            ("101", 72.0, 0.25, 101),
            ("201", 68.0, 0.30, 201),
            ("106", 76.0, 0.35, 106),
            ("100", 70.0, 0.25, 100),
            ("202", 64.0, 0.35, 202),
            ("232", 52.0, 0.40, 232),
        ]
        for rec_id, bpm, abn, seed in specs:
            _make_synthetic_mitbih_record(
                raw_dir / f"{rec_id}.npz",
                n_beats=40,
                hr_bpm=bpm,
                abnormal_frac=abn,
                include_nonbeat_and_q=True,
                seed=seed,
            )

        proc_dir = work_dir / "processed"
        prep_res = cmd_prepare(
            argparse.Namespace(
                raw_dir=str(raw_dir),
                out_dir=str(proc_dir),
                windowing="adaptive_rr",
                rpeak_strategy="detector",
                cnn_checkpoint=None,
                norm_method="zscore",
                lead="MLII",
                fs=DEFAULT_FS,
                fifo_k=4,
                min_len=144,
                max_len=540,
                guard_samples=18,
                val_size=1,
                seed=42,
                smoke=True,
                smoke_train="101,201",
                smoke_val="106",
                smoke_test="100,202,232",
                keep_unlabeled=False,
                no_cache=False,
            )
        )
        canonical = proc_dir / "canonical"
        ds1_npz = canonical / "ds1_full.npz"
        ds2_npz = canonical / "ds2_test.npz"
        assert ds1_npz.exists() and ds2_npz.exists(), "Canonical DS1/DS2 npz files missing!"

        run_dir = work_dir / "train_run"
        train_args = argparse.Namespace(
            data=str(ds1_npz),
            out_dir=str(run_dir),
            epochs=2,
            batch_size=16,
            grad_accum=2,
            lr=1e-3,
            weight_decay=1e-4,
            warmup_frac=0.2,
            grad_clip=1.0,
            ema_decay=0.95,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            max_seq_len=600,
            num_classes=2,
            label_dropout=0.20,
            no_r_ratio=False,
            timesteps=100,
            cosine_s=0.008,
            buckets="220,280,340,420",
            drop_last=False,
            num_workers=0,
            amp=False,
            save_every=1,
            log_every=1,
            resume=None,
            device=args.device,
            seed=42,
        )
        t1 = train_transfusion(train_args)
        assert t1["epochs_completed"] == 2

        # Verify checkpoint resume works seamlessly to epoch 3
        train_args.epochs = 3
        train_args.resume = t1["checkpoint"]
        t2 = train_transfusion(train_args)
        assert t2["epochs_completed"] == 3 and t2["global_step"] > t1["global_step"]

        sample_dir = work_dir / "samples"
        sample_res = sample_transfusion(
            argparse.Namespace(
                checkpoint=t2["checkpoint"],
                out_dir=str(sample_dir),
                pool="both",
                n_samples=32,
                match_ds1=False,
                class_prior=None,
                condition_data=None,
                ddim_steps=10,
                eta=0.0,
                cfg_scale=1.0,
                clip_x0=15.0,
                batch_size=16,
                use_raw_weights=False,
                device=args.device,
                seed=42,
            )
        )

        eval_dir = work_dir / "eval"
        eval_res = cmd_evaluate(
            argparse.Namespace(
                real_test=str(ds2_npz),
                real_train=str(ds1_npz),
                pool_u=str(sample_dir / "pool_u.npz"),
                pool_c=str(sample_dir / "pool_c_matched.npz"),
                out_dir=str(eval_dir),
                fs=DEFAULT_FS,
                max_samples=32,
                clinical_max_samples=16,
                no_visuals=False,
                no_projection=False,
                include_dtw=False,
                seed=42,
            )
        )

        summary = {
            "status": "PASSED",
            "prepare_counts": prep_res["counts"],
            "train_final_step": t2["global_step"],
            "train_final_loss": t2["final_masked_mse"],
            "pools_generated": list(sample_res["pools"].keys()),
            "pool_u_metric_count": len(eval_res["pools"]["pool_u"]["metrics"]),
            "pool_u_errors": eval_res["pools"]["pool_u"]["errors"],
            "ds2_slices_evaluated": list(
                eval_res["downstream"]["detection_ds2_slices"]["TRTR"].keys()
            ),
            "visuals_pool_u": len(eval_res["pools"]["pool_u"]["artifacts"]),
        }
        print("\n=== END-TO-END PIPELINE VERIFICATION SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary
    finally:
        if ctx is not None:
            ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ECG_TransFusion Unified Training & Evaluation Pipeline (WP1 -> WP5)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="WP1/WP2: Preprocess, segment, and export canonical .npz")
    p_prep.add_argument("--raw-dir", type=str, required=True, help="Directory with MIT-BIH WFDB or .npz records")
    p_prep.add_argument("--out-dir", type=str, required=True, help="Output directory for processed splits & canonical .npz")
    p_prep.add_argument("--windowing", choices=["adaptive_rr", "b1a_fixed_512", "b1b_single_beat_512"], default="adaptive_rr")
    p_prep.add_argument("--rpeak-strategy", choices=["detector", "ann", "cnn"], default="detector")
    p_prep.add_argument("--cnn-checkpoint", type=str, default=None)
    p_prep.add_argument("--norm-method", choices=["zscore", "robust_zscore"], default="zscore")
    p_prep.add_argument("--lead", type=str, default="MLII")
    p_prep.add_argument("--fs", type=float, default=DEFAULT_FS)
    p_prep.add_argument("--fifo-k", type=int, default=8)
    p_prep.add_argument("--min-len", type=int, default=144)
    p_prep.add_argument("--max-len", type=int, default=540)
    p_prep.add_argument("--guard-samples", type=int, default=18)
    p_prep.add_argument("--val-size", type=int, default=4)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--smoke", action="store_true")
    p_prep.add_argument("--smoke-train", type=str, default=None)
    p_prep.add_argument("--smoke-val", type=str, default=None)
    p_prep.add_argument("--smoke-test", type=str, default=None)
    p_prep.add_argument("--keep-unlabeled", action="store_true")
    p_prep.add_argument("--no-cache", action="store_true")

    # train
    p_tr = sub.add_parser("train", help="WP3: Train Masked Conditional TransFusion on DS1_Full")
    p_tr.add_argument("--data", type=str, required=True)
    p_tr.add_argument("--out-dir", type=str, required=True)
    p_tr.add_argument("--epochs", type=int, default=120)
    p_tr.add_argument("--batch-size", type=int, default=128)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--weight-decay", type=float, default=1e-4)
    p_tr.add_argument("--warmup-frac", type=float, default=0.05)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--ema-decay", type=float, default=0.999)
    p_tr.add_argument("--d-model", type=int, default=256)
    p_tr.add_argument("--nhead", type=int, default=8)
    p_tr.add_argument("--num-layers", type=int, default=6)
    p_tr.add_argument("--dim-feedforward", type=int, default=1024)
    p_tr.add_argument("--dropout", type=float, default=0.1)
    p_tr.add_argument("--max-seq-len", type=int, default=600)
    p_tr.add_argument("--num-classes", type=int, default=2)
    p_tr.add_argument("--label-dropout", type=float, default=0.20)
    p_tr.add_argument("--no-r-ratio", action="store_true")
    p_tr.add_argument("--timesteps", type=int, default=1000)
    p_tr.add_argument("--cosine-s", type=float, default=0.008)
    p_tr.add_argument("--buckets", type=str, default="220,280,340,420")
    p_tr.add_argument("--drop-last", action="store_true")
    p_tr.add_argument("--num-workers", type=int, default=2)
    p_tr.add_argument("--amp", action="store_true")
    p_tr.add_argument("--save-every", type=int, default=30)
    p_tr.add_argument("--save-last-every", type=int, default=1)
    p_tr.add_argument("--log-every", type=int, default=5)
    p_tr.add_argument("--resume", type=str, default=None)
    p_tr.add_argument("--auto-resume", action="store_true")
    p_tr.add_argument("--backup-dir", type=str, default=None)
    p_tr.add_argument("--device", type=str, default="auto")
    p_tr.add_argument("--seed", type=int, default=42)

    # sample
    p_sa = sub.add_parser("sample", help="WP4: Sample Pool U and Pool C-Matched via DDIM-50")
    p_sa.add_argument("--checkpoint", type=str, required=True)
    p_sa.add_argument("--out-dir", type=str, required=True)
    p_sa.add_argument("--pool", choices=["u", "c_matched", "both"], default="both")
    p_sa.add_argument("--n-samples", type=int, default=10000)
    p_sa.add_argument("--match-ds1", action="store_true")
    p_sa.add_argument("--class-prior", type=str, default=None)
    p_sa.add_argument("--condition-data", type=str, default=None)
    p_sa.add_argument("--ddim-steps", type=int, default=50)
    p_sa.add_argument("--eta", type=float, default=0.0)
    p_sa.add_argument("--cfg-scale", type=float, default=1.0)
    p_sa.add_argument("--clip-x0", type=float, default=15.0)
    p_sa.add_argument("--batch-size", type=int, default=256)
    p_sa.add_argument("--use-raw-weights", action="store_true")
    p_sa.add_argument("--device", type=str, default="auto")
    p_sa.add_argument("--seed", type=int, default=42)

    # evaluate
    p_ev = sub.add_parser("evaluate", help="WP5: Run fidelity, clinical, diversity & DS2-slice utility evaluation")
    p_ev.add_argument("--real-test", type=str, required=True, help="Path to ds2_test.npz")
    p_ev.add_argument("--real-train", type=str, default=None, help="Path to ds1_full.npz (for Detection/Retrieval utility)")
    p_ev.add_argument("--pool-u", type=str, default=None, help="Path to pool_u.npz")
    p_ev.add_argument("--pool-c", type=str, default=None, help="Path to pool_c_matched.npz")
    p_ev.add_argument("--out-dir", type=str, required=True)
    p_ev.add_argument("--fs", type=float, default=DEFAULT_FS)
    p_ev.add_argument("--max-samples", type=int, default=500)
    p_ev.add_argument("--clinical-max-samples", type=int, default=100)
    p_ev.add_argument("--no-visuals", action="store_true")
    p_ev.add_argument("--no-projection", action="store_true")
    p_ev.add_argument("--include-dtw", action="store_true")
    p_ev.add_argument("--seed", type=int, default=42)

    # verify
    p_ver = sub.add_parser("verify", help="Run full offline end-to-end pipeline verification")
    p_ver.add_argument("--device", type=str, default="auto")
    p_ver.add_argument("--work-dir", type=str, default=None)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "train":
        train_transfusion(args)
    elif args.command == "sample":
        sample_transfusion(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "verify":
        cmd_verify(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
