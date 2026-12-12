from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import DatasetSplit, SplitConfig, build_dataset_split
from scripts._common import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR, write_json
from src.data.processing.preprocess import PreprocessConfig
from src.data.segmentation.seg_gen import (
    AdaptiveWindowConfig,
    FixedWindowConfig,
    RPeakConfig,
    SegmentationConfig,
    run_segmentation,
)
from src.utils.utils import DEFAULT_LEAD_NAME


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 2: fixed (R-peak-aligned) or adaptive RR-interval segmentation."
    )
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--method", choices=["fixed", "adaptive"], default="fixed")
    p.add_argument(
        "--lead",
        default=DEFAULT_LEAD_NAME,
        help=(
            "Lead index or name, resolved per record "
            f"(default: {DEFAULT_LEAD_NAME}; MIT-BIH lead order varies)"
        ),
    )
    p.add_argument(
        "--no-lead-fallback",
        action="store_true",
        help=f"Error instead of falling back to the first lead when {DEFAULT_LEAD_NAME} is absent",
    )
    p.add_argument("--fs", type=float, default=360.0)

    # Preprocessing (kept identical to stage 1 defaults).
    p.add_argument("--norm-method", choices=["zscore", "robust_zscore"], default="robust_zscore")
    p.add_argument("--clip-sigma", type=float, default=None)

    # Fixed windowing.
    p.add_argument(
        "--fixed-mode",
        choices=["rpeak_aligned", "hard", "single_beat"],
        default="rpeak_aligned",
    )
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--r-peak-offset", type=int, default=256)
    p.add_argument("--step-beats", type=int, default=2)
    # B1b single-beat baseline: 108 before + 180 after = 288, edge-padded to 512.
    p.add_argument("--before", type=int, default=108)
    p.add_argument("--after", type=int, default=180)

    # Adaptive windowing (WP2).
    p.add_argument("--adaptive-method", choices=["I", "II"], default="II")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--eta-l", type=float, default=0.5)
    p.add_argument("--eta-r", type=float, default=0.5)
    p.add_argument("--min-len", type=int, default=144)
    p.add_argument("--max-len", type=int, default=540)
    p.add_argument("--pause-cap", type=int, default=504)
    p.add_argument("--refine-half", type=int, default=18)
    p.add_argument("--no-refine-anchor", action="store_true")

    # R-peak provenance.
    p.add_argument("--rpeak-strategy", choices=["ann", "detector", "cnn"], default="ann")
    p.add_argument("--rpeak-checkpoint", default=None)
    p.add_argument("--rpeak-threshold", type=float, default=0.5)
    p.add_argument("--rpeak-device", default="cpu")
    p.add_argument("--rpeak-fallback", action="store_true")

    p.add_argument("--max-records-per-split", type=int, default=0, help="Smoke option: limit records per split")
    p.add_argument("--no-cache", action="store_true", help="Skip per-record signal cache")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split = build_dataset_split(SplitConfig())
    if args.max_records_per_split and args.max_records_per_split > 0:
        n = args.max_records_per_split
        split = DatasetSplit(
            train=split.train[:n],
            val=split.val[:n],
            test=split.test[:n],
            paced=split.paced[:n],
        )

    if args.method == "fixed":
        windowing = FixedWindowConfig(
            seq_len=args.seq_len,
            stride=args.stride,
            mode=args.fixed_mode,
            r_peak_offset=args.r_peak_offset,
            step_beats=args.step_beats,
            before=args.before,
            after=args.after,
        )
    else:
        windowing = AdaptiveWindowConfig(
            method=args.adaptive_method,
            K=args.K,
            eta_l=args.eta_l,
            eta_r=args.eta_r,
            min_len=args.min_len,
            max_len=args.max_len,
            pause_cap=args.pause_cap,
            refine_half=args.refine_half,
            refine_anchor=not args.no_refine_anchor,
        )

    cfg = SegmentationConfig(
        raw_data_dir=str(args.raw_dir),
        processed_root_dir=str(args.output_dir),
        split=split,
        preprocess=PreprocessConfig(
            fs=args.fs,
            norm_method=args.norm_method,
            clip_sigma=args.clip_sigma,
        ),
        windowing=windowing,
        rpeak=RPeakConfig(
            strategy=args.rpeak_strategy,
            checkpoint=args.rpeak_checkpoint,
            threshold=args.rpeak_threshold,
            device=args.rpeak_device,
            allow_fallback=bool(args.rpeak_fallback),
        ),
        lead=args.lead,
        lead_fallback=bool(not args.no_lead_fallback),
        dataset_name="mitdb",
        data_source="real",
        smoke=bool(args.max_records_per_split),
        save_cache=not args.no_cache,
    )
    result = run_segmentation(cfg)
    write_json(Path(args.output_dir) / "segment_report.json", {"stage": "segment", **result})
    print(f"[segment] method={args.method} output={result['output_dir']}")
    for k, v in result["counts"].items():
        print(f"[segment] {k}: {v} windows")
    print(
        f"[segment] split: train={len(split.train)} val={len(split.val)} "
        f"test={len(split.test)} paced={len(split.paced)} records"
    )


if __name__ == "__main__":
    main()
