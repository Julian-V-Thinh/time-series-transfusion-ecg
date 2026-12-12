from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import SplitConfig, build_dataset_split
from scripts._common import DEFAULT_RAW_DIR, DEFAULT_RUN_DIR, ensure_dir, write_json
from src.data.processing.preprocess import PreprocessConfig, preprocess_record_traced
from src.utils.utils import DEFAULT_LEAD_NAME, load_raw_record, resolve_lead


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: preprocess real MIT-BIH records (per-record, no leakage).")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_RUN_DIR / "preprocessed"))
    p.add_argument("--max-records", type=int, default=0, help="0 = all split records")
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
    p.add_argument("--lowcut", type=float, default=0.5)
    p.add_argument("--highcut", type=float, default=40.0)
    p.add_argument("--order", type=int, default=2)
    p.add_argument(
        "--norm-method",
        choices=["zscore", "robust_zscore"],
        default="robust_zscore",
        help="Per-record normalisation (default: robust z-score)",
    )
    p.add_argument("--clip-sigma", type=float, default=None)
    p.add_argument("--no-npy", action="store_true", help="Do not also write the legacy {record}.npy")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    cfg = PreprocessConfig(
        fs=args.fs,
        lowcut=args.lowcut,
        highcut=args.highcut,
        order=args.order,
        norm_method=args.norm_method,
        clip_sigma=args.clip_sigma,
    )

    split = build_dataset_split(SplitConfig())
    records = list(split.all_records())
    if args.max_records and args.max_records > 0:
        records = records[: args.max_records]

    report = {
        "stage": "preprocess",
        "raw_dir": str(raw_dir),
        "n_records": len(records),
        "config": {
            "lowcut": cfg.lowcut,
            "highcut": cfg.highcut,
            "order": cfg.order,
            "fs": cfg.fs,
            "norm_method": cfg.norm_method,
            "clip_sigma": cfg.clip_sigma,
            "lead": args.lead,
            "lead_fallback": bool(not args.no_lead_fallback),
        },
        "records": [],
    }
    for rec_id in records:
        signals, all_lead_names = load_raw_record(
            str(raw_dir), rec_id, dataset_name="mitdb", leads=None
        )
        selection = resolve_lead(
            all_lead_names, args.lead, allow_fallback=not args.no_lead_fallback
        )
        signal = np.asarray(signals)[:, [selection.index]]
        arr = np.asarray(signal, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"{rec_id}: expected (T, leads), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{rec_id}: contains NaN/Inf")
        if np.isclose(arr.std(), 0.0):
            raise ValueError(f"{rec_id}: flatline signal")

        result = preprocess_record_traced(
            arr,
            cfg,
            record_id=rec_id,
            lead=selection.index,
            lead_name=selection.name,
        )
        npz_out = out_dir / f"{rec_id}_preprocessed.npz"
        np.savez_compressed(
            npz_out,
            raw=result.raw,
            filtered=result.filtered,
            normalized=result.normalized,
        )
        (out_dir / f"{rec_id}_preprocess.json").write_text(
            json.dumps(result.metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if not args.no_npy:
            np.save(out_dir / f"{rec_id}.npy", result.normalized)

        report["records"].append(
            {
                "record_id": rec_id,
                **selection.as_dict(),
                "n_samples": int(result.normalized.shape[0]),
                "n_leads": int(result.normalized.shape[1]),
                "fs": args.fs,
                "norm_mean": float(result.stats.mean),
                "norm_std": float(result.stats.std),
                "norm_method": result.stats.method,
                "output_npz": str(npz_out),
            }
        )
        fallback_note = " (MLII fallback)" if selection.fallback else ""
        print(
            f"[preprocess] {rec_id}: lead={selection.name}[{selection.index}]{fallback_note} "
            f"T={result.normalized.shape[0]} leads={result.normalized.shape[1]} "
            f"{result.stats.method} mean={result.stats.mean:.4f} std={result.stats.std:.4f}"
        )

    write_json(out_dir / "preprocess_report.json", report)
    print(f"[preprocess] done. records={len(report['records'])} report={out_dir / 'preprocess_report.json'}")


if __name__ == "__main__":
    main()
