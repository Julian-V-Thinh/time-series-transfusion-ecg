from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import DEFAULT_TEST_RECORDS, DEFAULT_TRAIN_RECORDS, DEFAULT_VAL_RECORDS
from scripts._common import DEFAULT_RAW_DIR, DEFAULT_RUN_DIR, ensure_dir, write_json
from src.data.processing.preprocess import PreprocessConfig, preprocess_record
from src.utils.utils import load_raw_record


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: preprocess real MIT-BIH records (per-record, no leakage).")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_RUN_DIR / "preprocessed"))
    p.add_argument("--max-records", type=int, default=0, help="0 = all split records")
    p.add_argument("--lead", type=int, default=0, help="Lead index (0=MLII in MIT-BIH typical layout)")
    p.add_argument("--fs", type=float, default=360.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = ensure_dir(Path(args.output_dir))
    cfg = PreprocessConfig(fs=args.fs)

    records = list(DEFAULT_TRAIN_RECORDS + DEFAULT_VAL_RECORDS + DEFAULT_TEST_RECORDS)
    if args.max_records and args.max_records > 0:
        records = records[: args.max_records]

    report = {"stage": "preprocess", "raw_dir": str(raw_dir), "n_records": len(records), "records": []}
    for rec_id in records:
        signal, lead_names = load_raw_record(str(raw_dir), rec_id, dataset_name="mitdb", leads=[args.lead])
        arr = np.asarray(signal, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"{rec_id}: expected (T, leads), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{rec_id}: contains NaN/Inf")
        if np.isclose(arr.std(), 0.0):
            raise ValueError(f"{rec_id}: flatline signal")

        norm, stats = preprocess_record(arr, cfg)
        rec_out = out_dir / f"{rec_id}.npy"
        np.save(rec_out, norm.astype(np.float32))
        report["records"].append(
            {
                "record_id": rec_id,
                "lead_name": lead_names[0] if lead_names else str(args.lead),
                "n_samples": int(norm.shape[0]),
                "n_leads": int(norm.shape[1]),
                "fs": args.fs,
                "norm_mean": float(stats.mean),
                "norm_std": float(stats.std),
                "norm_method": stats.method,
                "min": float(norm.min()),
                "max": float(norm.max()),
                "output": str(rec_out),
            }
        )
        print(f"[preprocess] {rec_id}: T={norm.shape[0]} leads={norm.shape[1]} mean={stats.mean:.4f} std={stats.std:.4f}")

    write_json(out_dir / "preprocess_report.json", report)
    print(f"[preprocess] done. records={len(report['records'])} report={out_dir / 'preprocess_report.json'}")


if __name__ == "__main__":
    main()
