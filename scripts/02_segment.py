from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import DEFAULT_TEST_RECORDS, DEFAULT_TRAIN_RECORDS, DEFAULT_VAL_RECORDS, DatasetSplit, build_dataset_split, SplitConfig
from scripts._common import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR, write_json
from src.data.processing.preprocess import PreprocessConfig
from src.data.segmentation.seg_gen import FixedWindowConfig, SegmentationConfig, run_fixed_segmentation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: fixed-window segmentation on real MIT-BIH records.")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--lead", type=int, default=0)
    p.add_argument("--fs", type=float, default=360.0)
    p.add_argument("--max-records-per-split", type=int, default=0, help="Smoke option: limit records per split")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split = build_dataset_split(SplitConfig())
    if args.max_records_per_split and args.max_records_per_split > 0:
        n = args.max_records_per_split
        split = DatasetSplit(train=split.train[:n], val=split.val[:n], test=split.test[:n])

    cfg = SegmentationConfig(
        raw_data_dir=str(args.raw_dir),
        processed_root_dir=str(args.output_dir),
        split=split,
        preprocess=PreprocessConfig(fs=args.fs),
        windowing=FixedWindowConfig(seq_len=args.seq_len, stride=args.stride),
        lead=args.lead,
        dataset_name="mitdb",
        data_source="real",
        smoke=bool(args.max_records_per_split),
    )
    result = run_fixed_segmentation(cfg)
    write_json(Path(args.output_dir) / "segment_report.json", {"stage": "segment", **result})
    print(f"[segment] output={result['output_dir']}")
    for k, v in result["counts"].items():
        print(f"[segment] {k}: {v} windows")
    print(f"[segment] split: train={len(split.train)} val={len(split.val)} test={len(split.test)} records")


if __name__ == "__main__":
    main()
