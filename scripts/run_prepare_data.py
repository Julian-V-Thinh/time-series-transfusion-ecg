#!/usr/bin/env python3
"""Prepare data: preprocess raw ECG records and segment into windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.loader import load_config, update_config  # noqa: E402
from src.data.processing.preprocessing import preprocess_raw_dataset  # noqa: E402
from src.data.segmentation.seg_gen import run_segmentation  # noqa: E402
from src.utils.logging_utils import log  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Override must be 'dotted.key=value', got {text!r}.")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config path")
    parser.add_argument("--output-dir", default=None, help="Run/output directory")
    parser.add_argument("--max-records", type=int, default=0, help="Cap raw records (0 = all)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        type=_parse_override,
        default=[],
        help="Override dotted config key, e.g. --set windowing_cfg.method=rr_adaptive",
    )
    parser.add_argument("--skip-preprocess", action="store_true", help="Reuse existing preprocessed cache")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    update_config(cfg, args.overrides)

    run_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        Path(cfg.pipeline.get("output_root", "./artifacts/runs")).expanduser().resolve() / "prepare_data"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir = str(run_dir)
    cfg.pipeline.output_dir = str(run_dir)

    summary: dict[str, object] = {"run_dir": str(run_dir)}

    if args.skip_preprocess:
        preprocessed_dir = Path(cfg.segmentation_cfg.get("preprocessed_dir") or run_dir / "preprocessed")
        if not preprocessed_dir.exists():
            raise FileNotFoundError(f"--skip-preprocess set but no cache at {preprocessed_dir}")
        log("prepare", f"Reusing preprocessed cache: {preprocessed_dir}")
        summary["preprocessing"] = {"status": "skipped", "output_dir": str(preprocessed_dir)}
    else:
        preprocessed_dir = run_dir / "preprocessed"
        saved = preprocess_raw_dataset(cfg=cfg, output_dir=preprocessed_dir, max_records=args.max_records)
        summary["preprocessing"] = {"status": "ok", "n_records": len(saved), "output_dir": str(preprocessed_dir)}
        log("prepare", f"Preprocessed {len(saved)} records -> {preprocessed_dir}")

    cfg.segmentation_cfg.preprocessed_dir = str(preprocessed_dir)
    train, test, processed_dir = run_segmentation(cfg, max_records=args.max_records)
    summary["segmentation"] = {
        "status": "ok",
        "train_shape": list(getattr(train, "shape", ())),
        "test_shape": list(getattr(test, "shape", ())),
        "processed_dir": str(processed_dir),
    }
    log("prepare", f"Segmentation done -> {processed_dir}")

    summary_path = run_dir / "prepare_data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Processed data: {processed_dir}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
