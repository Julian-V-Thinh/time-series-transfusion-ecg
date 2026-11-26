#!/usr/bin/env python3
"""Evaluate generated ECG samples against real held-out windows."""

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
from src.evaluation.evl_gen import evaluate_generation  # noqa: E402
from src.utils.logging_utils import log  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Override must be 'dotted.key=value', got {text!r}.")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config path")
    parser.add_argument("--real-path", required=True, help="Path to real test.npy")
    parser.add_argument("--synthetic-path", required=True, help="Path to synthetic.npy/generated_samples.npy")
    parser.add_argument("--output-dir", default=None, help="Directory for evaluation report")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap evaluated samples")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        type=_parse_override,
        default=[],
        help="Override dotted config key",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    update_config(cfg, args.overrides)
    if args.max_samples is not None:
        cfg.pipeline.evaluation_max_samples = int(args.max_samples)

    real_path = Path(args.real_path).expanduser().resolve()
    synthetic_path = Path(args.synthetic_path).expanduser().resolve()
    if not real_path.exists():
        raise FileNotFoundError(f"Real data not found: {real_path}")
    if not synthetic_path.exists():
        raise FileNotFoundError(f"Synthetic data not found: {synthetic_path}")

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else synthetic_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    log("evaluate", f"Evaluating synthetic={synthetic_path} vs real={real_path}")
    report = evaluate_generation(
        cfg=cfg,
        output_dir=output_dir,
        real_path=real_path,
        synthetic_path=synthetic_path,
    )

    report_path = output_dir / "evaluation_report.json"
    if not report_path.exists():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Evaluation report: {report.get('report_path', report_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
