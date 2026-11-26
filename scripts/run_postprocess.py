#!/usr/bin/env python3
"""Postprocess generated ECG samples into evaluation/labeling layout."""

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
from src.data.processing.postprocessing import run_postprocessing  # noqa: E402
from src.utils.logging_utils import log  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Override must be 'dotted.key=value', got {text!r}.")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--input", default=None, help="Synthetic .npy/.pt path (default: <output-dir>/synthetic.npy)")
    parser.add_argument("--output-dir", required=True, help="Run directory containing/receiving synthetic artifacts")
    parser.add_argument("--set", dest="overrides", action="append", type=_parse_override, default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    update_config(cfg, args.overrides)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log("postprocess", f"Postprocessing in {output_dir}")
    processed, path = run_postprocessing(cfg=cfg, output_dir=output_dir)
    if processed is None or path is None:
        raise FileNotFoundError(f"No generated samples found in {output_dir}")

    summary = {"output_dir": str(output_dir), "synthetic_path": str(path), "shape": list(processed.shape)}
    summary_path = output_dir / "postprocess_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Postprocessed: {path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
