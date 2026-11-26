#!/usr/bin/env python3
"""Label generated ECG windows using the seq2seq beat-label model."""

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
from src.data.labeling.label_pipeline import label_synthetic_samples  # noqa: E402
from src.utils.logging_utils import log  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Override must be 'dotted.key=value', got {text!r}.")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--synthetic-path", required=True, help="Path to synthetic.npy")
    parser.add_argument("--output-dir", default=None, help="Run directory for label outputs (default: synthetic parent)")
    parser.add_argument("--set", dest="overrides", action="append", type=_parse_override, default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    update_config(cfg, args.overrides)

    synthetic_path = Path(args.synthetic_path).expanduser().resolve()
    if not synthetic_path.exists():
        raise FileNotFoundError(f"Synthetic data not found: {synthetic_path}")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else synthetic_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    log("label", f"Labeling {synthetic_path}")
    metadata, label_dir = label_synthetic_samples(cfg=cfg, synthetic_path=synthetic_path, output_dir=output_dir)
    summary = {"synthetic_path": str(synthetic_path), "label_dir": str(label_dir), "metadata": metadata}
    summary_path = output_dir / "label_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Label dir: {label_dir}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
