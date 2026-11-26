#!/usr/bin/env python3
"""CLI entry point for the end-to-end ECG generation pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.loader import load_config, update_config  # noqa: E402
from src.pipeline import STAGES, Pipeline  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    """Parse a ``dotted.key=value`` CLI override."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(
            f"Override must be 'dotted.key=value', got {text!r}."
        )
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse pipeline CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML configuration file")
    parser.add_argument("--output-dir", default=None, help="Explicit run directory")
    parser.add_argument(
        "--stage",
        action="append",
        choices=list(STAGES),
        help="Run only these stages (repeatable); default is all stages",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Cap raw records used by preprocessing/segmentation (0 = all)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        type=_parse_override,
        default=[],
        help="Override a dotted config key, e.g. --set windowing_cfg.method=rr_adaptive",
    )
    parser.add_argument(
        "--print-summary",
        action="store_true",
        help="Print the full pipeline summary JSON at the end",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the pipeline and return a process exit code."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    update_config(cfg, args.overrides)

    pipeline = Pipeline(
        cfg=cfg,
        output_dir=args.output_dir,
        max_records=args.max_records,
    )
    summary = pipeline.run(stages=args.stage)
    if args.print_summary:
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"Pipeline summary: {summary.get('summary_path')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
