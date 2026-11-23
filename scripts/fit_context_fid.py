#!/usr/bin/env python3
"""Pretrain the TS2Vec encoder and reference statistics for Context-FID.

Run this once on real ECG windows (for example ``artifacts/data/processed/.../train.npy``).
The resulting checkpoint is loaded automatically by every later
:func:`~src.evaluation.metrics.compute_context_fid` call, so evaluation no
longer refits TS2Vec on each run.

    python scripts/fit_context_fid.py --data artifacts/data/processed/real/run/train.npy
    python scripts/fit_context_fid.py --data real.npy --n_iters 600 --max_samples 2000

Note (Vietnamese): chay mot lan de huan luyen va luu checkpoint context-FID.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.evaluation.metrics.context_fid import (
    DEFAULT_CONTEXT_FID_PATH,
    ContextFID,
)
from src.utils.evaluation import _as_3d
from src.utils.logging_utils import log


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the pretraining script.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Real ECG windows (.npy) with shape (N, T, C).")
    parser.add_argument("--output", type=Path, default=DEFAULT_CONTEXT_FID_PATH,
                        help=f"Checkpoint path (default: {DEFAULT_CONTEXT_FID_PATH}).")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Cap the number of training windows (0 = all).")
    parser.add_argument("--output_dims", type=int, default=320)
    parser.add_argument("--hidden_dims", type=int, default=64)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--n_epochs", type=int, default=None)
    parser.add_argument("--n_iters", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temporal_unit", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Fit and save the Context-FID scorer.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, one on failure.
    """
    args = parse_args(argv)
    if not args.data.is_file():
        raise FileNotFoundError(f"Real ECG data not found: {args.data}")

    real = np.load(args.data, allow_pickle=True)
    real = _as_3d(real, "real")
    if args.max_samples > 0 and len(real) > args.max_samples:
        rng = np.random.default_rng(args.seed)
        real = real[rng.permutation(len(real))[: args.max_samples]]
    if len(real) == 0:
        raise ValueError(f"No ECG windows found in {args.data}")

    log("context_fid", f"Pretraining on {len(real)} windows from {args.data}")
    scorer = ContextFID.fit(
        real,
        output_dims=args.output_dims,
        hidden_dims=args.hidden_dims,
        depth=args.depth,
        n_epochs=args.n_epochs,
        n_iters=args.n_iters,
        batch_size=args.batch_size,
        lr=args.lr,
        temporal_unit=args.temporal_unit,
        device=args.device,
        eps=args.eps,
        seed=args.seed,
    )
    checkpoint = scorer.save(args.output)
    summary = {
        "checkpoint": str(checkpoint),
        "metadata": scorer.metadata,
        "config": scorer.config,
    }
    log("context_fid", json.dumps(summary, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
