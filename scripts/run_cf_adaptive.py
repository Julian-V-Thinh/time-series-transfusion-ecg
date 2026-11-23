#!/usr/bin/env python
"""Run the CF adaptive-windowing flow: checkpoint -> segmenter -> critical-point scoring.

Example:
    python scripts/run_cf_adaptive.py --records 100 101 \
        --checkpoint artifacts/beatcnn/cnn_fold0.pt
    python scripts/run_cf_adaptive.py --records 100 --arch paper --max_samples 120000

This script is normally invoked by the ``adaptive`` stage of the BeatCNN
pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.data import MITBIHDataset
from src.data.loader.loader_cf import load_record
from src.data.segmentation.windowing.adwin import AdaptiveWindowSegmenter
from src.evaluation.evl_clf import score_record
from src.models.beatcnn import ARCH_CHOICES, build_model, load_checkpoint
from src.utils.logging_utils import log
from src.utils.scores import CNNBeatScorer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for adaptive CF evaluation.

    Returns:
        Parsed arguments namespace.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default="datasets/mitdb/1.0.0")
    ap.add_argument("--records", nargs="*", default=["100", "101", "103"])
    ap.add_argument("--checkpoint", default=None, help="cnn_fold*.pt (recommended)")
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="paper")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0,
                    help="truncate signals (0 = use all samples)")
    ap.add_argument("--tol_ms", type=int, nargs="*", default=[25, 50, 75])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="path to the result JSON file")
    return ap.parse_args()


def resolve_device(name: str) -> torch.device:
    """Resolve a device name, mapping ``auto`` to CUDA when available.

    Args:
        name: Device name such as ``cpu``, ``cuda`` or ``auto``.

    Returns:
        Selected :class:`torch.device`.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_model(args: argparse.Namespace, device: torch.device):
    """Load a BeatCNN from a checkpoint or build a randomly initialized model.

    Args:
        args: Parsed CLI arguments containing ``checkpoint`` and ``arch``.
        device: Device on which to place the model.

    Returns:
        The model in evaluation mode on ``device``.
    """
    if args.checkpoint:
        model = load_checkpoint(args.checkpoint, map_location="cpu")
    else:
        log(
            "cf-adaptive",
            f"No --checkpoint provided; using a randomly initialized {args.arch} "
            "model (smoke test only; results are not meaningful).",
            logging.WARNING,
        )
        model = build_model(args.arch)
    return model.to(device).eval()


def main() -> int:
    """Score adaptive windows against MIT-BIH annotations for each record.

    Returns:
        Zero after all requested records have been processed.
    """
    args = parse_args()
    device = resolve_device(args.device)
    model = load_model(args, device)
    scorer = CNNBeatScorer(model, device)
    fs = int(MITBIHDataset().fs)
    segmenter = AdaptiveWindowSegmenter(scorer, fs=fs)

    records: List[str] = list(args.records)
    results: Dict[str, Any] = {}
    agg = {"annotated": 0, "detected": 0, "tol": {int(ms): {"TP": 0, "FP": 0} for ms in args.tol_ms}}

    for rec_id in records:
        sig, cps = load_record(rec_id, args.data_dir, channel=args.channel)
        if args.max_samples and len(sig) > args.max_samples:
            sig = sig[: args.max_samples]
            cps = cps[cps < args.max_samples]
        seg = segmenter.segment(sig)
        sc = score_record(seg.critical_points, cps, fs=fs, tol_ms=tuple(args.tol_ms))

        results[rec_id] = {
            "score": sc,
            "segments_I": len(seg.segments_I),
            "segments_II": len(seg.segments_II),
            "critical_points": len(seg.critical_points),
            "final_omega": seg.omega_trace[-1] if seg.omega_trace else None,
        }
        agg["annotated"] += sc["annotated"]
        agg["detected"] += sc["detected"]
        for ms in args.tol_ms:
            agg["tol"][int(ms)]["TP"] += sc[ms]["TP"]
            agg["tol"][int(ms)]["FP"] += sc[ms]["FP"]

        log(
            "cf-adaptive",
            f"Record {rec_id}: annotated={sc['annotated']:5d} detected={sc['detected']:5d} "
            + "  ".join(
                f"{ms}ms:TP={sc[ms]['TP']},ACC={sc[ms]['ACC']:.1f},P+={sc[ms]['Pplus']:.1f}"
                for ms in args.tol_ms
            ),
        )

    summary = {
        "annotated": agg["annotated"],
        "detected": agg["detected"],
        "tol": {
            int(ms): {
                "TP": v["TP"],
                "FP": v["FP"],
                "ACC": 100 * v["TP"] / max(agg["annotated"], 1),
                "Pplus": 100 * v["TP"] / max(agg["detected"], 1),
            }
            for ms, v in agg["tol"].items()
        },
    }
    log("cf-adaptive", "Summary: " + "  ".join(
        f"{ms}ms:ACC={summary['tol'][int(ms)]['ACC']:.1f},P+={summary['tol'][int(ms)]['Pplus']:.1f}"
        for ms in args.tol_ms
    ))
    log("cf-adaptive",
        f"Annotated={agg['annotated']} detected={agg['detected']}")

    # save to path: dir /experiment/interference

    payload = {"records": results, "summary": summary}
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log("cf-adaptive", f"Results saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
