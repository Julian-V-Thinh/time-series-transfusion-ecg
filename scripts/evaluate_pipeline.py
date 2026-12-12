#!/usr/bin/env python
"""Unified evaluation pipeline for generation + optional classification.

Examples
--------
Generation only:
    uv run python scripts/evaluate_pipeline.py \
      --real artifacts/processed/real/test.npy \
      --fake artifacts/generated/fake_test.npy \
      --output-dir artifacts/reports/eval

With classification predictions and record-leakage guard:
    uv run python scripts/evaluate_pipeline.py \
      --real real.npz --fake fake.npz \
      --y-true y_true.npy --y-pred y_pred.npy \
      --train-records 101,106 --val-records 116 --test-records 100 \
      --output-dir artifacts/reports/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.pipeline import (  # noqa: E402
    assert_record_disjoint,
    evaluate_classification_predictions,
    load_array,
    load_labels,
    load_record_ids,
    load_signals,
    run_generation_evaluation,
    write_report,
)


def _parse_list(value: str | None) -> list[str]:
    if value is None or value.strip() == "":
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, help="Real signals (.npy/.npz)")
    parser.add_argument("--fake", required=True, help="Synthetic signals (.npy/.npz)")
    parser.add_argument("--real-key", default=None, help="Key for real .npz")
    parser.add_argument("--fake-key", default=None, help="Key for fake .npz")
    parser.add_argument("--y-true", default=None, help="Ground-truth labels (.npy/.npz)")
    parser.add_argument("--y-pred", default=None, help="Predicted labels (.npy/.npz)")
    parser.add_argument("--y-score", default=None, help="Predicted scores/probabilities (.npy/.npz)")
    parser.add_argument("--train-records", default=None, help="Comma-separated train record IDs")
    parser.add_argument("--val-records", default=None, help="Comma-separated val record IDs")
    parser.add_argument("--test-records", default=None, help="Comma-separated test record IDs")
    parser.add_argument("--records-file", default=None, help="JSON mapping {train:[],val:[],test:[]}")
    parser.add_argument("--fs", type=float, default=360.0)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--clinical-max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-dtw", action="store_true")
    parser.add_argument("--fit-context-fid", action="store_true")
    parser.add_argument("--context-fid-checkpoint", default=None)
    parser.add_argument("--fed-checkpoint", default=None)
    parser.add_argument("--output-dir", required=True, help="Directory for JSON/Markdown report")
    args = parser.parse_args()

    report: dict[str, object] = {"config": vars(args)}

    # Leakage guard (record-level) when splits are provided.
    splits: dict[str, list[str]] = {}
    if args.records_file:
        payload = json.loads(Path(args.records_file).read_text(encoding="utf-8"))
        for name in ("train", "val", "test", "paced"):
            if name in payload and payload[name]:
                splits[name] = [str(v) for v in payload[name]]
    for name, raw in ("train", args.train_records), ("val", args.val_records), ("test", args.test_records):
        vals = _parse_list(raw)
        if vals:
            splits[name] = vals
    if splits:
        normalized = assert_record_disjoint(splits, context="record-level leakage check")
        report["leakage"] = {"status": "pass", "splits": {k: len(v) for k, v in normalized.items()}}

    real = load_signals(args.real, key=args.real_key)
    fake = load_signals(args.fake, key=args.fake_key)
    report["generation"] = run_generation_evaluation(
        real,
        fake,
        fs=args.fs,
        max_samples=args.max_samples,
        clinical_max_samples=args.clinical_max_samples,
        seed=args.seed,
        include_dtw=args.include_dtw,
        fit_context_fid=args.fit_context_fid,
        context_fid_checkpoint=args.context_fid_checkpoint,
        fed_checkpoint=args.fed_checkpoint,
    )

    if args.y_true and args.y_pred:
        y_true = load_labels(args.y_true)
        y_pred = load_labels(args.y_pred)
        y_score = load_array(args.y_score) if args.y_score else None
        report["classification"] = evaluate_classification_predictions(y_true, y_pred, y_score)

    paths = write_report(report, args.output_dir)
    print(json.dumps({"status": "ok", "outputs": paths, "metric_keys": list(report["generation"]["metrics"].keys())}, indent=2))


if __name__ == "__main__":
    main()
