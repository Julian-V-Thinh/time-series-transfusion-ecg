from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import DEFAULT_PROCESSED_DIR, DEFAULT_RUN_DIR, ensure_dir, write_json
from src.data.loader.loader_gen import ECGDataset


def evaluate_skeleton(real: np.ndarray, generated: np.ndarray) -> dict:
    """Post-training/evaluation skeleton with stable output schema.

    real/generated: [N, C, L] float arrays.
    """
    # TODO(stage-2): implement real auto-labeling (AAMI N/S/V/F/Q) on generated windows.
    # TODO(stage-2): implement TSTR/TRTS using BeatCNN/seq2seq classifier.
    # TODO(stage-2): implement Context-FID using pretrained TS2Vec encoder.
    # TODO(stage-2): implement HRV/morphology metrics (RR, QRS width, QT, amplitude).
    # TODO(stage-2): implement MMD/DTW/diversity metrics and plotting.
    return {
        "status": "skeleton",
        "n_real": int(real.shape[0]),
        "n_generated": int(generated.shape[0]),
        "shape_real": list(real.shape),
        "shape_generated": list(generated.shape),
        "metrics": {
            "TSTR": {"status": "todo", "value": None},
            "TRTS": {"status": "todo", "value": None},
            "Context-FID": {"status": "todo", "value": None},
            "HRV_metrics": {"status": "todo", "value": None},
            "morphological_metrics": {"status": "todo", "value": None},
            "AAMI_distribution": {
                "status": "todo",
                "value": {"N": None, "S": None, "V": None, "F": None, "Q": None},
            },
        },
        "contract_ok": real.ndim == 3 and generated.ndim == 3 and real.shape[1:] == generated.shape[1:],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5: evaluation skeleton (schema/flow check).")
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output-dir", default=str(DEFAULT_RUN_DIR / "eval_skeleton"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(Path(args.output_dir))
    ds = ECGDataset(args.processed_dir, split="test", channel_first=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    real = next(iter(loader)).numpy()

    # Simulate generated output from training stage contract.
    generated = np.zeros_like(real, dtype=np.float32)  # TODO(stage-2): replace with model.sample(...)
    report = evaluate_skeleton(real, generated)
    write_json(out_dir / "eval_skeleton_report.json", report)
    print(f"[eval-skeleton] real={tuple(real.shape)} generated={tuple(generated.shape)} contract_ok={report['contract_ok']}")
    print(f"[eval-skeleton] report={out_dir / 'eval_skeleton_report.json'}")


if __name__ == "__main__":
    main()
