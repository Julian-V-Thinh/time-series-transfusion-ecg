#!/usr/bin/env python
"""Generation pipeline (GN): segment -> train_label -> train -> label -> evaluate.

The BeatCNN pipeline (classification training plus adaptive windowing) lives in
``scripts/run_beat_cnn_pipeline.py``; its checkpoint can be reused here with
``--windowing adaptive --cnn_checkpoint <cnn_fold*.pt>``.

Example:
    python scripts/run_pipeline.py segment
    python scripts/run_pipeline.py segment --windowing adaptive \
        --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt
    python scripts/run_pipeline.py train_label --label_epochs 1 --label_max_train_sequences 64
    python scripts/run_pipeline.py train --processed_dir artifacts/processed/real/<run>
    python scripts/run_pipeline.py label --exp_dir artifacts/experiments/<run>
    python scripts/run_pipeline.py evaluate --exp_dir artifacts/experiments/<run>
    python scripts/run_pipeline.py all --epochs 5 --seq_len 512

Intermediate state is stored in ``artifacts/pipeline_state.json``, so each
stage can be run independently without passing paths again.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.beatcnn import ARCH_CHOICES
from src.utils.logging_utils import log

DEFAULT_STATE = ROOT / "artifacts" / "pipeline_state.json"
DEFAULT_DATA_DIR = ROOT / "datasets" / "mitdb" / "1.0.0"
DEFAULT_SAVE_DIR = ROOT / "artifacts" / "experiments"
DEFAULT_LABEL_MAT = (
    ROOT
    / "artifacts"
    / "processed"
    / "labeling_seq2seq"
    / "s2s_mitbih_aami_DS1DS2.mat"
)
DEFAULT_LABEL_MODEL_DIR = ROOT / "artifacts" / "label_model" / "seq2seq_mitbih"


def load_state(path: Path) -> Dict[str, Any]:
    """Load the pipeline state from a JSON file.

    Args:
        path: State file to read.

    Returns:
        Parsed state dictionary, or an empty dictionary if the file is
        missing or contains invalid JSON.
    """
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_state(path: Path, state: Dict[str, Any]) -> None:
    """Save the pipeline state to a JSON file with an update timestamp.

    Args:
        path: Destination state file.
        state: Mutable state dictionary; ``updated_at`` is set in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def build_config(args: argparse.Namespace, state: Dict[str, Any] | None = None):
    """Build a ProcessingPipeline from the current fixed or adaptive configs.

    Args:
        args: Parsed CLI arguments.
        state: Previous pipeline state, used to reuse a CNN checkpoint.

    Returns:
        A configured ``ProcessingPipeline``.

    Raises:
        RuntimeError: If adaptive windowing is requested without a checkpoint.
        FileNotFoundError: If the requested checkpoint does not exist.
    """
    from dataclasses import replace

    from configs.data import MITBIHDataset
    from configs.preprocessing import (
        AdaptiveWindowingConfig,
        BandpassFilterConfig,
        FixedWindowingConfig,
        ProcessingPipeline,
        SegmentationConfig,
    )

    state = state or {}

    dataset_kwargs: Dict[str, Any] = {"data_dir": str(args.data_dir)}
    if args.leads:
        dataset_kwargs["leads"] = list(args.leads)

    dataset_cfg = MITBIHDataset(**dataset_kwargs)
    if args.max_records and args.max_records > 0:
        n = int(args.max_records)
        dataset_cfg = replace(
            dataset_cfg,
            train_records=dataset_cfg.train_records[:n],
            test_records=dataset_cfg.test_records[:n],
        )

    if args.windowing == "adaptive":
        checkpoint = args.cnn_checkpoint or state.get("cnn_checkpoint")
        if not checkpoint:
            raise RuntimeError(
                "Missing BeatCNN checkpoint. Pass --cnn_checkpoint or run "
                "`python scripts/run_beat_cnn_pipeline.py train` first."
            )
        checkpoint_path = Path(checkpoint).resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"BeatCNN checkpoint not found: {checkpoint_path}")
        checkpoint = str(checkpoint_path)
        windowing_cfg = AdaptiveWindowingConfig(
            checkpoint=str(Path(checkpoint).resolve()),
            arch=args.cnn_arch,
            boundary_method=args.boundary_method,
            pb=args.pb,
            fs=int(args.adaptive_fs) if args.adaptive_fs else None,
        )
    else:
        windowing_cfg = FixedWindowingConfig(seq_len=args.seq_len, stride=args.stride)

    return ProcessingPipeline(
        dataset_cfg=dataset_cfg,
        bandpass_filter_cfg=BandpassFilterConfig(
            lowcut=args.lowcut, highcut=args.highcut, order=args.order
        ),
        windowing_cfg=windowing_cfg,
        segmentation_cfg=SegmentationConfig(data_source="real", shuffle=True),
    )


def stage_segment(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Run segmentation and record the processed directory in the state.

    Args:
        args: Parsed CLI arguments.
        state: Mutable pipeline state updated with artifact paths.
    """
    log("segment", "Starting segmentation (load -> preprocess -> window -> save)")
    if args.dry_run:
        log("segment", "Dry-run: skipping the stage.")
        return

    cfg = build_config(args, state)
    from src.data.segmentation.segment_gen import run_segmentation

    _, _, save_dir = run_segmentation(cfg)
    state["processed_dir"] = str(Path(save_dir).resolve())
    state["windowing"] = args.windowing
    if args.windowing == "adaptive":
        state["cnn_checkpoint"] = str(Path(cfg.windowing_cfg.checkpoint).resolve())
    else:
        state["seq_len"] = int(args.seq_len)
    state["data_dir"] = str(Path(args.data_dir).resolve())
    log("segment", f"Processed data ready: {state['processed_dir']}")


def _latest_experiment_dir(save_dir: Path, started_at: float) -> Optional[Path]:
    """Find the most recently modified experiment directory under ``save_dir``."""
    if not save_dir.exists():
        return None
    candidates = [
        path
        for path in save_dir.iterdir()
        if path.is_dir() and path.stat().st_mtime >= started_at - 5
    ]
    if not candidates:
        candidates = [path for path in save_dir.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def stage_train(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Train the Transfusion model in a subprocess.

    Args:
        args: Parsed CLI arguments.
        state: Mutable pipeline state updated with the experiment directory.

    Raises:
        RuntimeError: If no processed directory is available.
        FileNotFoundError: If the processed training data is missing.
    """
    processed_dir = args.processed_dir or state.get("processed_dir")
    if not processed_dir:
        raise RuntimeError(
            "No processed_dir available. Run the 'segment' stage first or pass "
            "--processed_dir."
        )
    processed_path = Path(processed_dir)

    command = [
        sys.executable,
        str(ROOT / "src/train/generate_transfusion.py"),
        "--no_segment",
        "--processed_dir",
        str(processed_path.resolve()),
        "--dataset_name",
        args.dataset,
        "--data_dir",
        str(Path(args.data_dir).resolve()),
        "--save_dir",
        str(Path(args.save_dir).resolve()),
        "--seq_len",
        str(args.seq_len),
        "--batch_size",
        str(args.batch_size),
        "--training_epoch",
        str(args.epochs),
        "--features",
        str(args.features),
        "--lr",
        str(args.lr),
        "--timesteps",
        str(args.timesteps),
        "--eval_every",
        str(args.eval_every),
        "--max_train_batches",
        str(args.max_train_batches),
        "--max_eval_samples",
        str(args.max_eval_samples),
    ]
    if args.resume_ckpt:
        command += ["--resume_ckpt", str(Path(args.resume_ckpt).resolve())]

    if args.dry_run:
        log("train", " ".join(command))
        log("train", "Dry-run: skipping the subprocess.")
        return
    if not (processed_path / "train.npy").exists():
        raise FileNotFoundError(f"Training data not found: {processed_path / 'train.npy'}")

    started_at = time.time()
    subprocess.run(command, cwd=str(ROOT), check=True)

    save_dir = Path(args.save_dir).resolve()
    exp_dir = _latest_experiment_dir(save_dir, started_at)
    if exp_dir is not None:
        state["exp_dir"] = str(exp_dir)
        log("train", f"Experiment directory: {exp_dir}")
    else:
        log("train", f"Training finished, but no experiment directory was found in {save_dir}.")


def _resolve_label_mat(path: Path) -> Path:
    """Return an existing label-matrix path, trying known filename variants."""
    if path.exists():
        return path.resolve()
    alternatives = [
        path.parent / "s2s_mitbih_aami_D1D2.mat",
        path.parent / "s2s_mitbih_aami.mat",
    ]
    for candidate in alternatives:
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def stage_train_label(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Train the seq2seq labeler in a subprocess.

    Args:
        args: Parsed CLI arguments.
        state: Mutable pipeline state updated with label model paths.

    Raises:
        FileNotFoundError: If the AAMI label matrix is missing.
    """
    mat_path = _resolve_label_mat(Path(args.label_mat))
    label_model_dir = Path(args.label_model_dir).resolve()
    if not mat_path.exists():
        raise FileNotFoundError(f"AAMI label data not found: {mat_path}")

    command = [
        sys.executable,
        str(ROOT / "src/train/label_beat_seq2seq.py"),
        "--mat_path",
        str(mat_path),
        "--output_dir",
        str(label_model_dir),
        "--seq_len",
        str(args.label_seq_len),
        "--stride",
        str(args.label_stride),
        "--val_records",
        str(args.label_val_records),
        "--epochs",
        str(args.label_epochs),
        "--batch_size",
        str(args.label_batch_size),
        "--lr",
        str(args.label_lr),
        "--patience",
        str(args.label_patience),
        "--device",
        str(args.label_device),
        "--max_train_sequences",
        str(args.label_max_train_sequences),
        "--max_val_sequences",
        str(args.label_max_val_sequences),
        "--max_test_sequences",
        str(args.label_max_test_sequences),
    ]
    if args.label_bidirectional:
        command.append("--bidirectional")
    if args.label_skip_autoregressive_test:
        command.append("--skip_autoregressive_test")

    if args.dry_run:
        log("train_label", " ".join(command))
        log("train_label", "Dry-run: skipping the subprocess.")
        return
    subprocess.run(command, cwd=str(ROOT), check=True)
    state["label_model_path"] = str(label_model_dir / "label_model.pt")
    state["label_model_dir"] = str(label_model_dir)
    state["label_mat"] = str(mat_path)
    log("train_label", f"Label model ready: {state['label_model_path']}")


def stage_label(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Generate synthetic labels with the trained seq2seq labeler.

    Args:
        args: Parsed CLI arguments.
        state: Mutable pipeline state updated with label paths.

    Raises:
        RuntimeError: If no experiment directory is available.
        FileNotFoundError: If synthetic data or the label model is missing.
    """
    from src.data.labeling.seq2seq_inference import generate_synthetic_labels

    exp_dir = args.exp_dir or state.get("exp_dir")
    if not exp_dir:
        raise RuntimeError(
            "No exp_dir available. Run the 'train' stage first or pass --exp_dir."
        )

    checkpoint = (
        args.label_model
        or state.get("label_model_path")
        or str(Path(args.label_model_dir) / "label_model.pt")
    )
    checkpoint_path = Path(checkpoint).resolve()
    synthetic_path = (
        Path(args.synthetic)
        if args.synthetic
        else Path(exp_dir) / "final_best_synthetic.npy"
    ).resolve()
    output_dir = (
        Path(args.label_dir)
        if args.label_dir
        else Path(exp_dir) / "labels"
    ).resolve()

    if not synthetic_path.exists():
        raise FileNotFoundError(f"Synthetic data not found: {synthetic_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Label model not found: {checkpoint_path}. Run the 'train_label' "
            "stage first or pass --label_model."
        )

    log("label", f"synthetic={synthetic_path}")
    log("label", f"model    ={checkpoint_path}")
    log("label", f"out      ={output_dir}")
    if args.dry_run:
        log("label", "Dry-run: skipping the stage.")
        return

    metadata = generate_synthetic_labels(
        synthetic_path=synthetic_path,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        batch_size=args.label_batch_size,
        channel=args.label_channel,
        normalize=args.label_normalize,
        device=args.label_device,
    )
    labels_path = Path(metadata["outputs"]["labels"])
    state["label_dir"] = str(output_dir)
    state["synthetic_labels"] = str(labels_path)
    state["label_metadata"] = metadata.get("metadata_path")
    log("label", f"Labels ready: {labels_path}")


def stage_evaluate(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Evaluate the final checkpoint on real and synthetic signals.

    Args:
        args: Parsed CLI arguments.
        state: Mutable pipeline state updated with the evaluation directory.

    Raises:
        RuntimeError: If processed data or an experiment directory is missing.
        FileNotFoundError: If real or synthetic evaluation data is missing.
        ValueError: If label and sample counts disagree.
    """
    import numpy as np

    processed_dir = args.processed_dir or state.get("processed_dir")
    if not processed_dir:
        raise RuntimeError("No processed_dir available for evaluation.")
    exp_dir = args.exp_dir or state.get("exp_dir")
    if not exp_dir:
        raise RuntimeError(
            "No exp_dir available. Run the 'train' stage first or pass --exp_dir."
        )

    processed_path = Path(processed_dir)
    real_path = processed_path / "test.npy"
    meta_path = processed_path / "metadata.json"
    synthetic_path = (
        Path(args.synthetic)
        if args.synthetic
        else Path(exp_dir) / "final_best_synthetic.npy"
    )

    output_dir = Path(exp_dir) / "final_eval"
    log("evaluate", f"real={real_path}")
    log("evaluate", f"fake={synthetic_path}")
    log("evaluate", f"out ={output_dir}")
    if args.dry_run:
        log("evaluate", "Dry-run: skipping the stage.")
        return

    if not real_path.exists():
        raise FileNotFoundError(f"Real test set not found: {real_path}")
    if not synthetic_path.exists():
        raise FileNotFoundError(
            f"Synthetic samples not found: {synthetic_path}. "
            "Training creates final_best_synthetic.npy, or pass --synthetic."
        )

    real = np.load(real_path, allow_pickle=True)
    fake = np.load(synthetic_path, allow_pickle=True)
    fs = 360
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        fs = int(metadata.get("fs", fs))

    label_dir = (
        Path(args.label_dir)
        if args.label_dir
        else Path(state.get("label_dir") or Path(exp_dir) / "labels")
    ).resolve()
    labels_fake_path = label_dir / "synthetic_labels.npy"
    labels_metadata_path = label_dir / "label_metadata.json"
    labels_fake = None
    label_metadata = None
    if labels_fake_path.exists():
        labels_fake = np.load(labels_fake_path, allow_pickle=True)
        if len(labels_fake) != len(fake):
            raise ValueError(
                f"Synthetic label count ({len(labels_fake)}) does not match the "
                f"synthetic sample count ({len(fake)}): {labels_fake_path}"
            )
        log("evaluate", f"labels   ={labels_fake_path}")
    else:
        log(
            "evaluate",
            f"Synthetic labels not found at {labels_fake_path}; "
            "downstream evaluation will not use them.",
            logging.WARNING,
        )
    if labels_metadata_path.exists():
        label_metadata = json.loads(labels_metadata_path.read_text(encoding="utf-8"))

    from src.evaluation.evl_gen import evaluate_final_checkpoint

    metrics = evaluate_final_checkpoint(
        real_data=real,
        synthetic_data=fake,
        output_dir=output_dir,
        labels_fake=labels_fake,
        fs=fs,
        max_samples=args.max_samples,
        context_fid_checkpoint=args.context_fid_checkpoint,
    )
    if label_metadata is not None:
        metrics["label_generation"] = label_metadata
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics_final.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    state["eval_dir"] = str(output_dir.resolve())
    log("evaluate", f"Metrics saved: {metrics_path}")


STAGES = {
    "segment": stage_segment,
    "train_label": stage_train_label,
    "train": stage_train,
    "label": stage_label,
    "evaluate": stage_evaluate,
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the generation pipeline.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["segment", "train_label", "train", "label", "evaluate", "all"],
        help=(
            "stage to run; `all` = segment -> train_label -> train -> label -> evaluate"
        ),
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--dataset", default="mitdb")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--save_dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--exp_dir", default=None)
    parser.add_argument("--synthetic", default=None)
    parser.add_argument("--label_dir", default=None)
    parser.add_argument("--label_model", default=None)
    parser.add_argument("--label_mat", type=Path, default=DEFAULT_LABEL_MAT)
    parser.add_argument(
        "--label_model_dir", type=Path, default=DEFAULT_LABEL_MODEL_DIR
    )
    parser.add_argument("--label_epochs", type=int, default=3)
    parser.add_argument("--label_seq_len", type=int, default=10)
    parser.add_argument("--label_stride", type=int, default=0)
    parser.add_argument("--label_val_records", type=int, default=2)
    parser.add_argument("--label_batch_size", type=int, default=64)
    parser.add_argument("--label_lr", type=float, default=1e-3)
    parser.add_argument("--label_patience", type=int, default=2)
    parser.add_argument("--label_device", default="auto")
    parser.add_argument("--label_channel", type=int, default=0)
    parser.add_argument(
        "--label_normalize", choices=("zscore", "global", "none"), default=None
    )
    parser.add_argument("--label_max_train_sequences", type=int, default=0)
    parser.add_argument("--label_max_val_sequences", type=int, default=0)
    parser.add_argument("--label_max_test_sequences", type=int, default=0)
    parser.add_argument("--label_bidirectional", action="store_true")
    parser.add_argument("--label_skip_autoregressive_test", action="store_true")
    parser.add_argument("--resume_ckpt", default=None)
    parser.add_argument("--leads", type=int, nargs="*", default=None)
    parser.add_argument("--lowcut", type=float, default=0.5)
    parser.add_argument("--highcut", type=float, default=40.0)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument(
        "--windowing", choices=("hard_fixed", "adaptive"), default="hard_fixed",
        help="adaptive uses a BeatCNN as f^p() (requires --cnn_checkpoint)",
    )
    parser.add_argument("--cnn_checkpoint", default=None,
                        help="cnn_fold*.pt for adaptive windowing")
    parser.add_argument("--cnn_arch", choices=ARCH_CHOICES, default="paper")
    parser.add_argument("--boundary_method", choices=("I", "II"), default="II")
    parser.add_argument("--pb", type=float, default=0.9)
    parser.add_argument("--adaptive_fs", type=int, default=None,
                        help="override the sampling rate inferred from the dataset (360 for MIT-BIH)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--features", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument(
        "--context_fid_checkpoint", default=None,
        help="pretrained Context-FID checkpoint (default: artifacts/context_fid/ts2vec_ecg.pt)",
    )
    parser.add_argument("--max_records", type=int, default=0,
                        help="limit the number of records per split (0 = all)")
    parser.add_argument("--max_train_batches", type=int, default=0,
                        help="limit the number of batches per epoch (0 = all)")
    parser.add_argument("--max_eval_samples", type=int, default=250)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Execute the selected generation pipeline stages.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, one when a stage raises an exception.
    """
    args = parse_args(argv)
    state = load_state(args.state)
    save_state(args.state, state)

    stages = (
        ["segment", "train_label", "train", "label", "evaluate"]
        if args.stage == "all"
        else [args.stage]
    )
    try:
        for stage in stages:
            STAGES[stage](args, state)
            save_state(args.state, state)
    except Exception as exc:
        log("pipeline", f"Stage '{stage}' failed: {type(exc).__name__}: {exc}",
            logging.ERROR)
        log("pipeline", "Run 'python scripts/check_pipeline.py' to inspect contract mismatches.")
        return 1

    log("pipeline", f"Completed stages: {', '.join(stages)}")
    log("pipeline", f"State file: {args.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
