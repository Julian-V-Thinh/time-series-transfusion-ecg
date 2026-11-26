#!/usr/bin/env python3
"""Train the Transfusion diffusion model on prepared ECG windows."""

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
from src.train.generate_transfusion import parse_args as parse_train_args, run_training  # noqa: E402
from src.utils.logging_utils import log  # noqa: E402


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"Override must be 'dotted.key=value', got {text!r}.")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config path")
    parser.add_argument("--processed-dir", required=True, help="Directory containing train.npy/test.npy")
    parser.add_argument("--output-dir", default=None, help="Run/output directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--timesteps", type=int, default=None, help="Override diffusion timesteps")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Cap batches per epoch (0 = all)")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Cap eval/sampling count")
    parser.add_argument("--resume-ckpt", default=None, help="Checkpoint to resume from")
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

    processed_dir = Path(args.processed_dir).expanduser().resolve()
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dir not found: {processed_dir}")

    run_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        Path(cfg.pipeline.get("output_root", "./artifacts/runs")).expanduser().resolve() / "train_gen"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir = str(run_dir)
    cfg.pipeline.output_dir = str(run_dir)

    train_args = parse_train_args([])
    train_args.output_dir = str(run_dir)
    train_args.save_dir = str(run_dir / "experiments")
    train_args.processed_dir = str(processed_dir)
    train_args.dataset_name = str(cfg.dataset_cfg.get("dataset_name", "mitdb"))
    train_args.seq_len = int(cfg.windowing_cfg.get("seq_len", 512))
    train_args.batch_size = int(args.batch_size or cfg.dataloader.get("batch_size", 64))
    train_args.training_epoch = int(args.epochs or cfg.pipeline.get("training_epochs", 2))
    train_args.lr = float(args.lr or cfg.pipeline.get("learning_rate", 1e-4))
    train_args.timesteps = int(args.timesteps or cfg.pipeline.get("timesteps", 1000))
    train_args.hidden_dim = int(cfg.pipeline.get("hidden_dim", 128))
    train_args.num_of_layers = int(cfg.pipeline.get("num_layers", 4))
    train_args.n_head = int(cfg.pipeline.get("n_head", 4))
    train_args.objective = str(cfg.pipeline.get("objective", "pred_v"))
    train_args.loss_type = str(cfg.pipeline.get("loss_type", "l1"))
    train_args.beta_schedule = str(cfg.pipeline.get("beta_schedule", "cosine"))
    train_args.max_train_batches = int(
        cfg.pipeline.get("max_train_batches", 0) if args.max_train_batches is None else args.max_train_batches
    )
    train_args.max_eval_samples = int(
        cfg.pipeline.get("evaluation_max_samples", 200) if args.max_eval_samples is None else args.max_eval_samples
    )
    train_args.resume_ckpt = args.resume_ckpt

    log("train", f"Training with processed_dir={processed_dir}")
    exp_dir = run_training(cfg, train_args)

    summary = {
        "run_dir": str(run_dir),
        "processed_dir": str(processed_dir),
        "experiment_dir": str(exp_dir),
        "synthetic_path": str(run_dir / "synthetic.npy"),
    }
    summary_path = run_dir / "train_gen_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Experiment: {exp_dir}")
    print(f"Synthetic: {run_dir / 'synthetic.npy'}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
