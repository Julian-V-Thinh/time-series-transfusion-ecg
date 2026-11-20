#!/usr/bin/env python
"""Pipeline sinh tín hiệu (GN): segment -> train_label -> train -> label -> evaluate.

Luồng BeatCNN (train classification + adaptive windowing) nằm ở
``scripts/run_beat_cnn_pipeline.py``; checkpoint của luồng đó có thể dùng lại
ở đây với ``--windowing adaptive --cnn_checkpoint <cnn_fold*.pt>``.

Ví dụ:
    python scripts/run_pipeline.py segment
    python scripts/run_pipeline.py segment --windowing adaptive \
        --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt
    python scripts/run_pipeline.py train_label --label_epochs 1 --label_max_train_sequences 64
    python scripts/run_pipeline.py train --processed_dir artifacts/processed/real/<run>
    python scripts/run_pipeline.py label --exp_dir artifacts/experiments/<run>
    python scripts/run_pipeline.py evaluate --exp_dir artifacts/experiments/<run>
    python scripts/run_pipeline.py all --epochs 5 --seq_len 512

Trạng thái giữa các stage được lưu trong artifacts/pipeline_state.json, nên có
thể chạy từng stage riêng mà không cần truyền lại đường dẫn.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.beatcnn import ARCH_CHOICES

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


def log(stage: str, message: str) -> None:
    print(f"[pipeline:{stage}] {message}", flush=True)


def load_state(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def build_config(args: argparse.Namespace, state: Dict[str, Any] | None = None):
    """Tạo ProcessingPipeline từ configs hiện có (fixed hoặc adaptive)."""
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
                "Thiếu checkpoint BeatCNN. Truyền --cnn_checkpoint hoặc chạy "
                "`python scripts/run_beat_cnn_pipeline.py train` trước."
            )
        checkpoint_path = Path(checkpoint).resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Không thấy checkpoint BeatCNN: {checkpoint_path}")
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
    log("segment", "bắt đầu segmentation (load -> preprocess -> window -> save)")
    if args.dry_run:
        log("segment", "dry-run: bỏ qua")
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
    log("segment", f"xong -> {state['processed_dir']}")


def _latest_experiment_dir(save_dir: Path, started_at: float) -> Optional[Path]:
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
    processed_dir = args.processed_dir or state.get("processed_dir")
    if not processed_dir:
        raise RuntimeError(
            "Chưa có processed_dir. Chạy stage `segment` trước hoặc truyền "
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

    log("train", " ".join(command))
    if args.dry_run:
        log("train", "dry-run: bỏ qua")
        return
    if not (processed_path / "train.npy").exists():
        raise FileNotFoundError(f"Không thấy {processed_path / 'train.npy'}")

    started_at = time.time()
    subprocess.run(command, cwd=str(ROOT), check=True)

    save_dir = Path(args.save_dir).resolve()
    exp_dir = _latest_experiment_dir(save_dir, started_at)
    if exp_dir is not None:
        state["exp_dir"] = str(exp_dir)
        log("train", f"xong -> {exp_dir}")
    else:
        log("train", f"xong (không xác định được exp_dir trong {save_dir})")


def _resolve_label_mat(path: Path) -> Path:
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
    mat_path = _resolve_label_mat(Path(args.label_mat))
    label_model_dir = Path(args.label_model_dir).resolve()
    if not mat_path.exists():
        raise FileNotFoundError(f"Không thấy dữ liệu AAMI .mat: {mat_path}")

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

    log("train_label", " ".join(command))
    if args.dry_run:
        log("train_label", "dry-run: bỏ qua")
        return
    subprocess.run(command, cwd=str(ROOT), check=True)
    state["label_model_path"] = str(label_model_dir / "label_model.pt")
    state["label_model_dir"] = str(label_model_dir)
    state["label_mat"] = str(mat_path)
    log("train_label", f"xong -> {state['label_model_path']}")


def stage_label(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    from src.data.labeling.seq2seq_inference import generate_synthetic_labels

    exp_dir = args.exp_dir or state.get("exp_dir")
    if not exp_dir:
        raise RuntimeError(
            "Chưa có exp_dir. Chạy stage `train` trước hoặc truyền --exp_dir."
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
        raise FileNotFoundError(
            f"Không thấy synthetic data: {synthetic_path}"
        )
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không thấy label model: {checkpoint_path}. Chạy stage "
            "`train_label` trước hoặc truyền --label_model."
        )

    log("label", f"synthetic={synthetic_path}")
    log("label", f"model    ={checkpoint_path}")
    log("label", f"out      ={output_dir}")
    if args.dry_run:
        log("label", "dry-run: bỏ qua")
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
    log("label", f"xong -> {labels_path}")


def stage_evaluate(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    import numpy as np

    processed_dir = args.processed_dir or state.get("processed_dir")
    if not processed_dir:
        raise RuntimeError("Chưa có processed_dir cho evaluation.")
    exp_dir = args.exp_dir or state.get("exp_dir")
    if not exp_dir:
        raise RuntimeError(
            "Chưa có exp_dir. Chạy stage `train` trước hoặc truyền --exp_dir."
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
        log("evaluate", "dry-run: bỏ qua")
        return

    if not real_path.exists():
        raise FileNotFoundError(f"Không thấy real test set: {real_path}")
    if not synthetic_path.exists():
        raise FileNotFoundError(
            f"Không thấy synthetic samples: {synthetic_path}. "
            "Train xong sẽ tạo final_best_synthetic.npy, hoặc truyền --synthetic."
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
                f"Số nhãn synthetic ({len(labels_fake)}) khác số mẫu fake "
                f"({len(fake)}): {labels_fake_path}"
            )
        log("evaluate", f"labels   ={labels_fake_path}")
    else:
        log(
            "evaluate",
            f"cảnh báo: không thấy {labels_fake_path}; "
            "downstream sẽ không dùng nhãn synthetic",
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
    log("evaluate", f"xong -> {metrics_path}")


STAGES = {
    "segment": stage_segment,
    "train_label": stage_train_label,
    "train": stage_train,
    "label": stage_label,
    "evaluate": stage_evaluate,
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["segment", "train_label", "train", "label", "evaluate", "all"],
        help=(
            "stage cần chạy; `all` = segment -> train_label -> train -> label -> evaluate"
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
        help="adaptive dùng BeatCNN làm f^p() (cần --cnn_checkpoint)",
    )
    parser.add_argument("--cnn_checkpoint", default=None,
                        help="cnn_fold*.pt cho adaptive windowing")
    parser.add_argument("--cnn_arch", choices=ARCH_CHOICES, default="paper")
    parser.add_argument("--boundary_method", choices=("I", "II"), default="II")
    parser.add_argument("--pb", type=float, default=0.9)
    parser.add_argument("--adaptive_fs", type=int, default=None,
                        help="ghi đè fs suy từ dataset (360 cho MIT-BIH)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--features", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--max_records", type=int, default=0,
                        help="giới hạn số record mỗi split (0 = tất cả)")
    parser.add_argument("--max_train_batches", type=int, default=0,
                        help="giới hạn số batch mỗi epoch (0 = tất cả)")
    parser.add_argument("--max_eval_samples", type=int, default=250)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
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
        log("pipeline", f"FAILED tại stage `{stage}`: {type(exc).__name__}: {exc}")
        log("pipeline", "chạy `python scripts/check_pipeline.py` để xem contract bị lệch")
        return 1

    log("pipeline", f"hoàn tất: {', '.join(stages)}")
    log("pipeline", f"state: {args.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
