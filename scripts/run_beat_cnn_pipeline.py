#!/usr/bin/env python
"""Pipeline BeatCNN/CF: train classification -> adaptive windowing + critical point eval.

Các stage:
    train    -> src/train/classify_beat_cnn.py (cnn_fold*.pt)
    adaptive -> scripts/run_cf_adaptive.py (đánh giá critical point)
    all      -> train -> adaptive

Checkpoint từ stage train được lưu trong artifacts/beatcnn_pipeline_state.json
và tự động dùng lại ở stage adaptive. Checkpoint này cũng dùng được cho
`python scripts/run_pipeline.py segment --windowing adaptive`.

Ví dụ:
    python scripts/run_beat_cnn_pipeline.py train --epochs 2 --k 2 --max_beats 200
    python scripts/run_beat_cnn_pipeline.py adaptive --records 100 101
    python scripts/run_beat_cnn_pipeline.py all --epochs 2 --k 2 --max_beats 200
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.beatcnn import ARCH_CHOICES

DEFAULT_STATE = ROOT / "artifacts" / "beatcnn_pipeline_state.json"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "beatcnn"
DEFAULT_DATA_DIR = ROOT / "datasets" / "mitdb" / "1.0.0"


def log(stage: str, message: str) -> None:
    print(f"[beatcnn:{stage}] {message}", flush=True)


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


def stage_train(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir).resolve()
    command = [
        sys.executable,
        str(ROOT / "src/train/classify_beat_cnn.py"),
        "--data_dir", str(Path(args.data_dir).resolve()),
        "--out_dir", str(out_dir),
        "--arch", args.arch,
        "--channel", str(args.channel),
        "--k", str(args.k),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--val_frac", str(args.val_frac),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--device", args.device,
    ]
    if args.records:
        command += ["--records", *args.records]
    if args.folds:
        command += ["--folds", *(str(f) for f in args.folds)]
    if args.max_beats is not None:
        command += ["--max_beats", str(args.max_beats)]

    log("train", " ".join(command))
    if args.dry_run:
        log("train", "dry-run: bỏ qua")
        return

    subprocess.run(command, cwd=str(ROOT), check=True)
    fold = min(args.folds) if args.folds else 0
    checkpoint = (args.checkpoint or out_dir / f"cnn_fold{fold}.pt").resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Không thấy checkpoint sau train: {checkpoint}")
    state["cnn_dir"] = str(out_dir)
    state["cnn_checkpoint"] = str(checkpoint)
    log("train", f"xong -> {checkpoint}")


def stage_adaptive(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    checkpoint = args.checkpoint or state.get("cnn_checkpoint")
    if not checkpoint:
        if args.dry_run:
            checkpoint = str(Path(args.out_dir).resolve() / "cnn_fold0.pt")
        else:
            raise RuntimeError(
                "Chưa có checkpoint BeatCNN. Chạy stage `train` trước hoặc truyền "
                "--checkpoint."
            )
    checkpoint_path = Path(checkpoint).resolve()
    if not args.dry_run and not checkpoint_path.exists():
        raise FileNotFoundError(f"Không thấy checkpoint BeatCNN: {checkpoint_path}")

    out_dir = Path(args.out_dir).resolve()
    output = out_dir / "adaptive_eval.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/run_cf_adaptive.py"),
        "--data_dir", str(Path(args.data_dir).resolve()),
        "--checkpoint", str(checkpoint_path),
        "--arch", args.arch,
        "--channel", str(args.channel),
        "--tol_ms", *(str(ms) for ms in args.tol_ms),
        "--max_samples", str(args.max_samples),
        "--device", args.device,
        "--out", str(output),
    ]
    if args.adaptive_records:
        command += ["--records", *args.adaptive_records]

    log("adaptive", " ".join(command))
    if args.dry_run:
        log("adaptive", "dry-run: bỏ qua")
        return

    subprocess.run(command, cwd=str(ROOT), check=True)
    state["adaptive_eval"] = str(output)
    log("adaptive", f"xong -> {output}")


STAGES = {
    "train": stage_train,
    "adaptive": stage_adaptive,
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("train", "adaptive", "all"),
                    help="`all` = train -> adaptive")
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE)
    ap.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--checkpoint", default=None,
                    help="cnn_fold*.pt; mặc định lấy từ state sau stage train")
    ap.add_argument("--records", nargs="*", default=None,
                    help="records dùng để train (mặc định = tất cả MIT-BIH trừ 207)")
    ap.add_argument("--adaptive_records", nargs="*", default=None,
                    help="records dùng để đánh giá adaptive (mặc định 100 101 103)")
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="paper")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_beats", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tol_ms", type=int, nargs="*", default=(25, 50, 75))
    ap.add_argument("--max_samples", type=int, default=0,
                    help="cắt tín hiệu khi đánh giá (0 = tất cả)")
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    state = load_state(args.state)
    save_state(args.state, state)

    stages = ["train", "adaptive"] if args.stage == "all" else [args.stage]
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
