#!/usr/bin/env python
"""Standalone data-processing stage: raw MIT-BIH -> filtered windows on disk.

This runner only prepares data. It does not train a model, generate labels or
compute metrics; use ``scripts/run_pipeline.py`` for the full GN flow.

Steps: load raw records -> band-pass + per-lead scaling -> fixed or BeatCNN
adaptive windowing -> shuffled ``train.npy`` / ``test.npy``, trace CSVs and
``metadata.json`` under ``<output_root>/<data_source>/<run_name>/``.

Example:
    python scripts/run_data_processing.py
    python scripts/run_data_processing.py --seq_len 512 --stride 256 --max_records 6
    python scripts/run_data_processing.py --windowing adaptive \\
        --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt
    python main.py data --seq_len 512

Note (Vietnamese): Chỉ chạy bước xử lý dữ liệu (load → lọc → cắt cửa sổ →
lưu artifacts); không huấn luyện hay đánh giá.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.beatcnn import ARCH_CHOICES
from src.utils.logging_utils import log

DEFAULT_STATE = ROOT / "artifacts" / "data_processing_state.json"
DEFAULT_DATA_DIR = ROOT / "datasets" / "mitdb" / "1.0.0"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "data" / "processed"


def _json_default(obj: Any) -> Any:
    """Serialize frozensets as sorted lists and everything else as a string.

    Args:
        obj: Value that the JSON encoder could not handle directly.

    Returns:
        A JSON-serializable replacement for ``obj``.
    """
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


def load_state(path: Path) -> Dict[str, Any]:
    """Load the data-processing state from a JSON file.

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
    """Save the data-processing state with an update timestamp.

    Args:
        path: Destination state file.
        state: Mutable state dictionary; ``updated_at`` is set in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def build_config(
    args: argparse.Namespace, state: Optional[Dict[str, Any]] = None
) -> Any:
    """Build the ProcessingPipeline described by the CLI arguments.

    Args:
        args: Parsed CLI arguments.
        state: Previous run state, used to reuse a BeatCNN checkpoint.

    Returns:
        A configured ``ProcessingPipeline``.

    Raises:
        RuntimeError: If adaptive windowing is requested without a checkpoint.
        FileNotFoundError: If the raw data directory or the checkpoint is missing.
    """
    from configs.data import MITBIHDataset
    from configs.preprocessing import (
        AdaptiveWindowingConfig,
        BandpassFilterConfig,
        FixedWindowingConfig,
        ProcessingPipeline,
        SegmentationConfig,
    )

    state = state or {}
    data_dir = Path(args.data_dir).resolve()
    if not args.dry_run and not data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {data_dir}")

    dataset_kwargs: Dict[str, Any] = {"data_dir": str(data_dir)}
    if args.leads:
        dataset_kwargs["leads"] = list(args.leads)
    dataset_cfg = MITBIHDataset(**dataset_kwargs)
    if args.max_records > 0:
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
        if not args.dry_run and not checkpoint_path.exists():
            raise FileNotFoundError(f"BeatCNN checkpoint not found: {checkpoint_path}")
        windowing_cfg = AdaptiveWindowingConfig(
            checkpoint=str(checkpoint_path),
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
        segmentation_cfg=SegmentationConfig(
            processed_root_dir=str(Path(args.output_root).resolve()),
            data_source=args.data_source,
            shuffle=not args.no_shuffle,
            seed=args.seed,
        ),
        notes=args.notes or "",
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the data-processing runner.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT,
        help="root directory for processed runs (default: artifacts/data/processed)",
    )
    parser.add_argument(
        "--data_source", choices=("real", "synthetic"), default="real",
        help="subdirectory name under --output_root",
    )
    parser.add_argument("--notes", default=None, help="free-form note stored in metadata")
    parser.add_argument("--leads", type=int, nargs="*", default=None)
    parser.add_argument(
        "--max_records", type=int, default=0,
        help="limit the number of records per split (0 = all)",
    )
    parser.add_argument("--no_shuffle", action="store_true",
                        help="keep the original record/window order")
    parser.add_argument("--seed", type=int, default=2021)

    parser.add_argument("--lowcut", type=float, default=0.5)
    parser.add_argument("--highcut", type=float, default=40.0)
    parser.add_argument("--order", type=int, default=4)

    parser.add_argument(
        "--windowing", choices=("hard_fixed", "adaptive"), default="hard_fixed",
        help="adaptive uses a BeatCNN as f^p() (requires --cnn_checkpoint)",
    )
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--cnn_checkpoint", default=None,
                        help="cnn_fold*.pt used by adaptive windowing")
    parser.add_argument("--cnn_arch", choices=ARCH_CHOICES, default="paper")
    parser.add_argument("--boundary_method", choices=("I", "II"), default="II")
    parser.add_argument("--pb", type=float, default=0.9)
    parser.add_argument("--adaptive_fs", type=int, default=None,
                        help="override the sampling rate (360 Hz for MIT-BIH)")
    parser.add_argument("--dry_run", action="store_true",
                        help="print the resolved config without processing data")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the data-processing stage and record its output in the state file.

    Args:
        argv: Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        Zero on success, one when preprocessing fails.
    """
    args = parse_args(argv)
    state = load_state(args.state)

    try:
        cfg = build_config(args, state)
        log("data", f"data_dir={Path(args.data_dir).resolve()}")
        log("data", f"windowing={cfg.windowing_cfg.method}")

        if args.dry_run:
            log("data", json.dumps(cfg.to_dict(), indent=2,
                                   ensure_ascii=False, default=_json_default))
            log("data", "Dry-run: skipping data processing.")
            return 0

        # Imported here so `--dry_run` and `--help` stay lightweight.
        # Note (Vietnamese): import muộn để không tải torch khi chỉ xem cấu hình.
        from src.data.segmentation.segment_gen import run_segmentation

        train, test, save_dir = run_segmentation(cfg)

        state["processed_dir"] = str(Path(save_dir).resolve())
        state["windowing"] = args.windowing
        state["data_dir"] = str(Path(args.data_dir).resolve())
        state["output_root"] = str(Path(args.output_root).resolve())
        state["n_train_windows"] = int(len(train))
        state["n_test_windows"] = int(len(test))
        state["config"] = cfg.to_dict()
        if args.windowing == "adaptive":
            state["cnn_checkpoint"] = str(Path(cfg.windowing_cfg.checkpoint).resolve())
        save_state(args.state, state)

        log("data", f"Train windows: {len(train)}, test windows: {len(test)}")
        log("data", f"Processed data: {state['processed_dir']}")
        log("data", f"Next: python scripts/fit_context_fid.py "
                    f"--data {Path(save_dir) / 'train.npy'}")
        return 0
    except Exception as exc:
        log("data", f"Data processing failed: {type(exc).__name__}: {exc}",
            logging.ERROR)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
