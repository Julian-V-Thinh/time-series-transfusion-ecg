from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

from configs import (
    DatasetSplit,
    SplitConfig,
    build_dataset_split,
    check_leakage_data,
)
from src.data.processing.preprocessing import PreprocessConfig, preprocess_record
from src.data.segmentation.windowing.fiwin import HardFixedWindowing
from src.utils.utils import load_raw_record


@dataclass(frozen=True)
class FixedWindowConfig:
    seq_len: int = 512
    stride: int = 512


@dataclass(frozen=True)
class SegmentationConfig:
    raw_data_dir: str
    processed_root_dir: str
    split: DatasetSplit
    preprocess: PreprocessConfig
    windowing: FixedWindowConfig
    lead: int = 0
    dataset_name: str = "mitdb"
    data_source: str = "real"
    smoke: bool = False


@dataclass(frozen=True)
class SegmentRecordResult:
    windows: np.ndarray
    trace_rows: list[dict[str, Any]]


def discover_records(raw_data_dir: str | Path) -> list[str]:
    raw_path = Path(raw_data_dir).expanduser().resolve()
    if raw_path.is_file() and raw_path.suffix.lower() == ".hea":
        return [raw_path.stem]
    if raw_path.is_file():
        lines = [line.strip() for line in raw_path.read_text(encoding="utf-8").splitlines()]
        return [line for line in lines if line and not line.startswith("#")]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")
    return sorted(path.stem for path in raw_path.glob("*.hea"))


def build_default_split() -> DatasetSplit:
    return build_dataset_split(SplitConfig())


def _ensure_2d(signal: np.ndarray) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected signal shape (T,) or (T, leads), got {arr.shape}")
    return arr


def segment_record(
    record_id: str,
    cfg: SegmentationConfig,
    windower: HardFixedWindowing,
) -> SegmentRecordResult:
    signals, lead_names = load_raw_record(
        data_dir=cfg.raw_data_dir,
        rec_id=record_id,
        dataset_name=cfg.dataset_name,
        leads=[cfg.lead],
    )
    signal = _ensure_2d(signals)
    normalized, norm_stats = preprocess_record(signal=signal, cfg=cfg.preprocess)
    windows, spans = windower.apply(normalized)

    trace_rows: list[dict[str, Any]] = []
    for seg_idx, (start, end) in enumerate(spans):
        trace_rows.append(
            {
                "record_id": str(record_id),
                "segment_idx": int(seg_idx),
                "start_sample": int(start),
                "end_sample": int(end),
                "lead": int(cfg.lead),
                "lead_name": str(lead_names[0]) if lead_names else str(cfg.lead),
                "norm_mean": float(norm_stats.mean),
                "norm_std": float(norm_stats.std),
                "norm_method": str(norm_stats.method),
            }
        )

    if windows.size == 0:
        empty = np.empty((0, cfg.windowing.seq_len, 1), dtype=np.float32)
        return SegmentRecordResult(windows=empty, trace_rows=trace_rows)
    return SegmentRecordResult(windows=windows.astype(np.float32), trace_rows=trace_rows)


def _save_split_artifacts(
    output_dir: Path,
    split_name: str,
    windows: np.ndarray,
    trace_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{split_name}.npy", windows.astype(np.float32))
    trace_path = output_dir / f"{split_name}_trace.csv"
    fieldnames = [
        "record_id",
        "segment_idx",
        "start_sample",
        "end_sample",
        "lead",
        "lead_name",
        "norm_mean",
        "norm_std",
        "norm_method",
    ]
    with trace_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in trace_rows:
            writer.writerow(row)


def _build_metadata(cfg: SegmentationConfig, counts: dict[str, int]) -> dict[str, Any]:
    split_dict = cfg.split.as_dict()
    return {
        "dataset_name": cfg.dataset_name,
        "data_source": cfg.data_source,
        "smoke": cfg.smoke,
        "lead": cfg.lead,
        "split": split_dict,
        "counts": counts,
        "preprocess": asdict(cfg.preprocess),
        "windowing": {
            "method": "hard_fixed",
            "seq_len": cfg.windowing.seq_len,
            "stride": cfg.windowing.stride,
        },
        "leakage_check": "passed",
        "constraints": {
            "inter_patient": True,
            "test_independent": True,
            "records_201_202_same_split": True,
            "single_channel_default": True,
            "per_record_processing": True,
        },
    }


def run_fixed_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:

    if cfg.smoke:
        from configs import check_smoke_leakage_data
        check_smoke_leakage_data(cfg.split)
    else:
        check_leakage_data(cfg.split)

    windower = HardFixedWindowing(seq_len=cfg.windowing.seq_len, stride=cfg.windowing.stride)
    process_one: Callable[[str], SegmentRecordResult] = partial(segment_record, cfg=cfg, windower=windower)

    output_dir = Path(cfg.processed_root_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for split_name, records in cfg.split.as_dict().items():
        split_windows: list[np.ndarray] = []
        split_trace: list[dict[str, Any]] = []
        for record_id in records:
            result = process_one(record_id)
            if result.windows.shape[0] == 0:
                continue
            # Reindex segment_idx within split for trace consistency with saved array order.
            offset = sum(w.shape[0] for w in split_windows)
            for row in result.trace_rows:
                row = dict(row)
                row["segment_idx"] = int(row["segment_idx"]) + int(offset)
                split_trace.append(row)
            split_windows.append(result.windows)

        if split_windows:
            stacked = np.concatenate(split_windows, axis=0).astype(np.float32)
        else:
            stacked = np.empty((0, cfg.windowing.seq_len, 1), dtype=np.float32)
        _save_split_artifacts(output_dir, split_name, stacked, split_trace)
        counts[split_name] = int(stacked.shape[0])

    metadata = _build_metadata(cfg, counts)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {
        "output_dir": str(output_dir),
        "counts": counts,
        "metadata": metadata,
    }


# Backward-compatible names for current skeleton imports/users.
class BaseSegmentation:
    def run(self) -> dict[str, Any]:
        raise NotImplementedError


class FixedSegmentation(BaseSegmentation):
    def __init__(self, cfg: SegmentationConfig) -> None:
        self.cfg = cfg

    def run(self) -> dict[str, Any]:
        return run_fixed_segmentation(self.cfg)


class AdaptiveSegmentation(BaseSegmentation):
    def run(self) -> dict[str, Any]:
        raise NotImplementedError("Adaptive segmentation is not implemented in this smoke pipeline.")


def segment(cfg: SegmentationConfig) -> dict[str, Any]:
    return run_fixed_segmentation(cfg)
