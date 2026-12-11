"""Unified fixed / adaptive ECG segmentation with auditable traces.

One record is processed as::

    load_raw_record
        -> preprocess_record_traced  (band-pass + per-record normalisation)
        -> R-peak source             (ann | detector | cnn)
        -> windower.apply            (hard-fixed | R-peak-aligned | adaptive RR)
        -> trace row per window      (record, span, length, normalisation, ...)

For every record an optional ``cache/{split}/{record}.npz`` stores the raw,
filtered and normalised signals plus the R-peaks and window spans, so each
preprocessing/segmentation step can be retrieved and audited.  ``metadata.json``
and the split manifest (IDs + SHA-256 fingerprint + raw-file hashes) are written
next to the ``{split}.npy`` / ``{split}_trace.csv`` artifacts consumed by
:class:`src.data.loader.loader_gen.ECGDataset`.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from configs import (
    DatasetSplit,
    SplitConfig,
    build_dataset_split,
    check_leakage_data,
    check_smoke_leakage_data,
    save_split_manifest,
    split_fingerprint,
)
from src.data.processing.preprocessing import (
    PreprocessConfig,
    RecordPreprocessResult,
    preprocess_record_traced,
)
from src.data.segmentation.windowing.adwin import (
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
)
from src.data.segmentation.windowing.fiwin import (
    HardFixedWindowing,
    RPeakAlignedWindowing,
)
from src.data.segmentation.windowing.rpeak_sources import (
    RPeakResult,
    RPeakSource,
    build_rpeak_source,
)
from src.utils.utils import (
    DEFAULT_LEAD_NAME,
    LeadSelection,
    load_raw_record,
    resolve_lead,
)

__all__ = [
    "AdaptiveSegmentation",
    "AdaptiveWindowConfig",
    "BaseSegmentation",
    "FixedSegmentation",
    "FixedWindowConfig",
    "RPeakConfig",
    "SegmentRecordResult",
    "SegmentationConfig",
    "build_default_split",
    "discover_records",
    "run_adaptive_segmentation",
    "run_fixed_segmentation",
    "run_segmentation",
    "segment",
    "segment_record",
]


@dataclass(frozen=True)
class FixedWindowConfig:
    """Fixed-length windowing configuration.

    ``mode="rpeak_aligned"`` (default) centres a fixed window on every
    ``step_beats``-th R-peak.  ``mode="hard"`` ignores R-peaks and slides a
    length-``seq_len`` window with the given ``stride``.
    """

    seq_len: int = 512
    stride: int = 512
    mode: str = "rpeak_aligned"  # "rpeak_aligned" | "hard"
    r_peak_offset: int = 256
    step_beats: int = 2

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be > 0")
        if self.stride <= 0:
            raise ValueError("stride must be > 0")
        if self.mode not in {"rpeak_aligned", "hard"}:
            raise ValueError("mode must be 'rpeak_aligned' or 'hard'")
        if self.step_beats <= 0:
            raise ValueError("step_beats must be > 0")
        if not (0 <= self.r_peak_offset < self.seq_len):
            raise ValueError("r_peak_offset must be within [0, seq_len - 1]")

    @property
    def method(self) -> str:
        return "fixed_rpeak_aligned" if self.mode == "rpeak_aligned" else "hard_fixed"


@dataclass(frozen=True)
class AdaptiveWindowConfig:
    """RR-interval adaptive windowing configuration (Niroshana et al., 2023)."""

    method: str = "II"  # "I" | "II"
    K: int = 16
    eta_w: float = 0.9
    eta_cmin: float = 0.45
    eta_cmax: float = 1.45
    eta_l: float = 0.5
    eta_r: float = 0.5
    min_interval_s: float = 0.2
    max_interval_s: float = 2.0

    def __post_init__(self) -> None:
        if self.method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        if self.K <= 0:
            raise ValueError("K must be > 0")


@dataclass(frozen=True)
class RPeakConfig:
    """R-peak provenance settings shared by fixed and adaptive windowing."""

    strategy: str = "ann"  # "ann" | "detector" | "cnn"
    checkpoint: str | None = None
    threshold: float = 0.5
    device: str = "cpu"
    allow_fallback: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in {"ann", "detector", "cnn"}:
            raise ValueError("strategy must be ann, detector or cnn")


@dataclass(frozen=True)
class SegmentationConfig:
    raw_data_dir: str
    processed_root_dir: str
    split: DatasetSplit
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    windowing: FixedWindowConfig | AdaptiveWindowConfig = field(default_factory=FixedWindowConfig)
    rpeak: RPeakConfig = field(default_factory=RPeakConfig)
    # Lead index or name.  The default is MLII, resolved against each record's
    # own ``sig_name`` because MIT-BIH lead order differs between records.
    lead: int | str = DEFAULT_LEAD_NAME
    lead_fallback: bool = True
    dataset_name: str = "mitdb"
    data_source: str = "real"
    smoke: bool = False
    save_cache: bool = True


@dataclass(frozen=True)
class SegmentRecordResult:
    windows: np.ndarray
    trace_rows: list[dict[str, Any]]
    spans: list[tuple[int, int]]
    rpeaks: np.ndarray
    preprocess: RecordPreprocessResult
    rpeak_metadata: dict[str, Any]
    windowing_metadata: dict[str, Any]
    lead: LeadSelection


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


def _is_fixed(cfg: SegmentationConfig) -> bool:
    return isinstance(cfg.windowing, FixedWindowConfig)


def _build_rpeak_source(cfg: SegmentationConfig, fs: float) -> RPeakSource | None:
    if isinstance(cfg.windowing, FixedWindowConfig) and cfg.windowing.mode == "hard":
        return None
    return build_rpeak_source(
        cfg.rpeak.strategy,
        data_dir=cfg.raw_data_dir,
        fs=fs,
        checkpoint=cfg.rpeak.checkpoint,
        threshold=cfg.rpeak.threshold,
        device=cfg.rpeak.device,
        allow_fallback=cfg.rpeak.allow_fallback,
    )


def _extract_rpeaks(
    source: RPeakSource | None,
    normalized: np.ndarray,
    record_id: str,
) -> RPeakResult:
    if source is None:
        return RPeakResult(peaks=np.empty(0, dtype=np.int64), source="none", metadata={})
    # Use the preprocessed first lead so detection/CNN see the same signal that
    # will be cut; annotation peaks are independent of the signal values.
    return source.extract(normalized[:, 0], record_id=record_id)


def _build_windower(cfg: SegmentationConfig):
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        segmenter = AdaptiveRRIntervalSegmenter(
            fs=cfg.preprocess.fs,
            K=cfg.windowing.K,
            eta_w=cfg.windowing.eta_w,
            eta_cmin=cfg.windowing.eta_cmin,
            eta_cmax=cfg.windowing.eta_cmax,
            eta_l=cfg.windowing.eta_l,
            eta_r=cfg.windowing.eta_r,
            min_interval_s=cfg.windowing.min_interval_s,
            max_interval_s=cfg.windowing.max_interval_s,
        )
        return AdaptiveRRWindower(segmenter, method=cfg.windowing.method)
    if cfg.windowing.mode == "hard":
        return HardFixedWindowing(seq_len=cfg.windowing.seq_len, stride=cfg.windowing.stride)
    return RPeakAlignedWindowing(
        seq_len=cfg.windowing.seq_len,
        r_peak_offset=cfg.windowing.r_peak_offset,
        step_beats=cfg.windowing.step_beats,
    )


def _windowing_metadata(cfg: SegmentationConfig) -> dict[str, Any]:
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        meta = asdict(cfg.windowing)
        meta.update(
            {
                "method": "adaptive_rr_interval",
                "reference": "Niroshana et al. (2023)",
                "windowing_method": "adaptive_rr_interval",
            }
        )
        return meta
    meta = asdict(cfg.windowing)
    meta.update({"windowing_method": cfg.windowing.method})
    return meta


def segment_record(
    record_id: str,
    cfg: SegmentationConfig,
    windower: Any | None = None,
    rpeak_source: RPeakSource | None = None,
    *,
    split_name: str = "train",
) -> SegmentRecordResult:
    """Preprocess + segment one record, keeping all intermediate signals."""
    signals, all_lead_names = load_raw_record(
        data_dir=cfg.raw_data_dir,
        rec_id=record_id,
        dataset_name=cfg.dataset_name,
        leads=None,
    )
    selection = resolve_lead(all_lead_names, cfg.lead, allow_fallback=cfg.lead_fallback)
    signal = _ensure_2d(np.asarray(signals)[:, [selection.index]])
    pre = preprocess_record_traced(
        signal,
        cfg.preprocess,
        record_id=str(record_id),
        lead=selection.index,
        lead_name=selection.name,
    )
    normalized = pre.normalized

    if rpeak_source is None:
        rpeak_source = _build_rpeak_source(cfg, cfg.preprocess.fs)
    rpeak_result = _extract_rpeaks(rpeak_source, normalized, record_id)
    rpeaks = rpeak_result.peaks

    if windower is None:
        windower = _build_windower(cfg)

    if isinstance(cfg.windowing, FixedWindowConfig) and cfg.windowing.mode == "hard":
        windows, spans = windower.apply(normalized)
    else:
        windows, spans = windower.apply(normalized, rpeaks)

    windowing_meta = _windowing_metadata(cfg)
    windowing_meta["rpeak_source"] = rpeak_result.source
    if isinstance(windower, AdaptiveRRWindower):
        last = windower.last_result()
        if last is not None:
            windowing_meta["adaptive"] = {
                "status_counts": last.status_counts(),
                "n_rr_intervals": len(last.intervals),
                "segments_I": len(last.segments_I),
                "segments_II": len(last.segments_II),
            }

    trace_rows: list[dict[str, Any]] = []
    r_sorted = np.asarray(rpeaks, dtype=np.int64)
    for win_idx, (start, end) in enumerate(spans):
        start_i, end_i = int(start), int(end)
        # First R-peak inside the window, for auditing (binary search).
        if r_sorted.size:
            lo = int(np.searchsorted(r_sorted, start_i, side="left"))
            anchor = int(r_sorted[lo]) if lo < r_sorted.size and int(r_sorted[lo]) < end_i else -1
        else:
            anchor = -1
        trace_rows.append(
            {
                "record_id": str(record_id),
                "split": str(split_name),
                "segment_idx": int(win_idx),
                "window_idx": int(win_idx),
                "start_sample": start_i,
                "end_sample": end_i,
                "length": int(end_i - start_i),
                "lead": int(selection.index),
                "lead_name": selection.name,
                "lead_requested": selection.requested,
                "lead_fallback": bool(selection.fallback),
                "norm_mean": float(pre.stats.mean),
                "norm_std": float(pre.stats.std),
                "norm_method": str(pre.stats.method),
                "windowing": str(windowing_meta["windowing_method"]),
                "rpeak_strategy": str(rpeak_result.source),
                "anchor_rpeak": anchor,
            }
        )

    return SegmentRecordResult(
        windows=windows,
        trace_rows=trace_rows,
        spans=[(int(s), int(e)) for s, e in spans],
        rpeaks=rpeaks,
        preprocess=pre,
        rpeak_metadata=rpeak_result.as_trace(),
        windowing_metadata=windowing_meta,
        lead=selection,
    )


def _save_record_cache(
    cache_dir: Path,
    split_name: str,
    record_id: str,
    result: SegmentRecordResult,
    cfg: SegmentationConfig,
) -> dict[str, Any]:
    """Persist every preprocessing/segmentation intermediate for one record."""
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    npz_path = split_dir / f"{record_id}.npz"
    spans = np.asarray(result.spans, dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(
        npz_path,
        raw=result.preprocess.raw,
        filtered=result.preprocess.filtered,
        normalized=result.preprocess.normalized,
        rpeaks=np.asarray(result.rpeaks, dtype=np.int64),
        spans=spans,
    )
    meta = {
        "record_id": str(record_id),
        "split": str(split_name),
        "preprocess": result.preprocess.metadata,
        "rpeak": result.rpeak_metadata,
        "windowing": result.windowing_metadata,
        "spans": [[int(s), int(e)] for s, e in result.spans],
        "n_windows": len(result.spans),
        **result.lead.as_dict(),
    }
    meta_path = split_dir / f"{record_id}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"npz": str(npz_path), "json": str(meta_path)}


def _empty_windows(cfg: SegmentationConfig) -> np.ndarray:
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        return np.empty((0,), dtype=object)
    return np.empty((0, cfg.windowing.seq_len, 1), dtype=np.float32)


def _stack_split(
    cfg: SegmentationConfig,
    windows_list: list[np.ndarray],
) -> np.ndarray:
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        flat: list[np.ndarray] = []
        for arr in windows_list:
            arr = np.asarray(arr)
            if arr.ndim == 1 and arr.dtype == object:
                flat.extend(list(arr))
            elif arr.size:
                flat.append(arr)
        if not flat:
            return np.empty((0,), dtype=object)
        out = np.empty(len(flat), dtype=object)
        for i, arr in enumerate(flat):
            out[i] = np.asarray(arr, dtype=np.float32)
        return out
    if not windows_list:
        return _empty_windows(cfg)
    return np.concatenate(windows_list, axis=0).astype(np.float32)


def _save_split_artifacts(
    output_dir: Path,
    split_name: str,
    windows: np.ndarray,
    trace_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{split_name}.npy", windows, allow_pickle=windows.dtype == object)
    trace_path = output_dir / f"{split_name}_trace.csv"
    fieldnames = [
        "record_id",
        "split",
        "segment_idx",
        "window_idx",
        "start_sample",
        "end_sample",
        "length",
        "lead",
        "lead_name",
        "lead_requested",
        "lead_fallback",
        "norm_mean",
        "norm_std",
        "norm_method",
        "windowing",
        "rpeak_strategy",
        "anchor_rpeak",
    ]
    with trace_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in trace_rows:
            writer.writerow(row)


def _build_metadata(cfg: SegmentationConfig, counts: dict[str, int], fingerprint: str) -> dict[str, Any]:
    split_dict = cfg.split.as_dict()
    if cfg.split.paced:
        split_dict["paced"] = list(cfg.split.paced)
    windowing_meta = _windowing_metadata(cfg)
    return {
        "dataset_name": cfg.dataset_name,
        "data_source": cfg.data_source,
        "smoke": cfg.smoke,
        "lead": cfg.lead,
        "lead_name": str(cfg.lead) if isinstance(cfg.lead, str) else None,
        "default_lead": DEFAULT_LEAD_NAME,
        "lead_fallback": bool(cfg.lead_fallback),
        "split": split_dict,
        "split_fingerprint": fingerprint,
        "counts": counts,
        "preprocess": asdict(cfg.preprocess),
        "windowing": windowing_meta,
        # ECGDataset looks at this top-level key to detect adaptive samples.
        "windowing_method": windowing_meta["windowing_method"],
        "rpeak": asdict(cfg.rpeak),
        "leakage_check": "passed",
        "constraints": {
            "inter_patient": True,
            "test_independent": True,
            "records_201_202_same_split": True,
            "single_channel_default": True,
            "per_record_processing": True,
        },
    }


def _write_split_manifest(cfg: SegmentationConfig, output_dir: Path, split_dict: dict[str, list[str]]) -> str:
    """Write per-split JSON + manifest (IDs, SHA-256, raw-file hashes)."""
    manifest_dir = output_dir / "split"
    written = save_split_manifest(cfg.split, manifest_dir, raw_data_dir=cfg.raw_data_dir)
    return written["manifest"]


def _records_by_split(cfg: SegmentationConfig) -> dict[str, tuple[str, ...]]:
    groups = cfg.split.as_dict()
    if cfg.split.paced:
        groups["paced"] = list(cfg.split.paced)
    return groups


def run_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    """Run fixed or adaptive segmentation depending on ``cfg.windowing``."""
    if cfg.smoke:
        check_smoke_leakage_data(cfg.split)
    else:
        check_leakage_data(cfg.split)

    output_dir = Path(cfg.processed_root_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"

    windower = _build_windower(cfg)
    rpeak_source = _build_rpeak_source(cfg, cfg.preprocess.fs)
    process_one: Callable[..., SegmentRecordResult] = partial(
        segment_record, cfg=cfg, windower=windower, rpeak_source=rpeak_source
    )

    groups = _records_by_split(cfg)
    fingerprint = split_fingerprint(groups)
    counts: dict[str, int] = {}
    cache_index: dict[str, dict[str, Any]] = {}

    for split_name, records in groups.items():
        split_windows: list[np.ndarray] = []
        split_trace: list[dict[str, Any]] = []
        for record_id in records:
            result = process_one(record_id, split_name=split_name)
            if cfg.save_cache:
                cache_index.setdefault(split_name, {})[str(record_id)] = _save_record_cache(
                    cache_dir, split_name, record_id, result, cfg
                )
            if result.windows.shape[0] == 0:
                continue
            offset = sum(w.shape[0] for w in split_windows)
            for row in result.trace_rows:
                row = dict(row)
                row["segment_idx"] = int(row["segment_idx"]) + int(offset)
                split_trace.append(row)
            split_windows.append(result.windows)

        stacked = _stack_split(cfg, split_windows)
        _save_split_artifacts(output_dir, split_name, stacked, split_trace)
        counts[split_name] = int(stacked.shape[0])

    if cfg.save_cache:
        (cache_dir / "index.json").write_text(
            json.dumps(cache_index, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    metadata = _build_metadata(cfg, counts, fingerprint)
    manifest_path = _write_split_manifest(cfg, output_dir, groups)
    metadata["split_manifest"] = manifest_path
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {
        "output_dir": str(output_dir),
        "counts": counts,
        "metadata": metadata,
    }


def run_fixed_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    if not isinstance(cfg.windowing, FixedWindowConfig):
        raise ValueError("run_fixed_segmentation expects a FixedWindowConfig")
    return run_segmentation(cfg)


def run_adaptive_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    if not isinstance(cfg.windowing, AdaptiveWindowConfig):
        raise ValueError("run_adaptive_segmentation expects an AdaptiveWindowConfig")
    return run_segmentation(cfg)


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
    def __init__(self, cfg: SegmentationConfig) -> None:
        self.cfg = cfg

    def run(self) -> dict[str, Any]:
        return run_adaptive_segmentation(self.cfg)


def segment(cfg: SegmentationConfig) -> dict[str, Any]:
    return run_segmentation(cfg)
