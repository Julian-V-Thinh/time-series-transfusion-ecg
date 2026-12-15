
"""Segmentation endpoint: preprocess -> R-peaks -> window -> per-beat trace/labels.

ECG-specific helpers live in ``src.data.features`` (``rpeak_ops``, ``beat_labels``);
windowers are built from the registry (``src.data.segmentation.windowing``).
"""
from __future__ import annotations

import csv
import json
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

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
from src.data.features import (
    RPeakResult,
    RPeakSource,
    build_rpeak_source,
    load_atr_annotations, 
    nearest_annotation_label,
    rr_context,

)
from src.data.processing import (
    PreprocessConfig,
    RecordPreprocessResult,
    preprocess_record_traced,
)
from src.data.segmentation.windowing import build_windower
from src.data.segmentation.windowing.adaptive_rr import AdaptiveRRConfig, AdaptiveRRWindower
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

_ANCHOR_REFINEMENT = "argmax|x-median|"
_TRACE_FIELDS = [
    "record_id", "split", "segment_idx", "window_idx", "start_sample", "end_sample",
    "length", "source_length", "r_idx", "rr_pre", "rr_post", "r_ratio", "y_bin", "y_aami",
    "lead", "lead_name", "lead_requested", "lead_fallback", "norm_mean", "norm_std",
    "norm_method", "windowing", "rpeak_strategy", "anchor_rpeak", "is_record_232",
]


# ============================================================================
# Configs
# ============================================================================
@dataclass(frozen=True)
class FixedWindowConfig:
    """Fixed-length windowing.

    ``rpeak_aligned`` centres a window on every ``step_beats``-th R-peak;
    ``hard`` ignores R-peaks (length ``seq_len``, ``stride``); ``single_beat`` is
    the B1b baseline: ``before + after`` samples edge-padded to ``seq_len``.
    """

    seq_len: int = 512
    stride: int = 512
    mode: str = "rpeak_aligned"  # "rpeak_aligned" | "hard" | "single_beat"
    r_peak_offset: int = 256
    step_beats: int = 2
    before: int = 108
    after: int = 180

    _LEGACY_METHOD: ClassVar[dict] = {
        "rpeak_aligned": "fixed_rpeak_aligned",
        "single_beat": "fixed_single_beat_padded",
        "hard": "hard_fixed",
    }
    _REGISTRY_NAME: ClassVar[dict] = {
        "rpeak_aligned": "r_peak_aligned-fixed",
        "single_beat": "single_beat_edge_padded",
        "hard": "fixed_stride",
    }

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be > 0")
        if self.stride <= 0:
            raise ValueError("stride must be > 0")
        if self.mode not in self._REGISTRY_NAME:
            raise ValueError("mode must be 'rpeak_aligned', 'hard' or 'single_beat'")
        if self.step_beats <= 0:
            raise ValueError("step_beats must be > 0")
        if not (0 <= self.r_peak_offset < self.seq_len):
            raise ValueError("r_peak_offset must be within [0, seq_len - 1]")
        if self.mode == "single_beat" and self.before + self.after > self.seq_len:
            raise ValueError("before + after must fit inside seq_len")

    @property
    def method(self) -> str:
        """Legacy metadata name (kept: downstream readers match on it)."""
        return self._LEGACY_METHOD[self.mode]

    @property
    def registry_name(self) -> str:
        return self._REGISTRY_NAME[self.mode]

    @property
    def uses_rpeaks(self) -> bool:
        return self.mode != "hard"

    def params(self) -> dict[str, Any]:
        if self.mode == "hard":
            return {"seq_len": self.seq_len, "stride": self.stride}
        if self.mode == "single_beat":
            return {"before": self.before, "after": self.after, "pad_to": self.seq_len,
                    "r_peak_offset": self.r_peak_offset, "step_beats": self.step_beats}
        return {"seq_len": self.seq_len, "r_peak_offset": self.r_peak_offset,
                "step_beats": self.step_beats}


@dataclass(frozen=True)
class AdaptiveWindowConfig:
    """Single-beat RR-adaptive windowing. All numbers live in ``AdaptiveRRConfig``
    (``rr.fs`` must equal ``preprocess.fs``; checked by ``SegmentationConfig``)."""

    rr: AdaptiveRRConfig = field(default_factory=AdaptiveRRConfig)
    refine_anchor: bool = True

    registry_name: ClassVar[str] = "beat_adaptive_rr_guarded"
    method: ClassVar[str] = "adaptive_rr_interval"  # legacy metadata name
    uses_rpeaks: ClassVar[bool] = True

    @property
    def refine_half(self) -> int:
        return self.rr.refine_half

    def params(self) -> dict[str, Any]:
        d = asdict(self.rr)
        fs = d.pop("fs")
        return {"fs": fs, "refine_anchor": self.refine_anchor, **d}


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
    # Lead index or name; the default (MLII) is resolved per record because
    # MIT-BIH lead order differs between records.
    lead: int | str = DEFAULT_LEAD_NAME
    lead_fallback: bool = True
    dataset_name: str = "mitdb"
    data_source: str = "real"
    smoke: bool = False
    save_cache: bool = True

    def __post_init__(self) -> None:
        w = self.windowing
        if isinstance(w, AdaptiveWindowConfig) and float(w.rr.fs) != float(self.preprocess.fs):
            raise ValueError(
                f"windowing.rr.fs ({w.rr.fs}) must equal preprocess.fs ({self.preprocess.fs}); "
                "build it with AdaptiveRRConfig.for_fs(preprocess.fs)."
            )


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


# ============================================================================
# Helpers
# ============================================================================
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


def _build_rpeak_source(cfg: SegmentationConfig, fs: float) -> RPeakSource | None:
    if not cfg.windowing.uses_rpeaks:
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


def _extract_rpeaks(source: RPeakSource | None, normalized: np.ndarray, record_id: str) -> RPeakResult:
    if source is None:
        return RPeakResult(peaks=np.empty(0, dtype=np.int64), source="none", metadata={})
    # Detect on the preprocessed first lead so detectors see the signal that is cut.
    return source.extract(normalized[:, 0], record_id=record_id)


def _build_windower(cfg: SegmentationConfig):
    return build_windower({"method": cfg.windowing.registry_name, "params": cfg.windowing.params()})


def _anchor_refinement(cfg: SegmentationConfig) -> str:
    w = cfg.windowing
    return _ANCHOR_REFINEMENT if isinstance(w, AdaptiveWindowConfig) and w.refine_anchor else "none"


def _label_tolerance(cfg: SegmentationConfig) -> int:
    return max(36, 2 * int(getattr(cfg.windowing, "refine_half", 18)))


def _windowing_metadata(cfg: SegmentationConfig) -> dict[str, Any]:
    w = cfg.windowing
    if isinstance(w, AdaptiveWindowConfig):
        meta = {**asdict(w.rr), "refine_anchor": w.refine_anchor}
        meta.update(
            {
                "method": w.method,
                "reference": "Niroshana et al. (2023)",
                "windowing_method": w.method,
                "windowing_registry": w.registry_name,
                "window": "single_beat",
                "length_gate": [int(w.rr.min_len), int(w.rr.max_len)],
                "rr_pause_cap": int(w.rr.rr_cap),
                "anchor_refinement": _anchor_refinement(cfg),
            }
        )
        return meta
    meta = asdict(w)
    meta.update({"windowing_method": w.method, "windowing_registry": w.registry_name})
    if w.mode == "single_beat":
        meta.update(
            {
                "window": "single_beat",
                "source_len": int(w.before + w.after),
                "padded_to": int(w.seq_len),
                "padding": "edge",
            }
        )
    return meta


def _load_annotations(cfg: SegmentationConfig, record_id: str) -> tuple[np.ndarray, list[str], bool]:
    """Annotations for per-beat labels. Missing file/wfdb is reported, not silent."""
    try:
        samples, symbols = load_atr_annotations(cfg.raw_data_dir, record_id)
        return samples, symbols, True
    except (FileNotFoundError, ImportError) as exc:
        warnings.warn(
            f"record {record_id}: annotations unavailable ({exc!r}); all labels will be empty",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.empty(0, dtype=np.int64), [], False


# ============================================================================
# Per-record segmentation
# ============================================================================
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

    windowing_meta = _windowing_metadata(cfg)
    windowing_meta["rpeak_source"] = rpeak_result.source

    # --- cut windows -------------------------------------------------------
    anchors: np.ndarray | None = None  # absolute R sample of every adaptive window
    if isinstance(windower, AdaptiveRRWindower):
        windows, spans = windower.apply(normalized, rpeaks, record_id=str(record_id))
        plan = windower.last_plan()
        rpeaks = windower.last_peaks()  # refined peaks the windows are anchored on
        anchors = plan.starts + plan.r_idx
        windowing_meta["adaptive"] = dict(plan.stats)
    elif not cfg.windowing.uses_rpeaks:
        windows, spans = windower.apply(normalized)
    else:
        windows, spans = windower.apply(normalized, rpeaks)

    # --- per-window trace ----------------------------------------------------
    ann_samples, ann_symbols, ann_ok = _load_annotations(cfg, record_id)
    windowing_meta["annotations_loaded"] = ann_ok
    tol = _label_tolerance(cfg)

    r_sorted = np.asarray(rpeaks, dtype=np.int64)
    w = cfg.windowing
    trace_rows: list[dict[str, Any]] = []

    for win_idx, (start, end) in enumerate(spans):
        start_i, end_i = int(start), int(end)
        saved_len = int(np.asarray(windows[win_idx]).shape[0]) if len(windows) else end_i - start_i

        if anchors is not None:
            r_idx = int(anchors[win_idx])
        elif isinstance(w, FixedWindowConfig) and w.mode == "single_beat":
            r_idx = start_i + int(w.before)
        elif isinstance(w, FixedWindowConfig) and w.mode == "rpeak_aligned":
            r_idx = start_i + int(w.r_peak_offset)
        elif r_sorted.size:  # hard windows: first R inside the window, if any
            lo = int(np.searchsorted(r_sorted, start_i, side="left"))
            r_idx = int(r_sorted[lo]) if lo < r_sorted.size and int(r_sorted[lo]) < end_i else -1
        else:
            r_idx = -1
        rr_pre, rr_post = rr_context(r_sorted, r_idx, tol)

        y_aami, y_bin = nearest_annotation_label(ann_samples, ann_symbols, r_idx, tol)
        length = max(saved_len, end_i - start_i)
        r_ratio = float((r_idx - start_i) / length) if r_idx >= 0 and length > 0 else 0.5
        r_ratio = float(np.clip(r_ratio, 1e-3, 1.0 - 1e-3))

        trace_rows.append(
            {
                "record_id": str(record_id),
                "split": str(split_name),
                "segment_idx": int(win_idx),
                "window_idx": int(win_idx),
                "start_sample": start_i,
                "end_sample": end_i,
                "length": int(length),
                "source_length": int(end_i - start_i),
                "r_idx": int(r_idx),
                "rr_pre": int(rr_pre),
                "rr_post": int(rr_post),
                "r_ratio": r_ratio,
                "y_bin": "" if y_bin is None else int(y_bin),
                "y_aami": "" if y_aami is None else int(y_aami),
                "lead": int(selection.index),
                "lead_name": selection.name,
                "lead_requested": selection.requested,
                "lead_fallback": bool(selection.fallback),
                "norm_mean": float(pre.stats.mean),
                "norm_std": float(pre.stats.std),
                "norm_method": str(pre.stats.method),
                "windowing": str(windowing_meta["windowing_method"]),
                "rpeak_strategy": str(rpeak_result.source),
                "anchor_rpeak": int(r_idx),
                # Report flag: record 232 dominates class S in DS2.
                "is_record_232": bool(str(record_id) == "232"),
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


# ============================================================================
# Persistence
# ============================================================================
def _int_column(rows: list[dict[str, Any]], name: str, default: int = -1) -> np.ndarray:
    """Read an integer trace column, mapping blank/None to ``default``."""
    return np.asarray(
        [default if row.get(name, default) in ("", None) else int(float(row[name])) for row in rows],
        dtype=np.int64,
    )


def _count_labels(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        v = row.get(key, "")
        k = "dropped" if v in ("", None) else str(v)
        counts[k] = counts.get(k, 0) + 1
    return counts


def _save_record_cache(
    cache_dir: Path, split_name: str, record_id: str, result: SegmentRecordResult
) -> dict[str, Any]:
    """Persist every preprocessing/segmentation intermediate for one record."""
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    npz_path = split_dir / f"{record_id}.npz"
    rows = result.trace_rows
    np.savez_compressed(
        npz_path,
        raw=result.preprocess.raw,
        filtered=result.preprocess.filtered,
        normalized=result.preprocess.normalized,
        rpeaks=np.asarray(result.rpeaks, dtype=np.int64),
        spans=np.asarray(result.spans, dtype=np.int64).reshape(-1, 2),
        r_idx=_int_column(rows, "r_idx"),
        rr_pre=_int_column(rows, "rr_pre"),
        rr_post=_int_column(rows, "rr_post"),
        y_bin=_int_column(rows, "y_bin"),
        y_aami=_int_column(rows, "y_aami"),
        length=_int_column(rows, "length", 0),
        record_id=np.asarray([str(record_id)] * len(rows), dtype=object),
    )
    meta = {
        "record_id": str(record_id),
        "split": str(split_name),
        "is_record_232": bool(str(record_id) == "232"),
        "preprocess": result.preprocess.metadata,
        "rpeak": result.rpeak_metadata,
        "windowing": result.windowing_metadata,
        "spans": [[int(s), int(e)] for s, e in result.spans],
        "n_windows": len(result.spans),
        "label_counts": {"binary": _count_labels(rows, "y_bin"), "aami": _count_labels(rows, "y_aami")},
        **result.lead.as_dict(),
    }
    meta_path = split_dir / f"{record_id}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"npz": str(npz_path), "json": str(meta_path)}


def _empty_windows(cfg: SegmentationConfig) -> np.ndarray:
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        return np.empty((0,), dtype=object)
    return np.empty((0, cfg.windowing.seq_len, 1), dtype=np.float32)


def _stack_split(cfg: SegmentationConfig, windows_list: list[np.ndarray]) -> np.ndarray:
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
    output_dir: Path, split_name: str, windows: np.ndarray, trace_rows: list[dict[str, Any]]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{split_name}.npy", windows, allow_pickle=windows.dtype == object)
    with (output_dir / f"{split_name}_trace.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_TRACE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trace_rows)


def _build_metadata(cfg: SegmentationConfig, counts: dict[str, int], fingerprint: str) -> dict[str, Any]:
    split_dict = cfg.split.as_dict()
    if cfg.split.paced:
        split_dict["paced"] = list(cfg.split.paced)
    windowing_meta = _windowing_metadata(cfg)
    w = cfg.windowing
    wp2: dict[str, Any] = {
        "window": windowing_meta.get("window", "multi_beat"),
        "anchor_refinement": _anchor_refinement(cfg),
        "label_contract": {
            "binary": "0=N, 1=S|V|F",
            "aami": "0=N, 1=S, 2=V, 3=F; Q and non-beat annotations dropped",
        },
    }
    if isinstance(w, AdaptiveWindowConfig):
        wp2.update(
            {
                "family": "B2_adaptive_single_beat",
                "K": int(w.rr.fifo_k),
                "rr_double_check": [float(w.rr.ratio_low), float(w.rr.ratio_high)],
                "rr_pause_cap": int(w.rr.rr_cap),
                "length_gate": [int(w.rr.min_len), int(w.rr.max_len)],
                "neighbor_guard": int(w.rr.guard_samples),
            }
        )
    else:
        wp2["family"] = {
            "rpeak_aligned": "B1a_fixed_512_rpeak",
            "single_beat": "B1b_single_beat_288_padded_512",
            "hard": "fixed_hard",
        }[w.mode]
        if w.mode == "single_beat":
            wp2.update(
                {
                    "before": int(w.before),
                    "after": int(w.after),
                    "source_len": int(w.before + w.after),
                    "padded_to": int(w.seq_len),
                    "padding": "edge",
                }
            )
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
        "flags": {
            "record_232": cfg.split.flag_232(),
            "ds2_locked": True,
            "inner_validation": {
                "train": len(cfg.split.train),
                "val": len(cfg.split.val),
                "source": "DS1 only",
            },
        },
        "counts": counts,
        "preprocess": asdict(cfg.preprocess),
        "windowing": windowing_meta,
        # ECGDataset looks at this top-level key to detect adaptive samples.
        "windowing_method": windowing_meta["windowing_method"],
        "windowing_registry": windowing_meta["windowing_registry"],
        "wp2": wp2,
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


def _records_by_split(cfg: SegmentationConfig) -> dict[str, tuple[str, ...]]:
    groups = cfg.split.as_dict()
    if cfg.split.paced:
        groups["paced"] = list(cfg.split.paced)
    return groups


# ============================================================================
# Endpoints
# ============================================================================
def run_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    """Run fixed or adaptive segmentation depending on ``cfg.windowing``."""
    if cfg.smoke:
        check_smoke_leakage_data(cfg.split)
    else:
        check_leakage_data(cfg.split)

    output_dir = Path(cfg.processed_root_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"

    # One windower for the whole run; records are processed sequentially
    # (adaptive windower keeps per-call state: do not share across threads).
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
                    cache_dir, split_name, record_id, result
                )
            if result.windows.shape[0] == 0:
                continue
            offset = sum(w.shape[0] for w in split_windows)
            for row in result.trace_rows:
                split_trace.append({**row, "segment_idx": int(row["segment_idx"]) + int(offset)})
            split_windows.append(result.windows)

        stacked = _stack_split(cfg, split_windows)
        _save_split_artifacts(output_dir, split_name, stacked, split_trace)
        counts[split_name] = int(stacked.shape[0])

    if cfg.save_cache:
        (cache_dir / "index.json").write_text(
            json.dumps(cache_index, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    metadata = _build_metadata(cfg, counts, fingerprint)
    # Per-split JSON + manifest (IDs, SHA-256, raw-file hashes).
    written = save_split_manifest(cfg.split, output_dir / "split", raw_data_dir=cfg.raw_data_dir)
    metadata["split_manifest"] = written["manifest"]
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {"output_dir": str(output_dir), "counts": counts, "metadata": metadata}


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



