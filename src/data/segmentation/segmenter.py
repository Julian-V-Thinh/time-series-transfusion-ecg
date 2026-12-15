
"""Segmentation endpoint: preprocess -> R-peaks -> window -> per-beat trace/labels -> canonical .npz."""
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
    filter_beat_annotations,
    load_atr_annotations,
    nearest_annotation_label,
    rr_context,
)
from src.data.loader.bucket_dataset import save_ecg_beats_npz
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
    "export_splits_to_canonical_npz",
    "run_adaptive_segmentation",
    "run_fixed_segmentation",
    "run_segmentation",
    "segment",
    "segment_record",
]

_ANCHOR_REFINEMENT = "argmax|x-median|"
_TRACE_FIELDS = [
    "record_id",
    "split",
    "segment_idx",
    "window_idx",
    "start_sample",
    "end_sample",
    "length",
    "source_length",
    "r_idx",
    "r_idx_local",
    "rr_pre",
    "rr_post",
    "r_ratio",
    "y_bin",
    "y_aami",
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
    "is_record_232",
]


# ============================================================================
# Configs
# ============================================================================
@dataclass(frozen=True)
class FixedWindowConfig:
    """Fixed-length windowing (rpeak_aligned=B1a, single_beat=B1b, hard=stride)."""

    seq_len: int = 512
    stride: int = 512
    mode: str = "rpeak_aligned"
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
            return {
                "before": self.before,
                "after": self.after,
                "pad_to": self.seq_len,
                "r_peak_offset": self.r_peak_offset,
                "step_beats": self.step_beats,
            }
        return {
            "seq_len": self.seq_len,
            "r_peak_offset": self.r_peak_offset,
            "step_beats": self.step_beats,
        }


@dataclass(frozen=True)
class AdaptiveWindowConfig:
    """Single-beat RR-adaptive windowing."""

    rr: AdaptiveRRConfig = field(default_factory=AdaptiveRRConfig)
    refine_anchor: bool = True

    registry_name: ClassVar[str] = "beat_adaptive_rr_guarded"
    method: ClassVar[str] = "adaptive_rr_interval"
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

    strategy: str = "ann"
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
    windowing: FixedWindowConfig | AdaptiveWindowConfig = field(default_factory=AdaptiveWindowConfig)
    rpeak: RPeakConfig = field(default_factory=RPeakConfig)
    lead: int | str = DEFAULT_LEAD_NAME
    lead_fallback: bool = True
    dataset_name: str = "mitdb"
    data_source: str = "real"
    smoke: bool = False
    save_cache: bool = True
    # WP1 strict contract: drop Q/paced/non-beat windows AFTER computing full RR & guards
    drop_unlabeled: bool = True
    # Automatically export Module-2 canonical .npz files (ds1_full.npz, ds1_train.npz, ds1_val.npz, ds2_test.npz)
    export_canonical_npz: bool = True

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
    if raw_path.is_file() and raw_path.suffix.lower() in {".hea", ".npz"}:
        return [raw_path.stem]
    if raw_path.is_file():
        lines = [line.strip() for line in raw_path.read_text(encoding="utf-8").splitlines()]
        return [line for line in lines if line and not line.startswith("#")]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")
    hea = sorted(path.stem for path in raw_path.glob("*.hea"))
    if hea:
        return hea
    return sorted(path.stem for path in raw_path.glob("*.npz"))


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
    """Preprocess + segment one record, preserving full RR geometry before strict WP1 label filtering."""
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

    anchors: np.ndarray | None = None
    if isinstance(windower, AdaptiveRRWindower):
        windows, spans = windower.apply(normalized, rpeaks, record_id=str(record_id))
        plan = windower.last_plan()
        rpeaks = windower.last_peaks()
        anchors = plan.starts + plan.r_idx
        windowing_meta["adaptive"] = dict(plan.stats)
    elif not cfg.windowing.uses_rpeaks:
        windows, spans = windower.apply(normalized)
    else:
        windows, spans = windower.apply(normalized, rpeaks)

    ann_samples, ann_symbols, ann_ok = _load_annotations(cfg, record_id)
    windowing_meta["annotations_loaded"] = ann_ok
    tol = _label_tolerance(cfg)

    r_sorted = np.asarray(rpeaks, dtype=np.int64)
    if not cfg.windowing.uses_rpeaks and r_sorted.size == 0 and ann_ok:
        # Hard fixed windows do not use R-peaks for slicing, but when annotations are
        # available we populate r_sorted from beat symbols solely for trace/RR context
        # and AAMI label lookup (non-beat symbols excluded; Q/paced still drop under
        # drop_unlabeled=True because aami_strict_label maps them to None).
        r_sorted, _ = filter_beat_annotations(ann_samples, ann_symbols)
    w = cfg.windowing
    kept_indices: list[int] = []
    kept_spans: list[tuple[int, int]] = []
    trace_rows: list[dict[str, Any]] = []
    n_dropped_unlabeled = 0

    for win_idx, (start, end) in enumerate(spans):
        start_i, end_i = int(start), int(end)
        saved_len = int(np.asarray(windows[win_idx]).shape[0]) if len(windows) else end_i - start_i
        length = max(saved_len, end_i - start_i)

        if anchors is not None:
            r_idx_abs = int(anchors[win_idx])
            r_idx_local = int(r_idx_abs - start_i)
        elif isinstance(w, FixedWindowConfig) and w.mode == "single_beat":
            r_idx_abs = start_i + int(w.before)
            # In B1b single_beat_edge_padded, the beat is placed so R sits at r_peak_offset inside seq_len
            r_idx_local = int(w.r_peak_offset)
        elif isinstance(w, FixedWindowConfig) and w.mode == "rpeak_aligned":
            r_idx_abs = start_i + int(w.r_peak_offset)
            r_idx_local = int(w.r_peak_offset)
        elif r_sorted.size:
            lo = int(np.searchsorted(r_sorted, start_i, side="left"))
            hi = int(np.searchsorted(r_sorted, end_i, side="left"))
            if lo < hi:
                # Pick the beat inside [start_i, end_i) closest to the window midpoint
                mid = 0.5 * (start_i + end_i)
                in_win = r_sorted[lo:hi]
                best_pos = int(np.argmin(np.abs(in_win - mid)))
                r_idx_abs = int(in_win[best_pos])
                r_idx_local = int(r_idx_abs - start_i)
            else:
                r_idx_abs = -1
                r_idx_local = -1
        else:
            r_idx_abs = -1
            r_idx_local = -1

        rr_pre, rr_post = rr_context(r_sorted, r_idx_abs, tol)
        y_aami, y_bin = nearest_annotation_label(ann_samples, ann_symbols, r_idx_abs, tol)

        if cfg.drop_unlabeled and ann_ok and (y_bin is None or y_aami is None):
            n_dropped_unlabeled += 1
            continue

        r_ratio = float(r_idx_local / length) if r_idx_local >= 0 and length > 0 else 0.5
        r_ratio = float(np.clip(r_ratio, 1e-3, 1.0 - 1e-3))

        out_idx = len(kept_indices)
        kept_indices.append(win_idx)
        kept_spans.append((start_i, end_i))
        trace_rows.append(
            {
                "record_id": str(record_id),
                "split": str(split_name),
                "segment_idx": int(out_idx),
                "window_idx": int(out_idx),
                "start_sample": start_i,
                "end_sample": end_i,
                "length": int(length),
                "source_length": int(end_i - start_i),
                "r_idx": int(r_idx_abs),
                "r_idx_local": int(r_idx_local),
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
                "anchor_rpeak": int(r_idx_abs),
                "is_record_232": bool(str(record_id) == "232"),
            }
        )

    windowing_meta["n_dropped_unlabeled"] = int(n_dropped_unlabeled)
    windowing_meta["n_kept_after_label_filter"] = int(len(kept_indices))

    if len(kept_indices) == len(spans):
        filtered_windows = windows
    elif windows.dtype == object:
        filtered_windows = np.empty(len(kept_indices), dtype=object)
        for k, idx in enumerate(kept_indices):
            filtered_windows[k] = windows[idx]
    else:
        filtered_windows = (
            windows[kept_indices]
            if kept_indices
            else np.empty((0,) + windows.shape[1:], dtype=np.float32)
        )

    return SegmentRecordResult(
        windows=filtered_windows,
        trace_rows=trace_rows,
        spans=kept_spans,
        rpeaks=rpeaks,
        preprocess=pre,
        rpeak_metadata=rpeak_result.as_trace(),
        windowing_metadata=windowing_meta,
        lead=selection,
    )


# ============================================================================
# Persistence & Module-2 Canonical .npz Export
# ============================================================================
def _int_column(rows: list[dict[str, Any]], name: str, default: int = -1) -> np.ndarray:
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
        r_idx_local=_int_column(rows, "r_idx_local"),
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
        "label_counts": {
            "binary": _count_labels(rows, "y_bin"),
            "aami": _count_labels(rows, "y_aami"),
        },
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


def export_splits_to_canonical_npz(
    processed_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    require_labeled: bool = True,
) -> dict[str, Any]:
    """Bridge Module 1 split artifacts (``{split}.npy`` + ``{split}_trace.csv``) to Module 2 ``.npz``.

    Exports:
    - ``ds1_train.npz`` (inner train split)
    - ``ds1_val.npz`` (inner val split, if non-empty)
    - ``ds1_full.npz`` (merged DS1 = train + val, zero DS2 records — primary TransFusion training file)
    - ``ds2_test.npz`` (locked DS2_Full test split)
    - ``ds2_no202.npz`` & ``ds2_no202_no232.npz`` (parallel audit slices when records 202/232 exist)
    """
    proc = Path(processed_dir).expanduser().resolve()
    dest = Path(out_dir).expanduser().resolve() if out_dir is not None else (proc / "canonical")
    dest.mkdir(parents=True, exist_ok=True)

    meta_path = proc / "metadata.json"
    base_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def _load_one_split(split_name: str) -> dict[str, Any] | None:
        npy_p = proc / f"{split_name}.npy"
        csv_p = proc / f"{split_name}_trace.csv"
        if not npy_p.exists() or not csv_p.exists():
            return None
        arr = np.load(npy_p, allow_pickle=True)
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(arr) != len(rows):
            raise ValueError(f"{split_name}: {len(arr)} windows != {len(rows)} trace rows")
        if len(arr) == 0:
            return None

        beats: list[np.ndarray] = []
        y_bin: list[int] = []
        y_aami: list[int] = []
        r_idx_local: list[int] = []
        r_ratio: list[float] = []
        record_ids: list[str] = []

        for sample, row in zip(arr, rows):
            yb_raw = row.get("y_bin", "")
            ya_raw = row.get("y_aami", "")
            if require_labeled and (yb_raw in ("", None) or ya_raw in ("", None)):
                continue
            w1d = np.asarray(sample, dtype=np.float32)
            if w1d.ndim == 2:
                w1d = w1d[:, 0]
            beats.append(w1d.astype(np.float32, copy=False))
            y_bin.append(int(float(yb_raw)) if yb_raw not in ("", None) else -1)
            y_aami.append(int(float(ya_raw)) if ya_raw not in ("", None) else -1)
            loc_raw = row.get("r_idx_local", "")
            if loc_raw not in ("", None):
                r_idx_local.append(int(float(loc_raw)))
            else:
                r_idx_local.append(int(round(float(row.get("r_ratio", 0.5)) * len(w1d))))
            r_ratio.append(float(row.get("r_ratio", 0.5)))
            record_ids.append(str(row.get("record_id", "")))

        if not beats:
            return None
        return {
            "beats": beats,
            "y_binary": np.asarray(y_bin, dtype=np.int64),
            "y_aami": np.asarray(y_aami, dtype=np.int64),
            "r_idx": np.asarray(r_idx_local, dtype=np.int64),
            "r_ratio": np.asarray(r_ratio, dtype=np.float32),
            "record_ids": np.asarray(record_ids, dtype=str),
        }

    train_d = _load_one_split("train")
    val_d = _load_one_split("val")
    test_d = _load_one_split("test")

    exported: dict[str, str] = {}
    summary: dict[str, Any] = {}

    def _write(name: str, payload: dict[str, Any], split_label: str) -> None:
        out_p = dest / f"{name}.npz"
        save_ecg_beats_npz(
            out_p,
            beats=payload["beats"],
            y_binary=payload["y_binary"],
            y_aami=payload["y_aami"],
            r_idx=payload["r_idx"],
            r_ratio=payload["r_ratio"],
            record_ids=payload["record_ids"],
            extra_meta={
                "split": split_label,
                "windowing_method": base_meta.get("windowing_method", "unknown"),
                "norm_method": base_meta.get("preprocess", {}).get("norm_method", "unknown"),
                "fs": base_meta.get("preprocess", {}).get("fs", 360.0),
                "split_fingerprint": base_meta.get("split_fingerprint", ""),
            },
        )
        exported[name] = str(out_p)
        summary[name] = {
            "n_beats": int(len(payload["beats"])),
            "records": sorted(set(payload["record_ids"].tolist())),
        }

    if train_d is not None:
        _write("ds1_train", train_d, "ds1_train")
    if val_d is not None:
        _write("ds1_val", val_d, "ds1_val")

    if train_d is not None or val_d is not None:
        parts = [p for p in (train_d, val_d) if p is not None]
        ds1_full = {
            "beats": sum((p["beats"] for p in parts), []),
            "y_binary": np.concatenate([p["y_binary"] for p in parts]),
            "y_aami": np.concatenate([p["y_aami"] for p in parts]),
            "r_idx": np.concatenate([p["r_idx"] for p in parts]),
            "r_ratio": np.concatenate([p["r_ratio"] for p in parts]),
            "record_ids": np.concatenate([p["record_ids"] for p in parts]),
        }
        if test_d is not None:
            overlap = set(ds1_full["record_ids"].tolist()) & set(test_d["record_ids"].tolist())
            if overlap:
                raise ValueError(f"Inter-patient leakage between DS1 and DS2: {sorted(overlap)}")
        _write("ds1_full", ds1_full, "ds1_full")

    if test_d is not None:
        _write("ds2_test", test_d, "ds2_full")
        # Parallel DS2 audit slices (DS2_No202 and DS2_No202_No232)
        for slice_name, exclude in (
            ("ds2_no202", {"202"}),
            ("ds2_no202_no232", {"202", "232"}),
        ):
            keep = np.asarray([r not in exclude for r in test_d["record_ids"]], dtype=bool)
            if keep.any() and not keep.all():
                sub = {
                    "beats": [b for b, m in zip(test_d["beats"], keep) if m],
                    "y_binary": test_d["y_binary"][keep],
                    "y_aami": test_d["y_aami"][keep],
                    "r_idx": test_d["r_idx"][keep],
                    "r_ratio": test_d["r_ratio"][keep],
                    "record_ids": test_d["record_ids"][keep],
                }
                _write(slice_name, sub, slice_name)

    manifest_path = dest / "canonical_manifest.json"
    manifest_path.write_text(
        json.dumps({"files": exported, "summary": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"out_dir": str(dest), "files": exported, "summary": summary}


def _build_metadata(cfg: SegmentationConfig, counts: dict[str, int], fingerprint: str) -> dict[str, Any]:
    split_dict = cfg.split.as_dict()
    if cfg.split.paced:
        split_dict["paced"] = list(cfg.split.paced)
    windowing_meta = _windowing_metadata(cfg)
    w = cfg.windowing
    wp2: dict[str, Any] = {
        "window": windowing_meta.get("window", "multi_beat"),
        "anchor_refinement": _anchor_refinement(cfg),
        "drop_unlabeled": bool(cfg.drop_unlabeled),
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
    ds1_records = set(cfg.split.train) | set(cfg.split.val)
    ds2_records = set(cfg.split.test)
    same_201_202 = ({"201", "202"} <= ds1_records) or ({"201", "202"} <= ds2_records)
    flag_232 = (
        cfg.split.flag_232()
        if hasattr(cfg.split, "flag_232")
        else {
            "record_id": "232",
            "in_test": "232" in ds2_records,
            "in_train": "232" in set(cfg.split.train),
            "in_val": "232" in set(cfg.split.val),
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
            "record_232": flag_232,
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
        "windowing_method": windowing_meta["windowing_method"],
        "windowing_registry": windowing_meta["windowing_registry"],
        "wp2": wp2,
        "rpeak": asdict(cfg.rpeak),
        "leakage_check": "passed",
        "constraints": {
            "inter_patient": True,
            "test_independent": True,
            "records_201_202_same_split": bool(same_201_202),
            "single_channel_default": True,
            "per_record_processing": True,
        },
    }


def _records_by_split(cfg: SegmentationConfig) -> dict[str, list[str]]:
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
        if not records:
            continue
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
    written = save_split_manifest(cfg.split, output_dir / "split", raw_data_dir=cfg.raw_data_dir)
    metadata["split_manifest"] = (
        written["manifest"] if isinstance(written, dict) and "manifest" in written else written
    )
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    canonical_info = None
    if cfg.export_canonical_npz:
        canonical_info = export_splits_to_canonical_npz(
            output_dir, require_labeled=cfg.drop_unlabeled
        )
        metadata["canonical_npz"] = canonical_info
        with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {
        "output_dir": str(output_dir),
        "counts": counts,
        "metadata": metadata,
        "canonical_npz": canonical_info,
    }


def run_fixed_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    if not isinstance(cfg.windowing, FixedWindowConfig):
        raise ValueError("run_fixed_segmentation expects a FixedWindowConfig")
    return run_segmentation(cfg)


def run_adaptive_segmentation(cfg: SegmentationConfig) -> dict[str, Any]:
    if not isinstance(cfg.windowing, AdaptiveWindowConfig):
        raise ValueError("run_adaptive_segmentation expects an AdaptiveWindowConfig")
    return run_segmentation(cfg)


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

