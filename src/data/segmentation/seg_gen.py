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
    aami_strict_label,
    binary_label,
    build_dataset_split,
    check_leakage_data,
    check_smoke_leakage_data,
    save_split_manifest,
    split_fingerprint,
)
from src.data.processing import (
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
    SingleBeatFixedWindowing,
)
from src.data.features.rpeak_sources import (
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
    length-``seq_len`` window with the given ``stride``.  ``mode="single_beat"``
    is the WP2 B1b baseline: take ``before + after`` samples around each R and
    edge-pad them to ``seq_len`` with the R at ``r_peak_offset``.
    """

    seq_len: int = 512
    stride: int = 512
    mode: str = "rpeak_aligned"  # "rpeak_aligned" | "hard" | "single_beat"
    r_peak_offset: int = 256
    step_beats: int = 2
    before: int = 108
    after: int = 180

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be > 0")
        if self.stride <= 0:
            raise ValueError("stride must be > 0")
        if self.mode not in {"rpeak_aligned", "hard", "single_beat"}:
            raise ValueError("mode must be 'rpeak_aligned', 'hard' or 'single_beat'")
        if self.step_beats <= 0:
            raise ValueError("step_beats must be > 0")
        if not (0 <= self.r_peak_offset < self.seq_len):
            raise ValueError("r_peak_offset must be within [0, seq_len - 1]")
        if self.mode == "single_beat" and self.before + self.after > self.seq_len:
            raise ValueError("before + after must fit inside seq_len")

    @property
    def method(self) -> str:
        if self.mode == "rpeak_aligned":
            return "fixed_rpeak_aligned"
        if self.mode == "single_beat":
            return "fixed_single_beat_padded"
        return "hard_fixed"


@dataclass(frozen=True)
class AdaptiveWindowConfig:
    """Single-beat RR-interval adaptive windowing (WP2 contract)."""

    method: str = "II"  # "I" | "II" (both single-beat now; kept for compatibility)
    K: int = 16
    eta_w: float = 0.9
    eta_cmin: float = 0.45
    eta_cmax: float = 1.45
    eta_l: float = 0.5
    eta_r: float = 0.5
    min_interval_s: float = 0.2
    max_interval_s: float = 2.0
    min_len: int = 144
    max_len: int = 540
    pause_cap: int = 504
    refine_half: int = 18
    refine_anchor: bool = True

    def __post_init__(self) -> None:
        if self.method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        if self.K <= 0:
            raise ValueError("K must be > 0")
        if self.min_len <= 0 or self.max_len < self.min_len:
            raise ValueError("Require 0 < min_len <= max_len")
        if self.pause_cap < self.min_len:
            raise ValueError("pause_cap must be >= min_len")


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
            min_len=cfg.windowing.min_len,
            max_len=cfg.windowing.max_len,
            pause_cap=cfg.windowing.pause_cap,
            refine_half=cfg.windowing.refine_half,
            refine_anchor=cfg.windowing.refine_anchor,
        )
        return AdaptiveRRWindower(segmenter, method=cfg.windowing.method)
    if cfg.windowing.mode == "hard":
        return HardFixedWindowing(seq_len=cfg.windowing.seq_len, stride=cfg.windowing.stride)
    if cfg.windowing.mode == "single_beat":
        return SingleBeatFixedWindowing(
            before=cfg.windowing.before,
            after=cfg.windowing.after,
            pad_to=cfg.windowing.seq_len,
            r_peak_offset=cfg.windowing.r_peak_offset,
            step_beats=cfg.windowing.step_beats,
        )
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
                "window": "single_beat",
                "length_gate": [int(cfg.windowing.min_len), int(cfg.windowing.max_len)],
                "rr_pause_cap": int(cfg.windowing.pause_cap),
                "anchor_refinement": "argmax|x-median|",
            }
        )
        return meta
    meta = asdict(cfg.windowing)
    meta.update({"windowing_method": cfg.windowing.method})
    if cfg.windowing.mode == "single_beat":
        meta.update(
            {
                "window": "single_beat",
                "source_len": int(cfg.windowing.before + cfg.windowing.after),
                "padded_to": int(cfg.windowing.seq_len),
                "padding": "edge",
            }
        )
    return meta


def _load_atr_annotations(
    raw_dir: str | Path, record_id: str
) -> tuple[np.ndarray, list[str]]:
    """Read MIT-BIH sample indices and symbols for one record."""
    import wfdb

    ann = wfdb.rdann(str(Path(raw_dir) / str(record_id)), "atr")
    return np.asarray(ann.sample, dtype=np.int64), [str(sym) for sym in ann.symbol]


def _nearest_annotation_label(
    samples: np.ndarray,
    symbols: list[str],
    r_idx: int,
    tolerance: int,
) -> tuple[int | None, int | None]:
    """Return ``(y_aami, y_bin)`` for the annotation nearest ``r_idx``.

    Q / paced / non-beat symbols map to ``None`` per the strict WP1 contract.
    Returns ``(None, None)`` when no annotation lies within ``tolerance``.
    """
    if samples.size == 0 or r_idx < 0:
        return None, None
    pos = int(np.searchsorted(samples, int(r_idx)))
    candidates = [pos] if pos < samples.size else []
    if pos > 0:
        candidates.append(pos - 1)
    if not candidates:
        return None, None
    best = min(candidates, key=lambda k: abs(int(samples[k]) - int(r_idx)))
    if abs(int(samples[best]) - int(r_idx)) > int(tolerance):
        return None, None
    symbol = symbols[best]
    return aami_strict_label(symbol), binary_label(symbol)


def _rr_context(rpeaks: np.ndarray, r_idx: int, tolerance: int = 36) -> tuple[int, int]:
    """Return ``(rr_pre, rr_post)`` around the nearest peak in ``rpeaks``."""
    peaks = np.asarray(rpeaks, dtype=np.int64).reshape(-1)
    if peaks.size == 0 or r_idx < 0:
        return -1, -1
    pos = int(np.argmin(np.abs(peaks - int(r_idx))))
    if abs(int(peaks[pos]) - int(r_idx)) > int(tolerance):
        return -1, -1
    rr_pre = int(peaks[pos] - peaks[pos - 1]) if pos > 0 else -1
    rr_post = int(peaks[pos + 1] - peaks[pos]) if pos + 1 < peaks.size else -1
    return rr_pre, rr_post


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
    adaptive_result = None
    if isinstance(windower, AdaptiveRRWindower):
        adaptive_result = windower.last_result()
        if adaptive_result is not None:
            windowing_meta["adaptive"] = {
                "status_counts": adaptive_result.status_counts(),
                "n_rr_intervals": len(adaptive_result.intervals),
                "segments_I": len(adaptive_result.segments_I),
                "segments_II": len(adaptive_result.segments_II),
            }
            # Adaptive windows are anchored on refined peaks.
            rpeaks = np.asarray(adaptive_result.rpeaks, dtype=np.int64)

    # Annotations are needed for the WP2 per-beat labels.
    try:
        ann_samples, ann_symbols = _load_atr_annotations(cfg.raw_data_dir, record_id)
    except Exception:
        ann_samples, ann_symbols = np.empty(0, dtype=np.int64), []
    label_tolerance = max(36, 2 * int(getattr(cfg.windowing, "refine_half", 18)))

    trace_rows: list[dict[str, Any]] = []
    r_sorted = np.asarray(rpeaks, dtype=np.int64)
    detections = list(adaptive_result.detections) if adaptive_result is not None else []
    is_single_beat = (
        isinstance(cfg.windowing, FixedWindowConfig)
        and cfg.windowing.mode == "single_beat"
    )

    for win_idx, (start, end) in enumerate(spans):
        start_i, end_i = int(start), int(end)
        saved_len = int(np.asarray(windows[win_idx]).shape[0]) if len(windows) else end_i - start_i

        # Resolve the R anchor for this window.
        rr_pre = rr_post = -1
        if detections and win_idx < len(detections):
            det = detections[win_idx]
            r_idx = int(det.r_idx)
            rr_pre, rr_post = int(det.rr_pre), int(det.rr_post)
        elif is_single_beat:
            r_idx = start_i + int(cfg.windowing.before)
            rr_pre, rr_post = _rr_context(r_sorted, r_idx, label_tolerance)
        elif isinstance(cfg.windowing, FixedWindowConfig) and cfg.windowing.mode == "rpeak_aligned":
            r_idx = start_i + int(cfg.windowing.r_peak_offset)
            rr_pre, rr_post = _rr_context(r_sorted, r_idx, label_tolerance)
        elif r_sorted.size:
            lo = int(np.searchsorted(r_sorted, start_i, side="left"))
            r_idx = int(r_sorted[lo]) if lo < r_sorted.size and int(r_sorted[lo]) < end_i else -1
            rr_pre, rr_post = _rr_context(r_sorted, r_idx, label_tolerance)
        else:
            r_idx = -1

        y_aami, y_bin = _nearest_annotation_label(
            ann_samples, ann_symbols, r_idx, label_tolerance
        )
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


def _int_column(rows: list[dict[str, Any]], name: str, default: int = -1) -> np.ndarray:
    """Read an integer trace column, mapping blank/None to ``default``."""
    values: list[int] = []
    for row in rows:
        raw = row.get(name, default)
        if raw in ("", None):
            values.append(int(default))
        else:
            values.append(int(float(raw)))
    return np.asarray(values, dtype=np.int64)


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
    rows = result.trace_rows
    np.savez_compressed(
        npz_path,
        raw=result.preprocess.raw,
        filtered=result.preprocess.filtered,
        normalized=result.preprocess.normalized,
        rpeaks=np.asarray(result.rpeaks, dtype=np.int64),
        spans=spans,
        # WP2 per-beat record (one entry per saved window).
        r_idx=_int_column(rows, "r_idx"),
        rr_pre=_int_column(rows, "rr_pre"),
        rr_post=_int_column(rows, "rr_post"),
        y_bin=_int_column(rows, "y_bin"),
        y_aami=_int_column(rows, "y_aami"),
        length=_int_column(rows, "length", 0),
        record_id=np.asarray([str(record_id)] * len(rows), dtype=object),
    )
    binary_counts: dict[str, int] = {}
    aami_counts: dict[str, int] = {}
    for row in rows:
        ybin = row.get("y_bin", "")
        yaami = row.get("y_aami", "")
        bin_key = str(ybin) if ybin not in ("", None) else "dropped"
        aami_key = str(yaami) if yaami not in ("", None) else "dropped"
        binary_counts[bin_key] = binary_counts.get(bin_key, 0) + 1
        aami_counts[aami_key] = aami_counts.get(aami_key, 0) + 1
    meta = {
        "record_id": str(record_id),
        "split": str(split_name),
        "is_record_232": bool(str(record_id) == "232"),
        "preprocess": result.preprocess.metadata,
        "rpeak": result.rpeak_metadata,
        "windowing": result.windowing_metadata,
        "spans": [[int(s), int(e)] for s, e in result.spans],
        "n_windows": len(result.spans),
        "label_counts": {"binary": binary_counts, "aami": aami_counts},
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
        "source_length",
        "r_idx",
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
    wp2: dict[str, Any] = {
        "window": windowing_meta.get("window", "multi_beat"),
        "anchor_refinement": "argmax|x-median|",
        "label_contract": {
            "binary": "0=N, 1=S|V|F",
            "aami": "0=N, 1=S, 2=V, 3=F; Q and non-beat annotations dropped",
        },
    }
    if isinstance(cfg.windowing, AdaptiveWindowConfig):
        wp2.update(
            {
                "family": "B2_adaptive_single_beat",
                "K": int(cfg.windowing.K),
                "rr_double_check": [
                    float(cfg.windowing.eta_cmin),
                    float(cfg.windowing.eta_cmax),
                ],
                "rr_pause_cap": int(cfg.windowing.pause_cap),
                "length_gate": [int(cfg.windowing.min_len), int(cfg.windowing.max_len)],
            }
        )
    elif isinstance(cfg.windowing, FixedWindowConfig):
        family = {
            "rpeak_aligned": "B1a_fixed_512_rpeak",
            "single_beat": "B1b_single_beat_288_padded_512",
            "hard": "fixed_hard",
        }[cfg.windowing.mode]
        wp2["family"] = family
        if cfg.windowing.mode == "single_beat":
            wp2.update(
                {
                    "before": int(cfg.windowing.before),
                    "after": int(cfg.windowing.after),
                    "source_len": int(cfg.windowing.before + cfg.windowing.after),
                    "padded_to": int(cfg.windowing.seq_len),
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





def segment_records_to_npz(
    records: Sequence[Dict[str, Any]],
    out_path: Union[str, Path],
    method: str = "adaptive_rr",
    adaptive_cfg: Optional[AdaptiveRRConfig] = None,
    fixed_cfg: Optional[FixedWindowConfig] = None,
) -> Dict[str, Any]:
    """
    Batch-segment a list of already-preprocessed DS1 or DS2 recordings and save
    directly into the canonical `.npz` format consumed by Modules 2 & 3.

    Each entry in `records` must be a dict containing:
      - `record_id`: str/int (e.g. '101', '202', '232')
      - `signal`: 1D float32 preprocessed MLII array
      - `r_peaks`: 1D int array of all cardiac R-peaks (sorted)
      - `y_binary`: 1D int array (0=Normal, 1=Abnormal) aligned with `r_peaks`
      - optional `y_aami`: 1D array ('N','S','V','F','Q') aligned with `r_peaks`
      - optional `keep_mask`: 1D bool mask (e.g., True for N/S/V/F, False for Q)

    Args:
        method: One of `"adaptive_rr"`, `"fixed512_raw"`, or `"fixed512_edge_pad"`.
    """
    all_beats: List[np.ndarray] = []
    all_y_bin: List[np.ndarray] = []
    all_y_aami: List[np.ndarray] = []
    all_r_idx: List[np.ndarray] = []
    all_r_ratio: List[np.ndarray] = []
    all_rec_ids: List[np.ndarray] = []
    per_record_stats: List[Dict[str, Any]] = []

    has_aami = all(rec.get("y_aami") is not None for rec in records)

    for rec in records:
        if method == "adaptive_rr":
            res = segment_adaptive_rr(
                signal=rec["signal"],
                r_peaks=rec["r_peaks"],
                y_binary=rec["y_binary"],
                y_aami=rec.get("y_aami"),
                keep_mask=rec.get("keep_mask"),
                record_id=str(rec["record_id"]),
                cfg=adaptive_cfg,
            )
        elif method == "fixed512_raw":
            fcfg = fixed_cfg or FixedWindowConfig(window_len=512, r_offset=256, mode="raw")
            res = segment_fixed_window(
                signal=rec["signal"],
                r_peaks=rec["r_peaks"],
                y_binary=rec["y_binary"],
                y_aami=rec.get("y_aami"),
                keep_mask=rec.get("keep_mask"),
                record_id=str(rec["record_id"]),
                cfg=fcfg,
            )
        elif method == "fixed512_edge_pad":
            fcfg = fixed_cfg or FixedWindowConfig(
                window_len=512, r_offset=256, mode="single_beat_edge_pad"
            )
            res = segment_fixed_window(
                signal=rec["signal"],
                r_peaks=rec["r_peaks"],
                y_binary=rec["y_binary"],
                y_aami=rec.get("y_aami"),
                keep_mask=rec.get("keep_mask"),
                record_id=str(rec["record_id"]),
                cfg=fcfg,
                adaptive_cfg=adaptive_cfg,
            )
        else:
            raise ValueError(f"Unsupported method: {method}")

        per_record_stats.append(res["stats"])
        if len(res["beats"]) == 0:
            continue
        all_beats.extend(res["beats"])
        all_y_bin.append(res["y_binary"])
        all_r_idx.append(res["r_idx"])
        all_r_ratio.append(res["r_ratio"])
        all_rec_ids.append(res["record_ids"])
        if has_aami and res["y_aami"] is not None:
            all_y_aami.append(res["y_aami"])

    y_bin_cat = np.concatenate(all_y_bin, axis=0) if all_y_bin else np.zeros((0,), dtype=np.int64)
    r_idx_cat = np.concatenate(all_r_idx, axis=0) if all_r_idx else np.zeros((0,), dtype=np.int32)
    r_ratio_cat = (
        np.concatenate(all_r_ratio, axis=0) if all_r_ratio else np.zeros((0,), dtype=np.float32)
    )
    rec_ids_cat = np.concatenate(all_rec_ids, axis=0) if all_rec_ids else np.zeros((0,), dtype=str)
    y_aami_cat = np.concatenate(all_y_aami, axis=0) if (has_aami and all_y_aami) else None

    lens_all = np.asarray([len(b) for b in all_beats], dtype=np.int32)
    total_contam = sum(
        s["n_kept"] * (s["neighbor_rpeak_contamination_pct"] / 100.0) for s in per_record_stats
    )
    meta = {
        "method": method,
        "n_records": len(records),
        "n_beats": int(len(all_beats)),
        "len_min": int(lens_all.min()) if len(lens_all) else 0,
        "len_median": float(np.median(lens_all)) if len(lens_all) else 0.0,
        "len_max": int(lens_all.max()) if len(lens_all) else 0,
        "overall_neighbor_contamination_pct": (
            round(100.0 * total_contam / len(all_beats), 3) if len(all_beats) else 0.0
        ),
        "adaptive_cfg": asdict(adaptive_cfg or AdaptiveRRConfig()),
        "fixed_cfg": asdict(fixed_cfg or FixedWindowConfig()),
    }

    saved_path = save_ecg_beats_npz(
        path=out_path,
        beats=all_beats,
        y_binary=y_bin_cat,
        r_idx=r_idx_cat,
        r_ratio=r_ratio_cat,
        y_aami=y_aami_cat,
        record_ids=rec_ids_cat,
        extra_meta=meta,
    )
    return {
        "path": str(saved_path),
        "meta": meta,
        "per_record_stats": per_record_stats,
}


def _make_multiregime_synthetic_strip(
    fs: float = 360.0, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a continuous ~125 s 360 Hz ECG strip containing:
      - Normal sinus rhythm (~75 bpm, RR ~ 288)
      - Sinus tachycardia (~135 bpm, RR ~ 160)
      - Sinus bradycardia (~48 bpm, RR ~ 450)
      - PVC ectopic beats (short coupling RR ~ 145 + compensatory pause RR ~ 480)
      - One 2.2 s long pause (RR = 792 > RR_cap=504) + one 'Q' beat to test keep_mask
    """
    rng = np.random.default_rng(seed)
    rr_plan: List[Tuple[int, int, str]] = []  # (rr_to_this_beat, y_bin, y_aami)

    # 45 Normal sinus beats (~75 bpm)
    for _ in range(45):
        rr_plan.append((int(rng.normal(288, 12)), 0, "N"))
    # 35 Sinus tachycardia beats (~135 bpm)
    for _ in range(35):
        rr_plan.append((int(rng.normal(162, 6)), 0, "N"))
    # 25 Sinus bradycardia beats (~48 bpm)
    for _ in range(25):
        rr_plan.append((int(rng.normal(450, 18)), 0, "N"))
    # 10 PVC couplets: Normal -> short PVC -> compensatory pause Normal
    for _ in range(10):
        rr_plan.append((int(rng.normal(288, 10)), 0, "N"))
        rr_plan.append((int(rng.normal(148, 8)), 1, "V"))
        rr_plan.append((int(rng.normal(480, 15)), 0, "N"))
    # 1 extreme 2.2s pause + 1 'Q' unclassifiable beat + 10 Normal recovery beats
    rr_plan.append((792, 0, "N"))
    rr_plan.append((288, 1, "Q"))
    for _ in range(10):
        rr_plan.append((int(rng.normal(288, 10)), 0, "N"))

    r_peaks_list: List[int] = []
    y_bin_list: List[int] = []
    y_aami_list: List[str] = []
    cur = 400
    for rr, yb, ya in rr_plan:
        cur += max(rr, 100)
        r_peaks_list.append(cur)
        y_bin_list.append(yb)
        y_aami_list.append(ya)

    total_len = r_peaks_list[-1] + 500
    sig = rng.normal(0.0, 0.03, size=total_len).astype(np.float32)

    # Stamp clean P-QRS-T beats centered strictly at each R-peak
    t_rel = np.arange(-120, 161, dtype=np.float32)
    for rp, yb in zip(r_peaks_list, y_bin_list):
        if yb == 0:
            wave = (
                0.25 * np.exp(-0.5 * ((t_rel + 52.0) / 10.0) ** 2)
                - 0.30 * np.exp(-0.5 * ((t_rel + 10.0) / 3.5) ** 2)
                + 3.50 * np.exp(-0.5 * (t_rel / 4.5) ** 2)
                - 0.55 * np.exp(-0.5 * ((t_rel - 11.0) / 4.0) ** 2)
                + 0.70 * np.exp(-0.5 * ((t_rel - 75.0) / 18.0) ** 2)
            )
        else:
            wave = (
                2.80 * np.exp(-0.5 * (t_rel / 11.0) ** 2)
                - 1.40 * np.exp(-0.5 * ((t_rel - 22.0) / 11.0) ** 2)
                - 0.85 * np.exp(-0.5 * ((t_rel - 80.0) / 22.0) ** 2)
            )
        s0, e0 = rp - 120, rp + 161
        sig[s0:e0] += wave.astype(np.float32)

    r_peaks = np.asarray(r_peaks_list, dtype=np.int64)
    y_bin = np.asarray(y_bin_list, dtype=np.int64)
    y_aami = np.asarray(y_aami_list)
    keep_mask = y_aami != "Q"
    return sig, r_peaks, y_bin, y_aami, keep_mask

