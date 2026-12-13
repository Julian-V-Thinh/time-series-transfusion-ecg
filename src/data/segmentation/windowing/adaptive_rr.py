"""
The Niroshana et al. (2023) adaptive window is a **single beat** window around
a critical point ``R`` whose width follows the local RR interval::

    [R - ceil(eta_l * C-bar),  R + ceil(eta_r * C-bar)]

with ``C-bar`` the moving average of the last ``K`` RR intervals.  This module
implements the project's WP2 contract:

* R-peaks come from the MIT-BIH annotations (``ann``); each annotated R is
  refined to ``argmax_t |x(t) - median(x)|`` inside a small neighbourhood,
* ``C-bar`` is a sliding mean over ``K = 16`` RR intervals,
* every RR is double-checked against ``[0.45, 1.45] * C-bar``,
* pauses are capped at ``RR = 504`` samples (1.4 s at 360 Hz),
* every window length is clamped to ``L_j in [144, 540]`` samples,
* windows are kept to one R-peak whenever the local RR allows it.

Two boundary sets are exposed for backwards compatibility.  They are identical
now that each window is a single beat, but ``segments_I`` / ``segments_II``
remain available for older callers.

Per-beat context (``r_idx``, ``rr_pre``, ``rr_post``, ``length``) is attached to
:class:`RRDetection` so :mod:`src.data.segmentation.seg_gen` can persist it in the
trace next to each window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .base import BaseWindower

from src.data.feature import HamiltonTompkinsConfig, HamiltonTompkinsDetector

# [Loại]_[Cơ chế]_[Ràng buộc]

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import BaseWindower
from .registry import register_windower
from src.data.feature.rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector

__all__ = [
    "AdaptiveRRConfig",
    "WindowPlan",
    "plan_windows",
    "segment_beats",
    "segment_adaptive_rr",
    "refine_rpeaks_argmax_median",
    "sanitize_rpeaks",
    "AdaptiveRRIntervalSegmenter",
    "AdaptiveRRWindower",
    "RRintervalAdaptiveWindowing",
    "AdaptiveRRintervalWindowing",
]

_REF_FS = 360.0


# ============================================================================
# Config
# ============================================================================
@dataclass(frozen=True)
class AdaptiveRRConfig:
    """Segmentation parameters. Sample-based defaults are for 360 Hz;
    use :meth:`for_fs` for other sampling rates."""

    fs: float = 360.0
    fifo_k: int = 16
    rr_min_init: int = 108       # 0.30 s: physiological lower bound (FIFO init / retrack)
    rr_max_init: int = 720       # 2.00 s: physiological upper bound
    ratio_low: float = 0.45      # accept RR if >= ratio_low  * mean(FIFO)
    ratio_high: float = 1.45     # accept RR if <= ratio_high * mean(FIFO)
    rr_cap: int = 504            # 1.40 s: cap so pauses do not inflate the window
    alpha_left: float = 0.38     # pre-R fraction of the (capped) left RR
    alpha_right: float = 0.52    # post-R fraction of the (capped) right RR
    guard_samples: int = 36      # 100 ms clearance from neighbouring R-peaks
    min_len: int = 144           # 0.40 s
    max_len: int = 540           # 1.50 s
    retrack_patience: int = 3    # consistent outliers needed to re-anchor FIFO
    retrack_tol: float = 0.35    # outliers must lie within median*(1 +/- tol)
    refine_half: int = 18        # +/-50 ms anchor refinement

    def __post_init__(self) -> None:
        if self.fs <= 0 or self.fifo_k <= 0:
            raise ValueError("fs and fifo_k must be > 0")
        if not (0 < self.ratio_low < 1 < self.ratio_high):
            raise ValueError("Require 0 < ratio_low < 1 < ratio_high")
        if not (0 < self.rr_min_init <= self.rr_max_init):
            raise ValueError("Require 0 < rr_min_init <= rr_max_init")
        if self.alpha_left <= 0 or self.alpha_right <= 0:
            raise ValueError("alpha_left / alpha_right must be > 0")
        if self.guard_samples < 0 or self.refine_half < 0:
            raise ValueError("guard_samples / refine_half must be >= 0")
        if not (0 < self.min_len <= self.max_len):
            raise ValueError("Require 0 < min_len <= max_len")
        if self.rr_cap < self.min_len:
            raise ValueError("rr_cap must be >= min_len")
        if self.retrack_patience < 1 or not (0 < self.retrack_tol < 1):
            raise ValueError("retrack_patience >= 1 and 0 < retrack_tol < 1 required")

    @property
    def frac_left(self) -> float:
        return self.alpha_left / (self.alpha_left + self.alpha_right)

    @classmethod
    def for_fs(cls, fs: float, **overrides: Any) -> "AdaptiveRRConfig":
        """Rescale every sample-count default from 360 Hz to ``fs``."""
        s = float(fs) / _REF_FS
        base = cls()
        scaled = {
            name: max(1, int(round(getattr(base, name) * s)))
            for name in ("rr_min_init", "rr_max_init", "rr_cap", "guard_samples",
                         "min_len", "max_len", "refine_half")
        }
        return replace(base, fs=float(fs), **{**scaled, **overrides})


# ============================================================================
# Peak utilities
# ============================================================================
def refine_rpeaks_argmax_median(
    signal: np.ndarray, peaks: Sequence[int], half_window: int = 18
) -> np.ndarray:
    """Snap each anchor to ``argmax |x - median(x)|`` within +/- ``half_window``.

    Returns an array of the SAME length/order as ``peaks`` (no de-duplication,
    so label alignment is preserved). Anchors outside the signal are unchanged;
    use :func:`sanitize_rpeaks` afterwards.
    """
    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    anchors = np.asarray(peaks, dtype=np.int64).reshape(-1)
    out = anchors.copy()
    if x.size == 0 or anchors.size == 0:
        return out
    dev = np.abs(x - float(np.median(x)))
    for k, p in enumerate(anchors):
        lo, hi = max(0, int(p) - half_window), min(x.size, int(p) + half_window + 1)
        if hi > lo:
            out[k] = lo + int(np.argmax(dev[lo:hi]))
    return out


def sanitize_rpeaks(peaks: Sequence[int], n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Round, drop out-of-range, sort, de-duplicate.

    Returns ``(clean_peaks, origin)`` where ``origin[k]`` is the index in the
    ORIGINAL ``peaks`` array of ``clean_peaks[k]`` (first occurrence wins).
    """
    raw = np.rint(np.asarray(peaks, dtype=np.float64)).astype(np.int64).reshape(-1)
    idx = np.flatnonzero((raw >= 0) & (raw < int(n_samples)))
    uniq, first = np.unique(raw[idx], return_index=True)
    return uniq, idx[first]


# ============================================================================
# Pass 1: RR reference (FIFO mean + per-interval verdict)
# ============================================================================
def _init_rr_fifo(peaks: np.ndarray, cfg: AdaptiveRRConfig) -> Deque[float]:
    """Seed the FIFO with the first ``fifo_k`` physiological RR intervals.

    NOTE: seeding looks ahead in the record (non-causal) for the first K beats.
    """
    fifo: Deque[float] = deque(maxlen=cfg.fifo_k)
    if len(peaks) >= 2:
        rr = np.diff(peaks)
        phys = rr[(rr >= cfg.rr_min_init) & (rr <= cfg.rr_max_init)]
        if phys.size:
            fifo.extend(float(v) for v in phys[: cfg.fifo_k])
        else:
            fifo.append(float(np.clip(np.median(rr), cfg.rr_min_init, cfg.rr_cap)))
    else:
        fifo.append(float(round(0.80 * cfg.fs)))  # 75 bpm fallback
    return fifo


def _track_rr_reference(
    peaks: np.ndarray, cfg: AdaptiveRRConfig
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Return ``(ref_mean[n], interval_ok[n-1], n_outliers, n_retracks)``.

    ``ref_mean[j]``     FIFO mean available when beat j is cut (history up to
                        and including interval j-1).
    ``interval_ok[i]``  single verdict for interval i (peaks[i] -> peaks[i+1]),
                        shared by beat i (right side) and beat i+1 (left side).
    """
    n = len(peaks)
    rr = np.diff(peaks)
    fifo = _init_rr_fifo(peaks, cfg)
    ref_mean = np.empty(n, dtype=np.float64)
    ok_arr = np.zeros(max(n - 1, 0), dtype=bool)
    pending: List[float] = []
    n_outliers = n_retracks = 0

    def mean() -> float:
        return sum(fifo) / len(fifo)

    for j in range(n):
        if j > 0:
            v = float(rr[j - 1])
            m = mean()
            ok = cfg.ratio_low * m <= v <= cfg.ratio_high * m
            if ok:
                fifo.append(v)
                pending.clear()
            else:
                n_outliers += 1
                if cfg.rr_min_init <= v <= cfg.rr_max_init:
                    # Possible sustained rate change; isolated ectopics must not
                    # corrupt the FIFO, so wait for `patience` consistent values.
                    pending.append(v)
                    if len(pending) >= cfg.retrack_patience:
                        med = float(np.median(pending))
                        lo, hi = (1 - cfg.retrack_tol) * med, (1 + cfg.retrack_tol) * med
                        if all(lo <= p <= hi for p in pending):
                            fifo.clear()
                            fifo.extend(pending)
                            pending.clear()
                            n_retracks += 1
                            m = mean()
                            ok = cfg.ratio_low * m <= v <= cfg.ratio_high * m
                        else:
                            pending.pop(0)  # e.g. PVC + compensatory pause
                else:
                    pending.clear()  # pause / artefact: not a rate change
            ok_arr[j - 1] = ok
        ref_mean[j] = mean()
    return ref_mean, ok_arr, n_outliers, n_retracks


# ============================================================================
# Pass 2: window geometry
# ============================================================================
def _count_other_peaks(peaks: np.ndarray, j: int, start: int, end: int) -> int:
    lo = int(np.searchsorted(peaks, start, side="left"))
    hi = int(np.searchsorted(peaks, end, side="left"))
    return max(hi - lo - (1 if lo <= j < hi else 0), 0)


def _cut_window(
    r: int,
    prev_r: Optional[int],
    next_r: Optional[int],
    rr_left: float,
    rr_right: float,
    n_sig: int,
    cfg: AdaptiveRRConfig,
    counters: Dict[str, int],
) -> Optional[Tuple[int, int]]:
    """Window ``[start, end)`` for one beat, or ``None`` if it must be dropped."""
    start = r - int(round(cfg.alpha_left * rr_left))
    end = r + int(round(cfg.alpha_right * rr_right))

    guard_l = prev_r + cfg.guard_samples if prev_r is not None else 0
    guard_r = next_r - cfg.guard_samples if next_r is not None else n_sig
    if prev_r is not None and start < guard_l:
        start = guard_l
        counters["guard_clamps"] += 1
    if next_r is not None and end > guard_r:
        end = guard_r
        counters["guard_clamps"] += 1

    if start < 0 or end > n_sig:
        counters["dropped_boundary"] += 1
        return None

    # Expand (inside guard-free room only) if too short.
    length = end - start
    if length < cfg.min_len:
        need = cfg.min_len - length
        room_l, room_r = max(0, start - guard_l), max(0, guard_r - end)
        if room_l + room_r >= need:
            add_l = min(room_l, int(round(need * cfg.frac_left)))
            add_r = min(room_r, need - add_l)
            add_l = need - add_r          # spill leftover to the left (<= room_l)
            start, end = start - add_l, end + add_r
            counters["min_len_expansions"] += 1

    # Trim if too long, keeping R proportionally anchored.
    length = end - start
    if length > cfg.max_len:
        excess = length - cfg.max_len
        trim_l = int(round(excess * cfg.frac_left))
        start, end = start + trim_l, end - (excess - trim_l)
        counters["max_len_trims"] += 1

    length = end - start
    if length < cfg.min_len or not (start < r < end):
        counters["dropped_too_short"] += 1
        return None
    return int(start), int(end)


@dataclass
class WindowPlan:
    """Window geometry without any signal data (works for multi-lead records)."""

    starts: np.ndarray
    ends: np.ndarray
    r_idx: np.ndarray               # R position inside each window
    source_peak_indices: np.ndarray  # index into the input ``r_peaks``
    stats: Dict[str, Any]

    @property
    def lengths(self) -> np.ndarray:
        return (self.ends - self.starts).astype(np.int32)

    @property
    def r_ratio(self) -> np.ndarray:
        return (self.r_idx / np.maximum(self.lengths, 1)).astype(np.float32)

    @property
    def spans(self) -> List[Tuple[int, int]]:
        return [(int(s), int(e)) for s, e in zip(self.starts, self.ends)]


def plan_windows(
    r_peaks: Sequence[int],
    n_samples: int,
    cfg: Optional[AdaptiveRRConfig] = None,
    keep_mask: Optional[Sequence[bool]] = None,
    record_id: Any = None,
) -> WindowPlan:
    """Compute one adaptive window per kept beat.

    ``r_peaks`` must contain ALL beats (so RR timing and guards are exact);
    ``keep_mask`` only selects which beats are exported.
    """
    cfg = cfg or AdaptiveRRConfig()
    peaks = np.asarray(r_peaks, dtype=np.int64).reshape(-1)
    n = len(peaks)
    if n > 1 and not bool(np.all(np.diff(peaks) > 0)):
        raise ValueError("`r_peaks` must be strictly increasing sample indices.")
    keep = None
    if keep_mask is not None:
        keep = np.asarray(keep_mask, dtype=bool).reshape(-1)
        if len(keep) != n:
            raise ValueError(f"Length mismatch: r_peaks={n}, keep_mask={len(keep)}.")

    counters = dict(guard_clamps=0, dropped_boundary=0, dropped_too_short=0,
                    min_len_expansions=0, max_len_trims=0, filtered=0, contaminated=0)
    starts: List[int] = []
    ends: List[int] = []
    r_loc: List[int] = []
    src: List[int] = []

    n_out = n_retr = 0
    if n:
        ref_mean, ok, n_out, n_retr = _track_rr_reference(peaks, cfg)
        for j in range(n):
            if keep is not None and not keep[j]:
                counters["filtered"] += 1
                continue
            r = int(peaks[j])
            m = float(ref_mean[j])
            left = min(float(r - peaks[j - 1]) if j > 0 and ok[j - 1] else m, cfg.rr_cap)
            right = min(float(peaks[j + 1] - r) if j + 1 < n and ok[j] else m, cfg.rr_cap)
            span = _cut_window(
                r,
                int(peaks[j - 1]) if j > 0 else None,
                int(peaks[j + 1]) if j + 1 < n else None,
                left, right, int(n_samples), cfg, counters,
            )
            if span is None:
                continue
            if _count_other_peaks(peaks, j, *span) > 0:
                counters["contaminated"] += 1
            starts.append(span[0]); ends.append(span[1])
            r_loc.append(r - span[0]); src.append(j)

    plan = WindowPlan(
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        r_idx=np.asarray(r_loc, dtype=np.int32),
        source_peak_indices=np.asarray(src, dtype=np.int64),
        stats={},
    )
    L, rr_ = plan.lengths, plan.r_ratio
    k = len(L)
    plan.stats = {
        "method": "adaptive_rr",
        "record_id": record_id,
        "n_input_rpeaks": n,
        "n_kept": k,
        "n_filtered_by_keep_mask": counters["filtered"],
        "n_dropped_boundary": counters["dropped_boundary"],
        "n_dropped_too_short": counters["dropped_too_short"],
        "n_fifo_outliers_rejected": n_out,
        "n_fifo_rate_retracks": n_retr,
        "n_neighbor_guard_clamps": counters["guard_clamps"],
        "n_min_len_expansions": counters["min_len_expansions"],
        "n_max_len_trims": counters["max_len_trims"],
        "neighbor_rpeak_contamination_pct": round(100.0 * counters["contaminated"] / k, 4) if k else 0.0,
        "len_min": int(L.min()) if k else 0,
        "len_median": float(np.median(L)) if k else 0.0,
        "len_p95": float(np.percentile(L, 95)) if k else 0.0,
        "len_max": int(L.max()) if k else 0,
        "r_ratio_mean": round(float(rr_.mean()), 4) if k else 0.0,
        "r_ratio_std": round(float(rr_.std()), 4) if k else 0.0,
    }
    return plan


# ============================================================================
# Public function API (dict output)
# ============================================================================
def segment_beats(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    y_binary: Optional[Sequence[int]] = None,
    y_aami: Optional[Sequence[Any]] = None,
    keep_mask: Optional[Sequence[bool]] = None,
    record_id: Any = None,
    cfg: Optional[AdaptiveRRConfig] = None,
) -> Dict[str, Any]:
    """Segment one 1-D, already filtered/normalised ECG into single beats."""
    sig = np.asarray(signal, dtype=np.float32).reshape(-1)
    n = len(np.asarray(r_peaks).reshape(-1))
    y_bin = np.asarray(y_binary, dtype=np.int64).reshape(-1) if y_binary is not None else None
    y_aam = np.asarray(y_aami).reshape(-1) if y_aami is not None else None
    for name, arr in (("y_binary", y_bin), ("y_aami", y_aam)):
        if arr is not None and len(arr) != n:
            raise ValueError(f"Length mismatch: r_peaks={n}, {name}={len(arr)}.")

    plan = plan_windows(r_peaks, len(sig), cfg, keep_mask, record_id)
    src = plan.source_peak_indices
    return {
        "beats": [sig[s:e].copy() for s, e in zip(plan.starts, plan.ends)],
        "lengths": plan.lengths,
        "r_idx": plan.r_idx,
        "r_ratio": plan.r_ratio,
        "starts": plan.starts,
        "ends": plan.ends,
        "source_peak_indices": src,
        "y_binary": y_bin[src] if y_bin is not None else None,
        "y_aami": y_aam[src] if y_aam is not None else None,
        "record_ids": np.asarray([record_id] * len(src)) if record_id is not None else None,
        "stats": plan.stats,
    }


segment_adaptive_rr = segment_beats  # backwards-compatible name


# ============================================================================
# Class API (detect -> refine -> segment)
# ============================================================================
class AdaptiveRRIntervalSegmenter:
    """Detect / refine R-peaks, then segment with :func:`segment_beats`."""

    def __init__(
        self,
        fs: Optional[float] = None,
        *,
        cfg: Optional[AdaptiveRRConfig] = None,
        detector_config: Optional[HamiltonTompkinsConfig] = None,
        rpeak_source: Any = None,
        refine_anchor: bool = True,
    ):
        self.cfg = cfg or AdaptiveRRConfig.for_fs(fs if fs is not None else _REF_FS)
        self.detector = HamiltonTompkinsDetector(self.cfg.fs, detector_config)
        self.rpeak_source = rpeak_source
        self.refine_anchor = bool(refine_anchor)

    @property
    def refine_half(self) -> int:
        return self.cfg.refine_half

    def detect(self, signal: np.ndarray, record_id: Optional[str] = None
               ) -> Tuple[np.ndarray, Dict[str, Any]]:
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        if self.rpeak_source is not None:
            res = self.rpeak_source.extract(x, record_id=record_id)
            return np.asarray(res.peaks, dtype=np.int64), dict(res.metadata)
        return (np.asarray(self.detector.detect(x, fs=self.cfg.fs), dtype=np.int64),
                {"source": "detector", "detector": self.detector.metadata()})

    def prepare_peaks(
        self, signal: np.ndarray, rpeaks: Optional[Sequence[int]] = None,
        record_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Return ``(clean_peaks, origin, meta)``; ``origin`` maps to the input peaks."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        meta: Dict[str, Any] = {}
        if rpeaks is None:
            peaks, meta = self.detect(x, record_id)
        else:
            peaks = np.asarray(rpeaks, dtype=np.int64).reshape(-1)
        if self.refine_anchor and peaks.size:
            peaks = refine_rpeaks_argmax_median(x, peaks, self.cfg.refine_half)
            meta["anchor_refinement"] = {"method": "argmax|x-median|",
                                         "half_window": self.cfg.refine_half}
        clean, origin = sanitize_rpeaks(peaks, len(x))
        return clean, origin, meta

    def segment_signal(
        self,
        signal: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
        *,
        y_binary: Optional[Sequence[int]] = None,
        y_aami: Optional[Sequence[Any]] = None,
        keep_mask: Optional[Sequence[bool]] = None,
        record_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Labels / mask are indexed like the ORIGINAL ``rpeaks`` (if given)."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        peaks, origin, meta = self.prepare_peaks(x, rpeaks, record_id)
        n_in = len(np.asarray(rpeaks).reshape(-1)) if rpeaks is not None else None

        def take(a, dtype=None):
            if a is None:
                return None
            a = np.asarray(a, dtype=dtype).reshape(-1)
            if n_in is not None and len(a) != n_in:
                raise ValueError(f"Length mismatch: r_peaks={n_in}, label/mask={len(a)}.")
            return a[origin]

        out = segment_beats(x, peaks, take(y_binary, np.int64), take(y_aami),
                            take(keep_mask, bool), record_id, self.cfg)
        out["source_peak_indices"] = origin[out["source_peak_indices"]]
        out["stats"].update(meta)
        return out


@register_windower("beat_adaptive_rr_guarded")
class AdaptiveRRWindower(BaseWindower):
    """Variable-length single-beat windows over every lead of a record.

    Registry key ``beat_adaptive_rr_guarded`` = [Loai: beat]_[Co che: adaptive_rr]_[Rang buoc: guarded
    = 100 ms neighbour-R guard + length in [min_len, max_len]].

    Config-friendly: ``build_windower({"method": "beat_adaptive_rr_guarded",
    "params": {"fs": 360, "guard_samples": 36, "refine_anchor": true}})``.
    Any ``AdaptiveRRConfig`` field may be passed as an override.
    """

    def __init__(
        self,
        segmenter: Optional[AdaptiveRRIntervalSegmenter] = None,
        *,
        fs: float = _REF_FS,
        refine_anchor: bool = True,
        **cfg_overrides: Any,
    ):
        if segmenter is not None and cfg_overrides:
            raise ValueError("Pass either `segmenter` or config overrides, not both.")
        if segmenter is None:
            cfg = AdaptiveRRConfig.for_fs(fs, **cfg_overrides)
            segmenter = AdaptiveRRIntervalSegmenter(cfg=cfg, refine_anchor=refine_anchor)
        self.segmenter = segmenter
        self._last_plan: Optional[WindowPlan] = None

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
        *,
        keep_mask: Optional[Sequence[bool]] = None,
        record_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must be (T, leads), got {arr.shape}")

        seg = self.segmenter
        peaks, origin, _ = seg.prepare_peaks(arr[:, 0], rpeaks, record_id)
        km = None
        if keep_mask is not None:
            km = np.asarray(keep_mask, dtype=bool).reshape(-1)
            if rpeaks is not None and len(km) != len(np.asarray(rpeaks).reshape(-1)):
                raise ValueError("keep_mask must align with rpeaks.")
            km = km[origin]
        plan = plan_windows(peaks, len(arr), seg.cfg, km, record_id)
        plan.source_peak_indices = origin[plan.source_peak_indices]
        self._last_plan = plan

        spans = plan.spans
        out = np.empty(len(spans), dtype=object)
        for i, (s, e) in enumerate(spans):
            out[i] = arr[s:e].copy()
        return out, spans

    def last_plan(self) -> Optional[WindowPlan]:
        return self._last_plan


RRintervalAdaptiveWindowing = AdaptiveRRWindower
AdaptiveRRintervalWindowing = AdaptiveRRWindower
