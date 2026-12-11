"""Adaptive RR-interval segmentation (improved from Niroshana et al., 2023).

The original ``adwin.py`` uses ``f^p()`` (CNN) to decide whether a window
contains a beat and ``f^c()`` to pick one critical point ``R``, then cuts a
single beat around it::

    [R - ceil(C-bar*eta_delta*eta_ar),  R + ceil(C-bar*eta_delta*(1-eta_ar))]

This module keeps the adaptive ``C-bar`` mechanism (Eq. 5-8: moving average
over ``K`` beats, valid interval ``[eta_cmin*C-bar, eta_cmax*C-bar]``,
search-back for long RR intervals) but changes what is cut: each window is the
**whole RR interval** between two adjacent R-peaks plus an adaptive margin on
each side::

    [R_i - ceil(eta_l*C-bar),  R_{i+1} + ceil(eta_r*C-bar)]

R-peaks come from an :class:`~.rpeak_sources.RPeakSource` (``ann`` /
``detector`` / ``cnn``).  With ``ann`` this is annotation-driven; with
``detector`` the Hamilton-Tompkins detector stands in for ``f^p``/``f^c``;
with ``cnn`` a BeatCNN validates candidate peaks.

Two boundary sets, mirroring method I/II of the original paper:

* ``segments_I``  -- boundaries use ``C-bar`` **after** updating with the
  current RR;
* ``segments_II`` -- boundaries use ``C-bar`` **before** updating (more
  stable, recommended default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .base import BaseWindower
from .rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector

DEFAULT_FS = 360.0

__all__ = [
    "RRDetection",
    "RRSegmentationResult",
    "AdaptiveRRIntervalSegmenter",
    "AdaptiveRRWindower",
    "RRintervalAdaptiveWindowing",
    "AdaptiveRRintervalWindowing",
    "legacy_rpeak_bounds",
]


@dataclass
class RRDetection:
    """One adjacent R-peak pair and its corresponding boundaries."""

    r_left: int
    r_right: int
    rr: int
    cbar_before: float
    cbar_after: float
    status: str  # "seed" | "valid" | "long" | "short"
    bounds_I: Tuple[int, int]
    bounds_II: Tuple[int, int]


@dataclass
class RRSegmentationResult:
    rpeaks: List[int] = field(default_factory=list)
    intervals: List[int] = field(default_factory=list)
    detections: List[RRDetection] = field(default_factory=list)
    segments_I: List[Tuple[int, int]] = field(default_factory=list)
    segments_II: List[Tuple[int, int]] = field(default_factory=list)
    rr_trace: List[int] = field(default_factory=list)
    status_trace: List[str] = field(default_factory=list)
    cbar_trace: List[float] = field(default_factory=list)
    cp_min_trace: List[int] = field(default_factory=list)
    cp_max_trace: List[int] = field(default_factory=list)
    omega_trace: List[int] = field(default_factory=list)
    step_trace: List[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def critical_points(self) -> List[int]:
        """Alias used by the original ``score_record`` helper."""
        return self.rpeaks

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for status in self.status_trace:
            counts[status] = counts.get(status, 0) + 1
        return counts


def legacy_rpeak_bounds(
    r: int, cbar: float, eta_delta: float = 0.9, eta_ar: float = 5 / 11
) -> Tuple[int, int]:
    """Original boundaries: one window around a single R (for comparison)."""
    left = r - ceil(cbar * eta_delta * eta_ar)
    right = r + ceil(cbar * eta_delta * (1 - eta_ar))
    return int(left), int(right)


class AdaptiveRRIntervalSegmenter:
    """Adaptive RR-interval segmentation with a pluggable R-peak source."""

    def __init__(
        self,
        fs: float = DEFAULT_FS,
        *,
        detector_config: Optional[HamiltonTompkinsConfig] = None,
        rpeak_source: Any = None,
        K: int = 16,
        eta_w: float = 0.9,
        eta_of: float = 0.1,
        eta_cmin: float = 0.45,
        eta_cmax: float = 1.45,
        eta_l: float = 0.5,
        eta_r: float = 0.5,
        eta_s: Optional[float] = None,
        eta_delta: float = 0.9,
        eta_ar: float = 5 / 11,
        min_interval_s: float = 0.2,
        max_interval_s: float = 2.0,
    ):
        if fs <= 0 or K <= 0:
            raise ValueError("fs and K must be > 0")
        self.fs = float(fs)
        self.detector = HamiltonTompkinsDetector(self.fs, detector_config)
        self.rpeak_source = rpeak_source
        self.K = K
        self.eta_w, self.eta_of = eta_w, eta_of
        self.eta_cmin, self.eta_cmax = eta_cmin, eta_cmax
        self.eta_l, self.eta_r = eta_l, eta_r
        self.eta_s = eta_s if eta_s is not None else 3 * eta_w / 11
        self.eta_delta, self.eta_ar = eta_delta, eta_ar
        self.min_interval = int(round(min_interval_s * fs))
        self.max_interval = int(round(max_interval_s * fs))

    # ------------------------------------------------------------------ API
    def detect(self, signal: np.ndarray) -> np.ndarray:
        """Return R-peak sample indices from the configured source."""
        if self.rpeak_source is not None:
            result = self.rpeak_source.extract(np.asarray(signal))
            return np.asarray(result.peaks, dtype=np.int64)
        return self.detector.detect(signal, fs=self.fs)

    def segment_signal(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
    ) -> RRSegmentationResult:
        """Detect R-peaks then cut RR intervals on a 1-D signal."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        source_meta: dict[str, Any] = {}
        if self.rpeak_source is not None:
            result = self.rpeak_source.extract(x, record_id=record_id)
            peaks = np.asarray(result.peaks, dtype=np.int64)
            source_meta = dict(result.metadata)
        else:
            peaks = self.detector.detect(x, fs=self.fs)
            source_meta = {
                "source": "detector",
                "detector": self.detector.metadata(),
            }
        seg = self.segment_rpeaks(peaks, len(x))
        seg.metadata = {
            **source_meta,
            "n_samples": int(len(x)),
            "K": self.K,
            "eta_cmin": self.eta_cmin,
            "eta_cmax": self.eta_cmax,
            "eta_l": self.eta_l,
            "eta_r": self.eta_r,
        }
        return seg

    def segment_rpeaks(
        self, rpeaks: Sequence[int], n_samples: Optional[int] = None
    ) -> RRSegmentationResult:
        """Cut RR intervals from a pre-computed R-peak sequence."""
        peaks = np.unique(np.rint(np.asarray(rpeaks, dtype=np.float64)).astype(np.int64))
        if n_samples is None:
            n_samples = int(peaks[-1]) + 1 if peaks.size else 0
        n_samples = int(n_samples)
        res = RRSegmentationResult(rpeaks=[int(p) for p in peaks])

        if peaks.size < 2:
            return res

        cbar: Optional[float] = None
        for i in range(len(peaks) - 1):
            r_left, r_right = int(peaks[i]), int(peaks[i + 1])
            rr = r_right - r_left
            cbar_before = cbar if cbar is not None else float(rr)

            if cbar is None:
                if not self.min_interval <= rr <= self.max_interval:
                    res.rr_trace.append(rr)
                    res.status_trace.append("short" if rr < self.min_interval else "long")
                    res.cbar_trace.append(float("nan"))
                    res.cp_min_trace.append(0)
                    res.cp_max_trace.append(0)
                    res.omega_trace.append(0)
                    res.step_trace.append(0)
                    continue
                status = "seed"
                cbar = float(rr)
                res.intervals.append(rr)
            else:
                cp_min = int(ceil(cbar * self.eta_cmin))
                cp_max = int(ceil(cbar * self.eta_cmax))
                if rr < cp_min:
                    # RR too short: noise / duplicate detection -> drop
                    status = "short"
                elif rr <= cp_max:
                    status = "valid"
                    res.intervals.append(rr)
                    k = min(len(res.intervals), self.K)
                    cbar = float(np.mean(res.intervals[-k:]))
                else:
                    # RR too long: likely a missed beat; cut with current C-bar
                    # and do NOT update C-bar.
                    status = "long"

            cp_min = int(ceil(cbar * self.eta_cmin))
            cp_max = int(ceil(cbar * self.eta_cmax))
            omega = int(ceil(cbar * self.eta_w))
            step = int(ceil(cbar * self.eta_s))

            bounds_I = self._bounds(
                r_left, r_right, cbar, n_samples,
                prev_peak=peaks[i - 1] if i > 0 else None,
                next_peak=peaks[i + 2] if i + 2 < len(peaks) else None,
            )
            bounds_II = self._bounds(
                r_left, r_right, cbar_before, n_samples,
                prev_peak=peaks[i - 1] if i > 0 else None,
                next_peak=peaks[i + 2] if i + 2 < len(peaks) else None,
            )
            det = RRDetection(
                r_left=r_left,
                r_right=r_right,
                rr=rr,
                cbar_before=cbar_before,
                cbar_after=cbar,
                status=status,
                bounds_I=bounds_I,
                bounds_II=bounds_II,
            )

            res.detections.append(det)
            if status != "short":
                res.segments_I.append(bounds_I)
                res.segments_II.append(bounds_II)
            res.rr_trace.append(rr)
            res.status_trace.append(status)
            res.cbar_trace.append(cbar)
            res.cp_min_trace.append(cp_min)
            res.cp_max_trace.append(cp_max)
            res.omega_trace.append(omega)
            res.step_trace.append(step)

        return res

    # --------------------------------------------------------------- helper
    def _bounds(
        self,
        r_left: int,
        r_right: int,
        cbar: float,
        n_samples: int,
        *,
        prev_peak: int | None = None,
        next_peak: int | None = None,
    ) -> Tuple[int, int]:
        """[R_i - eta_l*C-bar, R_{i+1} + eta_r*C-bar], clipped to the signal.

        The margins are also clipped to the neighbouring R-peaks so a window
        contains exactly the two intended beats ``R_i`` and ``R_{i+1}`` even
        when a local RR interval is much shorter than ``C-bar``.
        """
        start = max(0, r_left - int(ceil(self.eta_l * cbar)))
        end = min(n_samples, r_right + int(ceil(self.eta_r * cbar)))
        if prev_peak is not None:
            start = max(start, int(prev_peak) + 1)
        if next_peak is not None:
            end = min(end, int(next_peak))
        return int(start), int(end)


class AdaptiveRRWindower(BaseWindower):
    """Adapter exposing :class:`AdaptiveRRIntervalSegmenter` as a windower."""

    def __init__(
        self,
        segmenter: AdaptiveRRIntervalSegmenter,
        method: str = "II",
    ):
        if method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
        *,
        record_id: str | None = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into variable-length RR-interval windows.

        Returns an object array ``(N,)`` of ``(T_i, leads)`` windows because
        adaptive windows have different lengths.
        """
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must be (T, leads), got {arr.shape}")

        if rpeaks is None:
            res = self.segmenter.segment_signal(arr[:, 0], record_id=record_id)
        else:
            res = self.segmenter.segment_rpeaks(rpeaks, len(arr))
        self._last_result = res
        spans = res.segments_I if self.method == "I" else res.segments_II
        spans = [(int(s), int(e)) for s, e in spans if e > s]
        if not spans:
            return np.empty((0,), dtype=object), []

        out = np.empty(len(spans), dtype=object)
        for i, (s, e) in enumerate(spans):
            out[i] = arr[s:e].astype(np.float32)
        return out, spans

    def last_result(self) -> RRSegmentationResult | None:
        return getattr(self, "_last_result", None)


# Aliases kept for compatibility with the original module names.
RRintervalAdaptiveWindowing = AdaptiveRRWindower
AdaptiveRRintervalWindowing = AdaptiveRRWindower
