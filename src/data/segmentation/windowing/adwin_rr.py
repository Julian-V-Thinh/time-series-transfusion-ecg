"""Adaptive RR-interval segmentation — cải tiến Niroshana et al. (2023).

Bản gốc (``adwin.py``): ``f^p()`` (CNN) quyết định cửa sổ có nhịp, ``f^c()``
chọn một critical point R, rồi cắt **một nhịp quanh R đó**::

    [R - ceil(C̄*η_delta*η_ar),  R + ceil(C̄*η_delta*(1-η_ar))]

Bản này giữ nguyên cơ chế thích ứng C̄ (Eq. 5-8, trung bình trượt K nhịp,
khoảng hợp lệ [η_cmin*C̄, η_cmax*C̄], search-back cho RR quá dài) nhưng đổi
đối tượng cắt: mỗi cửa sổ là **toàn bộ đoạn RR** giữa hai đỉnh kề nhau cộng
biên adaptive hai đầu::

    [R_i - ceil(η_l*C̄),  R_{i+1} + ceil(η_r*C̄)]

Vì CNN chưa train, ``f^p()/f^c()`` được giả lập bằng Hamilton-Tompkins
(``rpeak_detector.py``): R-peak phát hiện được đóng vai critical point.

Hai bộ biên, song song với method I/II của bản gốc:

* ``segments_I``  — biên dùng C̄ **sau** khi cập nhật với RR hiện tại;
* ``segments_II`` — biên dùng C̄ **trước** khi cập nhật (ổn định hơn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import List, Optional, Sequence, Tuple

import numpy as np

from configs.data import MITBIHDataset

from .fiwin import BaseWindower
from .rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector

FS = int(MITBIHDataset().fs)

__all__ = [
    "RRDetection",
    "RRSegmentationResult",
    "AdaptiveRRIntervalSegmenter",
    "AdaptiveRRWindower",
    "legacy_rpeak_bounds",
]


@dataclass
class RRDetection:
    """Một cặp R kề nhau và các biên tương ứng."""

    r_left: int  # R_i  (đầu đoạn RR)
    r_right: int  # R_{i+1} (cuối đoạn RR)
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

    @property
    def critical_points(self) -> List[int]:
        """Để dùng chung với ``score_record`` như bản gốc."""
        return self.rpeaks


def legacy_rpeak_bounds(
    r: int, cbar: float, eta_delta: float = 0.9, eta_ar: float = 5 / 11
) -> Tuple[int, int]:
    """Biên bản gốc: cửa sổ quanh một R, dùng để so sánh với bản RR."""
    left = r - ceil(cbar * eta_delta * eta_ar)
    right = r + ceil(cbar * eta_delta * (1 - eta_ar))
    return int(left), int(right)


class AdaptiveRRIntervalSegmenter:
    """Adaptive segmentation theo đoạn RR (Hamilton-Tompkins làm predictor)."""

    def __init__(
        self,
        fs: float = FS,
        *,
        detector_config: Optional[HamiltonTompkinsConfig] = None,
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
            raise ValueError("fs và K phải > 0")
        self.fs = float(fs)
        self.detector = HamiltonTompkinsDetector(fs, detector_config)
        self.K = K
        self.eta_w, self.eta_of = eta_w, eta_of
        self.eta_cmin, self.eta_cmax = eta_cmin, eta_cmax
        self.eta_l, self.eta_r = eta_l, eta_r
        self.eta_s = 3 * eta_w / 11 if eta_s is None else eta_s
        self.eta_delta, self.eta_ar = eta_delta, eta_ar
        self.min_interval = int(round(min_interval_s * fs))
        self.max_interval = int(round(max_interval_s * fs))

    # ------------------------------------------------------------------ API
    def detect(self, signal: np.ndarray) -> np.ndarray:
        """f^p()/f^c() giả lập: vị trí các đỉnh R."""
        return self.detector.detect(signal, fs=self.fs)

    def segment_signal(self, signal: np.ndarray) -> RRSegmentationResult:
        """Phát hiện R rồi cắt đoạn RR trên tín hiệu 1D."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        return self.segment_rpeaks(self.detect(x), len(x))

    def segment_rpeaks(
        self, rpeaks: Sequence[int], n_samples: Optional[int] = None
    ) -> RRSegmentationResult:
        """Cắt đoạn RR từ dãy R-peak có sẵn (annotation hoặc detector)."""
        peaks = np.unique(np.rint(np.asarray(rpeaks, dtype=np.float64)).astype(np.int64))
        if n_samples is None:
            n_samples = int(peaks[-1]) + 1 if peaks.size else 0
        n_samples = int(n_samples)
        res = RRSegmentationResult(rpeaks=[int(p) for p in peaks])

        if peaks.size < 2:
            return res

        cbar: Optional[float] = None
        omega = int(ceil(0.5 * self.fs))
        step = int(ceil(self.eta_s * omega))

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
                    res.omega_trace.append(omega)
                    res.step_trace.append(step)
                    continue
                status = "seed"
                cbar = float(rr)
                res.intervals.append(rr)
            else:
                cp_min = int(ceil(cbar * self.eta_cmin))
                cp_max = int(ceil(cbar * self.eta_cmax))
                if rr < cp_min:
                    # RR quá ngắn: R nhiễu / detection trùng -> bỏ qua
                    status = "short"
                elif rr <= cp_max:
                    status = "valid"
                    res.intervals.append(rr)
                    k = min(len(res.intervals), self.K)
                    cbar = float(np.mean(res.intervals[-k:]))
                else:
                    # RR quá dài: có thể sót R; cắt bằng C̄ hiện tại, KHÔNG cập nhật C̄
                    status = "long"

            cp_min = int(ceil(cbar * self.eta_cmin))
            cp_max = int(ceil(cbar * self.eta_cmax))
            omega = int(ceil(cbar * self.eta_w))
            step = int(ceil(cbar * self.eta_s))

            bounds_I = self._bounds(r_left, r_right, cbar, n_samples)
            bounds_II = self._bounds(r_left, r_right, cbar_before, n_samples)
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
        self, r_left: int, r_right: int, cbar: float, n_samples: int
    ) -> Tuple[int, int]:
        """[R_i - η_l*C̄, R_{i+1} + η_r*C̄], kẹp trong tín hiệu."""
        start = max(0, r_left - int(ceil(self.eta_l * cbar)))
        end = min(n_samples, r_right + int(ceil(self.eta_r * cbar)))
        return int(start), int(end)


class AdaptiveRRWindower(BaseWindower):
    """Adapter dùng ``AdaptiveRRIntervalSegmenter`` trong pipeline GN-style."""

    def __init__(
        self,
        segmenter: AdaptiveRRIntervalSegmenter,
        method: str = "I",
    ):
        if method not in {"I", "II"}:
            raise ValueError("method phải là 'I' hoặc 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals cần (T, leads), nhận {arr.shape}")

        if rpeaks is None:
            res = self.segmenter.segment_signal(arr[:, 0])
        else:
            res = self.segmenter.segment_rpeaks(rpeaks, len(arr))
        spans = res.segments_I if self.method == "I" else res.segments_II
        spans = [(s, e) for s, e in spans if e > s]
        if not spans:
            return np.empty((0,), dtype=object), []

        out = np.empty(len(spans), dtype=object)
        for i, (s, e) in enumerate(spans):
            out[i] = arr[s:e].astype(np.float32)
        return out, spans
