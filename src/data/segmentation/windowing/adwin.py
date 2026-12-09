
from .base import BaseWindower

from dataclasses import dataclass, field
from math import ceil, exp, inf
from typing import Callable, List, Optional

import numpy as np


# from src.processing.standardization import ()



"""Adaptive RR-interval segmentation, improved from Niroshana et al. (2023).

The original :mod:`adwin.py` uses ``f^p()`` (CNN) to decide whether a window
contains a beat and ``f^c()`` to pick one critical point R, then cuts a single
beat around it::

    [R - ceil(C-bar*eta_delta*eta_ar),  R + ceil(C-bar*eta_delta*(1-eta_ar))]

This module keeps the adaptive C-bar mechanism (Eq. 5-8: moving average over K
beats, valid interval ``[eta_cmin*C-bar, eta_cmax*C-bar]``, search-back for
long RR intervals) but changes the cut target: each window is a whole RR
interval between two adjacent R peaks with adaptive margins::

    [R_i - ceil(eta_l*C-bar),  R_{i+1} + ceil(eta_r*C-bar)]

Because the CNN has no usable checkpoint yet, ``f^p()/f^c()`` are emulated by
Hamilton-Tompkins detection (:mod:`rpeak_detector.py`): detected R peaks act
as critical points.

Two sets of bounds mirror methods I/II of the original:

* ``segments_I`` - bounds computed with C-bar **after** updating it with the
  current RR interval;
* ``segments_II`` - bounds computed with C-bar **before** the update (more
  stable).

Note (Vietnamese): Giữ cơ chế C-bar thích ứng, nhưng cắt toàn bộ đoạn RR giữa
hai đỉnh R kề nhau; f^p()/f^c() được thay bằng Hamilton-Tompkins.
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
    """One pair of adjacent R peaks and the resulting window bounds.

    Attributes:
        r_left: Left R peak ``R_i`` (start of the RR interval).
        r_right: Right R peak ``R_{i+1}`` (end of the RR interval).
        rr: RR interval in samples.
        cbar_before: Mean interval before the current update.
        cbar_after: Mean interval after the current update.
        status: One of ``"seed"``, ``"valid"``, ``"long"`` or ``"short"``.
        bounds_I: Bounds computed with ``cbar_after``.
        bounds_II: Bounds computed with ``cbar_before``.
    """

    r_left: int
    r_right: int
    rr: int
    cbar_before: float
    cbar_after: float
    status: str
    bounds_I: Tuple[int, int]
    bounds_II: Tuple[int, int]


@dataclass
class RRSegmentationResult:
    """Detected peaks, accepted RR segments and adaptation traces.

    Attributes:
        rpeaks: All detected R-peak positions.
        intervals: RR intervals included in the running mean.
        detections: Per-interval detection records.
        segments_I: Bounds computed with the updated C-bar.
        segments_II: Bounds computed with the previous C-bar.
        rr_trace: Raw RR interval for every candidate pair.
        status_trace: Status for every candidate pair.
        cbar_trace: C-bar value for every candidate pair.
        cp_min_trace: Lower valid-interval bound for every candidate pair.
        cp_max_trace: Upper valid-interval bound for every candidate pair.
        omega_trace: Search-window size for every candidate pair.
        step_trace: Step size for every candidate pair.
    """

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
        """Expose R peaks in the format expected by the original segmenter.

        Returns:
            The detected R-peak positions (an alias of :attr:`rpeaks`).
        """
        return self.rpeaks


def legacy_rpeak_bounds(
    r: int, cbar: float, eta_delta: float = 0.9, eta_ar: float = 5 / 11
) -> Tuple[int, int]:
    """Compute the original single-beat bounds around one R peak.

    Args:
        r: R-peak position in samples.
        cbar: Current mean inter-beat interval.
        eta_delta: Fraction of ``cbar`` used to size the window.
        eta_ar: Front/back split ratio of the window.

    Returns:
        Unclipped ``(start, end)`` sample bounds around ``r``.
    """
    left = r - ceil(cbar * eta_delta * eta_ar)
    right = r + ceil(cbar * eta_delta * (1 - eta_ar))
    return int(left), int(right)


class AdaptiveRRIntervalSegmenter:
    """Adaptive RR-interval segmentation using Hamilton-Tompkins as predictor."""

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
        """Initialize the segmenter and its R-peak detector.

        Args:
            fs: Sampling rate in Hz.
            detector_config: Optional Hamilton-Tompkins detector parameters.
            K: Number of recent intervals in the moving average of C-bar.
            eta_w: Factor converting C-bar into the search-window size.
            eta_of: Offset factor applied after an accepted interval.
            eta_cmin: Lower bound factor for a valid RR interval.
            eta_cmax: Upper bound factor for a valid RR interval.
            eta_l: Left-margin factor, relative to C-bar.
            eta_r: Right-margin factor, relative to C-bar.
            eta_s: Step-size factor; defaults to ``3 * eta_w / 11``.
            eta_delta: Fraction of C-bar used by the legacy bounds helper.
            eta_ar: Front/back split ratio used by the legacy bounds helper.
            min_interval_s: Shortest plausible RR interval in seconds.
            max_interval_s: Longest plausible RR interval in seconds.

        Raises:
            ValueError: If ``fs`` or ``K`` is not positive.
        """
        if fs <= 0 or K <= 0:
            raise ValueError("fs and K must be > 0")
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
        """Detect R peaks, emulating ``f^p()/f^c()`` of the original method.

        Args:
            signal: One-dimensional ECG signal.

        Returns:
            Sorted array of R-peak sample indices.
        """
        return self.detector.detect(signal, fs=self.fs)

    def segment_signal(self, signal: np.ndarray) -> RRSegmentationResult:
        """Detect R peaks in a 1D signal and cut RR intervals.

        Args:
            signal: One-dimensional ECG signal.

        Returns:
            RR segments and their adaptation traces.
        """
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        return self.segment_rpeaks(self.detect(x), len(x))

    def segment_rpeaks(
        self, rpeaks: Sequence[int], n_samples: Optional[int] = None
    ) -> RRSegmentationResult:
        """Cut RR intervals from a known sequence of R peaks.

        Args:
            rpeaks: R-peak sample indices from annotations or a detector.
            n_samples: Signal length used to clip bounds; inferred from the
                last peak when omitted.

        Returns:
            RR segments and their adaptation traces. Fewer than two peaks
            yields an empty result.
        """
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
                    # RR too short: noisy R or duplicate detection -> skip it
                    status = "short"
                elif rr <= cp_max:
                    status = "valid"
                    res.intervals.append(rr)
                    k = min(len(res.intervals), self.K)
                    cbar = float(np.mean(res.intervals[-k:]))
                else:
                    # RR too long: a peak may be missing; cut with current C-bar,
                    # but do NOT update C-bar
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
        """Return ``[R_i - eta_l*C-bar, R_{i+1} + eta_r*C-bar]`` clipped to the signal.

        Args:
            r_left: Left R-peak position.
            r_right: Right R-peak position.
            cbar: Mean interval used to size the margins.
            n_samples: Number of samples in the signal.

        Returns:
            Half-open ``(start, end)`` sample bounds within the signal.
        """
        start = max(0, r_left - int(ceil(self.eta_l * cbar)))
        end = min(n_samples, r_right + int(ceil(self.eta_r * cbar)))
        return int(start), int(end)


class AdaptiveRRWindower(BaseWindower):
    """Adapter that uses :class:`AdaptiveRRIntervalSegmenter` in the GN pipeline."""

    def __init__(
        self,
        segmenter: AdaptiveRRIntervalSegmenter,
        method: str = "I",
    ):
        """Initialize the adapter.

        Args:
            segmenter: Configured RR-interval segmenter.
            method: ``"I"`` for updated-C-bar bounds or ``"II"`` for
                previous-C-bar bounds.

        Raises:
            ValueError: If ``method`` is not ``"I"`` or ``"II"``.
        """
        if method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Segment a multi-lead record into RR windows.

        Args:
            signals: Record with shape ``(T, leads)`` or ``(T,)``.
            rpeaks: Optional known R peaks; when omitted, peaks are detected
                on lead 0.

        Returns:
            A pair ``(windows, spans)`` where ``windows`` is an object array of
            variable-length ``(window_len, leads)`` arrays and ``spans`` holds
            the corresponding half-open sample spans.

        Raises:
            ValueError: If ``signals`` is not one- or two-dimensional.
        """
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must have shape (T, leads), got {arr.shape}")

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
#TODO:  RRinterval adaptive windowing algorithm 
class AdaptiveRRintervalWindowing(BaseWindower):

    def __scores(self, seg: np.ndarray) -> float:
        """Tính f^p() cho một đoạn."""
        return np.max(seg) - np.min(seg)
# ----------------------------------------------------------------------------
def local_critical_point(seg: np.ndarray) -> int:
    """Lấy median làm "xu hướng trung tâm", rồi chọn cực đại hoặc cực tiểu cục bộ.

    Lưu ý: câu chữ trong bài ("cp là max nếu median gần max hơn") mâu thuẫn với Fig. 7
    (nhịp dương -> cp ở đỉnh R dù median nằm sát đường đẳng điện). Ở đây theo hình vẽ:
    chọn cực trị LỆCH XA median nhất.
    """
    med = np.median(seg)
    i_max, i_min = int(np.argmax(seg)), int(np.argmin(seg))
    return i_max if (seg[i_max] - med) >= (med - seg[i_min]) else i_min


@dataclass
class Detection:
    cp: int                              # vị trí critical point của nhịp j (mẫu)
    bl: int; br: int                     # biên nhịp j  (method I, ngay lập tức)
    prev_cp: Optional[int] = None        # nhịp j-1
    prev_bl: Optional[int] = None        # biên nhịp j-1 (method II, sau khi thấy nhịp j)
    prev_br: Optional[int] = None


@dataclass
class SegmentationResult:
    # critical_points[k] <-> segments_II[k] ; critical_points[k+1] <-> segments_I[k]
    critical_points: List[int] = field(default_factory=list)
    segments_I: List[tuple] = field(default_factory=list)     # (bl, br) từng nhịp, method I
    segments_II: List[tuple] = field(default_factory=list)    # (bl, br) từng nhịp, method II (trừ nhịp cuối)
    omega_trace: List[int] = field(default_factory=list)      # ω_j mỗi lần phát hiện (để vẽ như Fig. 11)
    step_trace: List[int] = field(default_factory=list)
    cbar_trace: List[float] = field(default_factory=list)


class AdaptiveWindowSegmenter:
    def __init__(self, scorer: Callable[[np.ndarray], float], fs: int = FS,
             pb: float = 0.9, K: int = 16,
             eta_w: float = 0.9, eta_of: float = 0.1, eta_ar: float = 5 / 11,
             eta_s: Optional[float] = None, eta_cmin: float = 0.45, eta_cmax: float = 1.45,
             eta_sof: float = 0.02, eta_delta: float = 0.9, eta_l: float = 0.5, eta_r: float = 0.5,
             init_beats: int = 16, min_interval_s: float = 0.2, max_init_retries: int = 300):
        self.scorer, self.fs = scorer, fs
        self.pb, self.K = pb, K
        self.eta_w, self.eta_of, self.eta_ar = eta_w, eta_of, eta_ar
        # Văn bản: η_s = 3·η_w/11 ; pseudo-code Fig. 9: 3/11. Dùng công thức trong văn bản.
        self.eta_s = 3 * eta_w / 11 if eta_s is None else eta_s
        self.eta_cmin, self.eta_cmax = eta_cmin, eta_cmax
        self.eta_sof, self.eta_delta = eta_sof, eta_delta
        self.eta_l, self.eta_r = eta_l, eta_r
        self.init_beats, self.max_init_retries = init_beats, max_init_retries
        # chặn cp quá gần ở những nhịp đầu khi chưa có C̄ (bổ sung của mình, không có trong bài)
        self.min_interval = int(min_interval_s * fs)
        self._reset(omega=ceil(0.5 * fs))

    # ---------------------------------------------------------------- state
    def _reset(self, omega: int):
        self.omega = omega                           # ω_j
        self.step = ceil(self.eta_s * omega)         # s_j
        self.cp_prev: Optional[int] = None           # cp_{j-1}
        self.intervals: List[int] = []               # c_r hợp lệ (dùng cho C̄)
        self.cbar: Optional[float] = None
        self.cp_min, self.cp_max = self.min_interval, inf
        self.small_step = False                      # s^Δ

    # ---------------------------------------------------------------- Algorithm 2
    def _forward(self, ecg: np.ndarray, wst: int):
        """Xử lý một cửa sổ. Trả về (b_plus, wst_mới, Detection | None)."""
        seg = ecg[wst:wst + self.omega]
        p = self.scorer(prepare_segment(seg))                                   # f^p
        if p < self.pb:                                                          # không phải nhịp
            inc = ceil(self.omega * self.eta_sof) if self.small_step else self.step
            return False, wst + max(inc, 1), None

        cp = wst + local_critical_point(seg)                                     # f^c
        if self.cp_prev is None:                                                 # cp đầu tiên: chỉ làm mốc
            self.cp_prev = cp
            return False, cp + max(ceil(self.omega * self.eta_of), 1), None

        c = cp - self.cp_prev
        prev_c = self.intervals[-1] if self.intervals else None

        if self.cp_min <= c <= self.cp_max:                                      # nhịp hợp lệ (Eq. 5, 8)
            self.intervals.append(c)
            kappa = min(len(self.intervals), self.K)
            self.cbar = min(float(np.mean(self.intervals[-kappa:])), M / 2)      # Eq. (8)
            self.omega = ceil(self.cbar * self.eta_w)
            self.step = ceil(self.cbar * self.eta_s)
            self.cp_min = ceil(self.cbar * self.eta_cmin)
            self.cp_max = ceil(self.cbar * self.eta_cmax)
            wst_new = cp + max(ceil(self.cbar * self.eta_of), 1)
            bl = cp - ceil(self.cbar * self.eta_delta * self.eta_ar)
            br = cp + ceil(self.cbar * self.eta_delta * (1 - self.eta_ar))
            self.small_step = False
            return True, wst_new, self._detection(cp, bl, br, c, prev_c)

        if c < self.cp_min:                                                      # cp quá gần -> cp nhiễu
            self.small_step = True                                               # chạy lại với bước nhỏ
            return False, cp + max(ceil(self.omega * self.eta_sof), 1), None

        # c > cp_max: cp quá xa -> vẫn cắt nhưng bằng tham số hiện tại, KHÔNG đưa vào C̄ (Eq. 5 nhánh cuối)
        cb = self.cbar
        bl = cp - ceil(cb * self.eta_delta * self.eta_ar)
        br = cp + ceil(cb * self.eta_delta * (1 - self.eta_ar))
        self.small_step = False
        return True, cp + max(ceil(self.omega * self.eta_of), 1), self._detection(cp, bl, br, c, prev_c)

    def _detection(self, cp, bl, br, c, prev_c):
        """Tạo Detection + biên method II của nhịp trước (Eq. 6)."""
        d = Detection(cp=cp, bl=bl, br=br)
        if self.cp_prev is not None:
            d.prev_cp = self.cp_prev
            left = prev_c if prev_c is not None else c       # c_{j-1}; nhịp đầu tiên dùng tạm c_j
            d.prev_bl = self.cp_prev - ceil(self.eta_l * left)
            d.prev_br = self.cp_prev + ceil(self.eta_r * c)
        self.cp_prev = cp
        return d

    # ---------------------------------------------------------------- Algorithm 1
    def _initial_window(self, ecg: np.ndarray) -> int:
        """Chạy thử 16 nhịp đầu (không cắt) để chọn ω0; không chỉnh được thì tăng ω0 theo e^{q/100}."""
        omega0, q = ceil(0.5 * self.fs), 0
        while True:
            self._reset(omega0)
            j, wst = 0, 0
            while wst < len(ecg) - 16:
                ok, wst, _ = self._forward(ecg, wst)
                if ok:
                    j += 1
                    if j == self.init_beats:
                        return self.omega                                       # ω0 ← ω_j
                if j < self.init_beats and wst > 40 * self.fs:
                    break
            else:
                return self.omega                                               # tín hiệu ngắn: dùng cái đang có
            q += 1
            if q > self.max_init_retries:
                return omega0
            omega0 = ceil(0.5 * self.fs * exp(q / 100))

    def segment(self, ecg: np.ndarray) -> SegmentationResult:
        ecg = np.asarray(ecg, dtype=np.float32)
        omega0 = self._initial_window(ecg)
        self._reset(omega0)
        res, wst, n = SegmentationResult(), 0, len(ecg)
        while wst < n - 16:
            ok, wst, det = self._forward(ecg, wst)
            if not ok or det is None:
                continue
            if not res.critical_points and det.prev_cp is not None:
                res.critical_points.append(det.prev_cp)       # cp mốc đầu tiên (chỉ có biên method II)
            res.critical_points.append(det.cp)
            res.segments_I.append((max(det.bl, 0), min(det.br, n)))
            if det.prev_bl is not None:
                res.segments_II.append((max(det.prev_bl, 0), min(det.prev_br, n)))
            res.omega_trace.append(self.omega); res.step_trace.append(self.step)
            res.cbar_trace.append(self.cbar if self.cbar is not None else float("nan"))
        return res
