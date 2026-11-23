"""Adaptive beat segmentation from Niroshana et al. (2023), Algorithm 1 and 2.

``f^p()`` scores whether a candidate window contains a beat and ``f^c()``
selects its critical point; the mean interval C-bar adapts over time according
to Eq. 5-8. The resulting segments are exposed through
:class:`AdaptiveBeatWindower`.

Note (Vietnamese): f^p() chấm điểm cửa sổ có nhịp, f^c() chọn critical point;
C-bar được cập nhật thích ứng theo Eq. 5-8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, exp, inf
from typing import Callable, List, Optional, Tuple

import numpy as np

from configs.data import MITBIHDataset
from src.data.preprocessing.augmentation import M, prepare_segment

FS = int(MITBIHDataset().fs)

# windowing -> standardize -> segments
# loader = group-aware static batching

# ----------------------------------------------------------------------------
# f^c(): local critical point (cp) inside a temporary segment (Fig. 7)
# ----------------------------------------------------------------------------
def local_critical_point(seg: np.ndarray) -> int:
    """Return the local extreme farthest from the segment median (Fig. 7).

    Args:
        seg: One-dimensional signal segment.

    Returns:
        Index of the maximum or minimum whose value deviates most from the
        median of ``seg``.
    """
    seg = np.asarray(seg, dtype=np.float32)
    med = np.median(seg)
    i_max, i_min = int(np.argmax(seg)), int(np.argmin(seg))
    return i_max if (seg[i_max] - med) >= (med - seg[i_min]) else i_min


@dataclass
class Detection:
    """One detected beat and its boundaries under both segmentation methods.

    Attributes:
        cp: Critical-point index of beat ``j`` (samples).
        bl: Left boundary of beat ``j`` (method I).
        br: Right boundary of beat ``j`` (method I).
        prev_cp: Critical point of the previous beat ``j-1``, if any.
        prev_bl: Left boundary of beat ``j-1`` (method II), if any.
        prev_br: Right boundary of beat ``j-1`` (method II), if any.
    """

    cp: int
    bl: int
    br: int
    prev_cp: Optional[int] = None
    prev_bl: Optional[int] = None
    prev_br: Optional[int] = None


@dataclass
class SegmentationResult:
    """Collected critical points, segments and adaptation traces.

    ``critical_points[k]`` corresponds to ``segments_II[k]`` and
    ``critical_points[k + 1]`` corresponds to ``segments_I[k]``.

    Attributes:
        critical_points: Detected critical-point indices.
        segments_I: ``(start, end)`` spans using the current beat's bounds.
        segments_II: ``(start, end)`` spans using the previous beat's bounds.
        omega_trace: Search-window size at each accepted beat.
        step_trace: Step size at each accepted beat.
        cbar_trace: Mean inter-beat interval at each accepted beat.
    """

    critical_points: List[int] = field(default_factory=list)
    segments_I: List[Tuple[int, int]] = field(default_factory=list)
    segments_II: List[Tuple[int, int]] = field(default_factory=list)
    omega_trace: List[int] = field(default_factory=list)
    step_trace: List[int] = field(default_factory=list)
    cbar_trace: List[float] = field(default_factory=list)


class AdaptiveWindowSegmenter:
    """Adaptive beat segmentation (Algorithm 1 & 2, Eq. 5-8).

    ``scorer(x)`` receives a one-dimensional segment already processed by
    :func:`prepare_segment` (length ``M``, centered, min-max scaled to
    ``[0, 1]``) and returns ``P(B)``, the probability that it is a valid beat.

    Note (Vietnamese): scorer nhận đoạn 1D đã chuẩn hoá bởi prepare_segment
    và trả xác suất nhịp hợp lệ P(B).
    """

    def __init__(
        self,
        scorer: Callable[[np.ndarray], float],
        fs: int = FS,
        pb: float = 0.9,
        K: int = 16,
        eta_w: float = 0.9,
        eta_of: float = 0.1,
        eta_ar: float = 5 / 11,
        eta_s: Optional[float] = None,
        eta_cmin: float = 0.45,
        eta_cmax: float = 1.45,
        eta_sof: float = 0.02,
        eta_delta: float = 0.9,
        eta_l: float = 0.5,
        eta_r: float = 0.5,
        init_beats: int = 16,
        min_interval_s: float = 0.2,
        max_init_retries: int = 300,
    ):
        """Initialize the adaptive state and all tuning parameters.

        Args:
            scorer: Maps a prepared segment to its beat probability ``P(B)``.
            fs: Sampling rate in Hz.
            pb: Probability above which a window is accepted as a beat.
            K: Number of recent intervals in the moving average of C-bar.
            eta_w: Factor converting C-bar into the search-window size.
            eta_of: Offset factor applied after an accepted beat.
            eta_ar: Front/back split ratio of the beat boundaries.
            eta_s: Step-size factor; defaults to ``3 * eta_w / 11``.
            eta_cmin: Lower bound factor for a valid interval.
            eta_cmax: Upper bound factor for a valid interval.
            eta_sof: Small-step factor used for short intervals.
            eta_delta: Fraction of C-bar used for the beat boundaries.
            eta_l: Left-boundary factor of the previous beat.
            eta_r: Right-boundary factor of the previous beat.
            init_beats: Number of beats required to initialize the window.
            min_interval_s: Shortest plausible interval in seconds.
            max_init_retries: Maximum number of initialization attempts.
        """
        self.scorer, self.fs = scorer, fs
        self.pb, self.K = pb, K
        self.eta_w, self.eta_of, self.eta_ar = eta_w, eta_of, eta_ar
        # Text: eta_s = 3*eta_w/11; pseudo-code Fig. 9: 3/11.
        self.eta_s = 3 * eta_w / 11 if eta_s is None else eta_s
        self.eta_cmin, self.eta_cmax = eta_cmin, eta_cmax
        self.eta_sof, self.eta_delta = eta_sof, eta_delta
        self.eta_l, self.eta_r = eta_l, eta_r
        self.init_beats, self.max_init_retries = init_beats, max_init_retries
        self.min_interval = int(min_interval_s * fs)
        self._reset(omega=ceil(0.5 * fs))

    # ---------------------------------------------------------------- state
    def _reset(self, omega: int) -> None:
        """Reset the adaptive state for a new search window.

        Args:
            omega: Initial search-window size in samples.
        """
        self.omega = omega
        self.step = ceil(self.eta_s * omega)
        self.cp_prev: Optional[int] = None
        self.intervals: List[int] = []
        self.cbar: Optional[float] = None
        self.cp_min, self.cp_max = self.min_interval, inf
        self.small_step = False

    # ---------------------------------------------------------------- Algorithm 2
    def _forward(self, ecg: np.ndarray, wst: int):
        """Process one search window of the signal.

        Args:
            ecg: One-dimensional ECG signal.
            wst: Start sample of the current search window.

        Returns:
            A triple ``(accepted, next_wst, detection)``: whether a valid beat
            was accepted, the next window start, and the detection record
            (``None`` when no beat was accepted).
        """
        seg = ecg[wst : wst + self.omega]
        p = self.scorer(prepare_segment(seg, m=M, return_array=True))  # f^p
        if p < self.pb:
            inc = ceil(self.omega * self.eta_sof) if self.small_step else self.step
            return False, wst + max(inc, 1), None

        cp = wst + local_critical_point(seg)  # f^c
        if self.cp_prev is None:
            self.cp_prev = cp
            return False, cp + max(ceil(self.omega * self.eta_of), 1), None

        c = cp - self.cp_prev
        prev_c = self.intervals[-1] if self.intervals else None

        if self.cp_min <= c <= self.cp_max:  # valid interval (Eq. 5, 8)
            self.intervals.append(c)
            kappa = min(len(self.intervals), self.K)
            self.cbar = min(float(np.mean(self.intervals[-kappa:])), M / 2)
            self.omega = ceil(self.cbar * self.eta_w)
            self.step = ceil(self.cbar * self.eta_s)
            self.cp_min = ceil(self.cbar * self.eta_cmin)
            self.cp_max = ceil(self.cbar * self.eta_cmax)
            wst_new = cp + max(ceil(self.cbar * self.eta_of), 1)
            bl = cp - ceil(self.cbar * self.eta_delta * self.eta_ar)
            br = cp + ceil(self.cbar * self.eta_delta * (1 - self.eta_ar))
            self.small_step = False
            return True, wst_new, self._detection(cp, bl, br, c, prev_c)

        if c < self.cp_min:  # cp too close -> noisy cp
            self.small_step = True
            return False, cp + max(ceil(self.omega * self.eta_sof), 1), None

        # c > cp_max: cut with the current parameters; do NOT update C-bar
        cb = self.cbar if self.cbar is not None else self.omega
        bl = cp - ceil(cb * self.eta_delta * self.eta_ar)
        br = cp + ceil(cb * self.eta_delta * (1 - self.eta_ar))
        self.small_step = False
        return True, cp + max(ceil(self.omega * self.eta_of), 1), self._detection(
            cp, bl, br, c, prev_c
        )

    def _detection(self, cp, bl, br, c, prev_c):
        """Build a detection record, including the previous beat's bounds.

        Args:
            cp: Critical point of the current beat.
            bl: Left boundary of the current beat.
            br: Right boundary of the current beat.
            c: Interval since the previous critical point.
            prev_c: Previous accepted interval, if available.

        Returns:
            A :class:`Detection` carrying both current and previous bounds.
        """
        d = Detection(cp=cp, bl=bl, br=br)
        if self.cp_prev is not None:
            d.prev_cp = self.cp_prev
            left = prev_c if prev_c is not None else c
            d.prev_bl = self.cp_prev - ceil(self.eta_l * left)
            d.prev_br = self.cp_prev + ceil(self.eta_r * c)
        self.cp_prev = cp
        return d

    # ---------------------------------------------------------------- Algorithm 1
    def _initial_window(self, ecg: np.ndarray) -> int:
        """Estimate the initial window size from the first beats of ``ecg``.

        Args:
            ecg: One-dimensional ECG signal.

        Returns:
            The adapted search-window size, or the fallback size when the
            initialization budget is exhausted.
        """
        omega0, q = ceil(0.5 * self.fs), 0
        while True:
            self._reset(omega0)
            j, wst = 0, 0
            while wst < len(ecg) - 16:
                ok, wst, _ = self._forward(ecg, wst)
                if ok:
                    j += 1
                    if j == self.init_beats:
                        return self.omega
                if j < self.init_beats and wst > 40 * self.fs:
                    break
            else:
                return self.omega
            q += 1
            if q > self.max_init_retries:
                return omega0
            omega0 = ceil(0.5 * self.fs * exp(q / 100))

    def segment(self, ecg: np.ndarray) -> SegmentationResult:
        """Segment a single-lead ECG signal into adaptive beat windows.

        Args:
            ecg: ECG signal with shape ``(T,)``; extra axes are flattened.

        Returns:
            Critical points, two sets of segment spans and the adaptation
            traces collected while scanning the signal.
        """
        ecg = np.asarray(ecg, dtype=np.float32).reshape(-1)
        omega0 = self._initial_window(ecg)
        self._reset(omega0)
        res, wst, n = SegmentationResult(), 0, len(ecg)
        while wst < n - 16:
            ok, wst, det = self._forward(ecg, wst)
            if not ok or det is None:
                continue
            if not res.critical_points and det.prev_cp is not None:
                res.critical_points.append(det.prev_cp)
            res.critical_points.append(det.cp)
            res.segments_I.append((max(det.bl, 0), min(det.br, n)))
            if det.prev_bl is not None:
                res.segments_II.append((max(det.prev_bl, 0), min(det.prev_br, n)))
            res.omega_trace.append(self.omega)
            res.step_trace.append(self.step)
            res.cbar_trace.append(self.cbar if self.cbar is not None else float("nan"))
        return res


class AdaptiveBeatWindower:
    """Adapter that uses :class:`AdaptiveWindowSegmenter` in the GN pipeline."""

    def __init__(self, segmenter: AdaptiveWindowSegmenter, method: str = "II"):
        """Initialize the adapter.

        Args:
            segmenter: Configured adaptive segmenter.
            method: ``"I"`` for current-beat bounds or ``"II"`` for
                previous-beat bounds.

        Raises:
            ValueError: If ``method`` is not ``"I"`` or ``"II"``.
        """
        if method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Segment a multi-lead record, returning one ragged window per beat.

        Args:
            signals: Record with shape ``(T, leads)`` or ``(T,)``.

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
        # Run segmentation on lead 0, then cut all leads with the same spans.
        res = self.segmenter.segment(arr[:, 0])
        spans = res.segments_II if self.method == "II" else res.segments_I
        if not spans:
            return np.empty((0,), dtype=object), []
        windows = [arr[s:e].astype(np.float32) for s, e in spans if e > s]
        spans = [(s, e) for s, e in spans if e > s]
        if not windows:
            return np.empty((0,), dtype=object), []
        # Ragged segments -> object array for compatibility with ECGDataset.
        out = np.empty(len(windows), dtype=object)
        for i, w in enumerate(windows):
            out[i] = w
        return out, spans
