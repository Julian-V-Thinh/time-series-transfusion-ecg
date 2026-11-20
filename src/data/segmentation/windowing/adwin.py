from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, exp, inf
from typing import Callable, List, Optional, Tuple

import numpy as np

from configs.data import MITBIHDataset
from src.data.preprocessing.augmentation import M, prepare_segment

FS = int(MITBIHDataset().fs)

# windowing -> standardize -> segments
# loader = dynamic batching

# ----------------------------------------------------------------------------
# f^c(): điểm critical (cp) cục bộ trong đoạn ζ_tmp  (Fig. 7)
# ----------------------------------------------------------------------------
def local_critical_point(seg: np.ndarray) -> int:
    """Chọn cực trị cục bộ lệch xa median nhất (theo minh hoạ Fig. 7)."""
    seg = np.asarray(seg, dtype=np.float32)
    med = np.median(seg)
    i_max, i_min = int(np.argmax(seg)), int(np.argmin(seg))
    return i_max if (seg[i_max] - med) >= (med - seg[i_min]) else i_min


@dataclass
class Detection:
    cp: int  # vị trí critical point của nhịp j (mẫu)
    bl: int
    br: int  # biên nhịp j (method I)
    prev_cp: Optional[int] = None  # nhịp j-1
    prev_bl: Optional[int] = None  # biên nhịp j-1 (method II)
    prev_br: Optional[int] = None


@dataclass
class SegmentationResult:
    # critical_points[k] <-> segments_II[k] ; critical_points[k+1] <-> segments_I[k]
    critical_points: List[int] = field(default_factory=list)
    segments_I: List[Tuple[int, int]] = field(default_factory=list)
    segments_II: List[Tuple[int, int]] = field(default_factory=list)
    omega_trace: List[int] = field(default_factory=list)
    step_trace: List[int] = field(default_factory=list)
    cbar_trace: List[float] = field(default_factory=list)


class AdaptiveWindowSegmenter:
    """Adaptive beat segmentation (Algorithm 1 & 2, Eq. 5-8).

    `scorer(x)` nhận đoạn 1D đã qua `prepare_segment` (độ dài M, căn giữa,
    min-max [0,1]) và trả về P(B)=P(valid beat).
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
        self.scorer, self.fs = scorer, fs
        self.pb, self.K = pb, K
        self.eta_w, self.eta_of, self.eta_ar = eta_w, eta_of, eta_ar
        # Văn bản: η_s = 3·η_w/11 ; pseudo-code Fig. 9: 3/11.
        self.eta_s = 3 * eta_w / 11 if eta_s is None else eta_s
        self.eta_cmin, self.eta_cmax = eta_cmin, eta_cmax
        self.eta_sof, self.eta_delta = eta_sof, eta_delta
        self.eta_l, self.eta_r = eta_l, eta_r
        self.init_beats, self.max_init_retries = init_beats, max_init_retries
        self.min_interval = int(min_interval_s * fs)
        self._reset(omega=ceil(0.5 * fs))

    # ---------------------------------------------------------------- state
    def _reset(self, omega: int) -> None:
        self.omega = omega
        self.step = ceil(self.eta_s * omega)
        self.cp_prev: Optional[int] = None
        self.intervals: List[int] = []
        self.cbar: Optional[float] = None
        self.cp_min, self.cp_max = self.min_interval, inf
        self.small_step = False

    # ---------------------------------------------------------------- Algorithm 2
    def _forward(self, ecg: np.ndarray, wst: int):
        """Xử lý một cửa sổ. Trả về (b_plus, wst_mới, Detection | None)."""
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

        if self.cp_min <= c <= self.cp_max:  # nhịp hợp lệ (Eq. 5, 8)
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

        if c < self.cp_min:  # cp quá gần -> cp nhiễu
            self.small_step = True
            return False, cp + max(ceil(self.omega * self.eta_sof), 1), None

        # c > cp_max: cắt bằng tham số hiện tại, KHÔNG đưa vào C̄
        cb = self.cbar if self.cbar is not None else self.omega
        bl = cp - ceil(cb * self.eta_delta * self.eta_ar)
        br = cp + ceil(cb * self.eta_delta * (1 - self.eta_ar))
        self.small_step = False
        return True, cp + max(ceil(self.omega * self.eta_of), 1), self._detection(
            cp, bl, br, c, prev_c
        )

    def _detection(self, cp, bl, br, c, prev_c):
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
    """Adapter để dùng AdaptiveWindowSegmenter trong pipeline GN-style."""

    def __init__(self, segmenter: AdaptiveWindowSegmenter, method: str = "II"):
        if method not in {"I", "II"}:
            raise ValueError("method phải là 'I' hoặc 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals cần (T, leads), nhận {arr.shape}")
        # segmentation chạy trên lead 0, sau đó cắt tất cả lead theo span
        res = self.segmenter.segment(arr[:, 0])
        spans = res.segments_II if self.method == "II" else res.segments_I
        if not spans:
            return np.empty((0,), dtype=object), []
        windows = [arr[s:e].astype(np.float32) for s, e in spans if e > s]
        spans = [(s, e) for s, e in spans if e > s]
        if not windows:
            return np.empty((0,), dtype=object), []
        # ragged segments -> object array để tương thích ECGDataset ragged
        out = np.empty(len(windows), dtype=object)
        for i, w in enumerate(windows):
            out[i] = w
        return out, spans
