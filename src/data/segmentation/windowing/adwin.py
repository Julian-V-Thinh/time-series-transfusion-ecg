
from .base import BaseWindower

from dataclasses import dataclass, field
from math import ceil, exp, inf
from typing import Callable, List, Optional

import numpy as np


#TODO:  RRinterval adaptive windowing algorithm 
class AdaptiveRRintervalWindowing(BaseWindower):

    def __scores(self, seg: np.ndarray) -> float:
        """Tính f^p() cho một đoạn."""
        return np.max(seg) - np.min(seg)

    



# ----------------------------------------------------------------------------
# f^c(): điểm critical (cp) cục bộ trong đoạn ζ_tmp  (Fig. 7)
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
