"""Phát hiện đỉnh R bằng Hamilton-Tompkins — thay thế tạm thời cho BeatCNN.

CNN phân loại nhịp hiện chưa có checkpoint dùng được, nên luồng adaptive cần
một "predictor" khác. Ở đây ``HamiltonTompkinsDetector`` đóng vai trò ``f^p()``
(có nhịp trong cửa sổ hay không) và ``f^c()`` (vị trí critical point) của
Niroshana et al. 2023:

    1. band-pass 5-15 Hz (loại baseline wander + nhiễu cơ)
    2. derivative -> square (nhấn mạnh thành phần tần số cao của QRS)
    3. moving-window integration (~150 ms) -> envelope năng lượng QRS
    4. ngưỡng thích ứng SPKI/NPKI + refractory 200 ms + search-back

API chính::

    det = HamiltonTompkinsDetector(fs=360)
    peaks = det.detect(signal)              # np.ndarray[int] vị trí đỉnh R

Detector được chạy **một lần trên toàn tín hiệu** rồi đưa dãy R-peak cho
``AdaptiveRRIntervalSegmenter``; không chạy trên từng cửa sổ ngắn vì đó tạo
đỉnh giả do band-pass ở biên cửa sổ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt

__all__ = [
    "HamiltonTompkinsConfig",
    "HamiltonTompkinsDetector",
]


@dataclass(frozen=True)
class HamiltonTompkinsConfig:
    """Tham số của detector. Mặc định theo Pan/Hamilton-Tompkins kinh điển."""

    lowcut: float = 5.0
    highcut: float = 15.0
    order: int = 2  # filtfilt áp dụng 2 lần -> thực tế bậc 4
    integration_ms: float = 150.0
    refractory_ms: float = 200.0
    noise_gain: float = 0.25  # TH1 = NPKI + 0.25*(SPKI-NPKI)
    search_back_factor: float = 1.66
    search_back_gain: float = 0.5  # TH2 = 0.5*TH1
    min_rr_s: float = 0.2
    max_rr_s: float = 2.0
    init_seconds: float = 2.0


class HamiltonTompkinsDetector:
    """Detector QRS thích ứng, trả về vị trí đỉnh R (sample index)."""

    def __init__(self, fs: float = 360.0, config: Optional[HamiltonTompkinsConfig] = None):
        if fs <= 0:
            raise ValueError("fs phải > 0")
        self.fs = float(fs)
        self.cfg = config or HamiltonTompkinsConfig()

    # ------------------------------------------------------------------ core
    def _filtered_chain(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        nyq = self.fs / 2.0
        low, high = max(cfg.lowcut / nyq, 1e-6), min(cfg.highcut / nyq, 1 - 1e-6)
        if not 0 < low < high < 1:
            raise ValueError(f"lowcut/highcut không hợp lệ cho fs={self.fs}")
        b, a = butter(cfg.order, [low, high], btype="bandpass")
        filtered = filtfilt(b, a, x)
        deriv = np.diff(filtered, prepend=filtered[0])
        squared = deriv * deriv
        win = max(1, int(round(cfg.integration_ms * self.fs / 1000.0)))
        integrated = np.convolve(squared, np.ones(win, dtype=np.float64) / win, mode="same")
        return filtered, integrated

    @staticmethod
    def _candidate_peaks(y: np.ndarray) -> np.ndarray:
        """Các cực đại địa phương (đoạn đang tăng -> đang giảm)."""
        rising = np.diff(y) > 0
        cand = np.where(rising[:-1] & ~rising[1:])[0] + 1
        cand = np.concatenate((cand, [int(np.argmax(y))])) if y.size else cand
        return np.unique(cand)

    def _refine_rpeak(self, filtered: np.ndarray, idx: int, win: int) -> int:
        """Tìm lại đỉnh R quanh cực đại envelope.

        Dùng ``convolve(..., mode="same")`` nên envelope được căn giữa: cực đại
        của nó đi *trước* đỉnh R khoảng 0-0.5*win samples, không phải sau
        win/2 như bản causal. Vì vậy cửa sổ tìm kiếm lệch về phía trước.
        """
        back = max(2, int(round(0.01 * self.fs)))
        ahead = max(8, int(round(0.45 * win)))
        lo = max(0, idx - back)
        hi = min(len(filtered), idx + ahead + 1)
        if lo >= hi:
            return int(idx)
        return int(lo + np.argmax(np.abs(filtered[lo:hi])))

    def detect(self, signal: np.ndarray, fs: Optional[float] = None) -> np.ndarray:
        """Trả về mảng vị trí đỉnh R đã sắp xếp, không trùng."""
        if fs is not None:
            self.fs = float(fs)
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        min_len = max(32, int(0.3 * self.fs))
        if x.size < min_len:
            return np.empty(0, dtype=np.int64)

        cfg = self.cfg
        filtered, y = self._filtered_chain(x)
        y = np.maximum(y, 0.0)
        win = max(1, int(round(cfg.integration_ms * self.fs / 1000.0)))
        refractory = max(1, int(round(cfg.refractory_ms * self.fs / 1000.0)))
        min_rr = max(1, int(round(cfg.min_rr_s * self.fs)))
        max_rr = max(min_rr + 1, int(round(cfg.max_rr_s * self.fs)))

        init_n = min(y.size, max(1, int(cfg.init_seconds * self.fs)))
        spki = 0.6 * float(np.max(y[:init_n])) + 1e-12
        npki = 0.01 * spki
        rr_avg = int(round(self.fs))  # khởi đầu 60 bpm

        peaks: list[int] = []
        last_peak = -refractory

        for p in self._candidate_peaks(y):
            p = int(p)
            if p - last_peak < refractory:
                continue

            th1 = npki + cfg.noise_gain * (spki - npki)
            th2 = cfg.search_back_gain * th1
            val = float(y[p])

            if val >= th1:
                chosen, peak_val = p, val
            elif val >= th2 and (p - last_peak) > cfg.search_back_factor * rr_avg:
                # search-back: tìm QRS bị ngưỡng cao bỏ sót trong khoảng chờ
                lo, hi = max(0, last_peak + refractory), min(y.size, p + 1)
                if lo >= hi:
                    npki = 0.125 * val + 0.875 * npki
                    continue
                chosen = lo + int(np.argmax(y[lo:hi]))
                peak_val = float(y[chosen])
            else:
                npki = 0.125 * val + 0.875 * npki
                continue

            r = self._refine_rpeak(filtered, chosen, win)
            if peaks and (r - peaks[-1]) < refractory:
                continue
            peaks.append(r)
            spki = 0.125 * peak_val + 0.875 * spki
            if len(peaks) >= 2:
                rr = peaks[-1] - peaks[-2]
                if min_rr <= rr <= max_rr:
                    rr_avg = int(round(0.875 * rr_avg + 0.125 * rr))
            last_peak = r

        return np.asarray(peaks, dtype=np.int64)
