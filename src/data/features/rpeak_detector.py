
"""R-peak detection for the adaptive RR-interval pipeline (Hamilton-Tompkins).

Implements the deterministic Hamilton-Tompkins QRS detection chain:
1. Zero-phase 5-15 Hz Butterworth bandpass filter,
2. Derivative -> square,
3. Centered moving-window integration (~150 ms),
4. Adaptive SPKI/NPKI thresholds + 200 ms refractory + search-back,
5. Symmetric R-peak refinement around the centered integration peak.

``detect`` is run once over the whole continuous record.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt

__all__ = ["HamiltonTompkinsConfig", "HamiltonTompkinsDetector"]


@dataclass(frozen=True)
class HamiltonTompkinsConfig:
    """Parameters for the detector (Pan/Hamilton-Tompkins defaults)."""

    lowcut: float = 5.0
    highcut: float = 15.0
    order: int = 2  # filtfilt applies twice -> effective order 4
    integration_ms: float = 150.0
    refractory_ms: float = 200.0
    noise_gain: float = 0.25  # TH1 = NPKI + 0.25*(SPKI-NPKI)
    search_back_factor: float = 1.66
    search_back_gain: float = 0.5  # TH2 = 0.5*TH1
    min_rr_s: float = 0.2
    max_rr_s: float = 2.0
    init_seconds: float = 2.0
    refine_half_ms: float = 50.0  # Symmetric +/-50 ms refinement window around centered envelope

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


class HamiltonTompkinsDetector:
    """Adaptive QRS detector returning R-peak sample indices."""

    def __init__(self, fs: float = 360.0, config: Optional[HamiltonTompkinsConfig] = None):
        if fs <= 0:
            raise ValueError("fs must be > 0")
        self.fs = float(fs)
        self.cfg = config or HamiltonTompkinsConfig()

    def metadata(self) -> dict[str, object]:
        return {
            "type": "hamilton_tompkins",
            "fs_hz": float(self.fs),
            "config": self.cfg.as_dict(),
            "reference": "Hamilton & Tompkins (1986), doi:10.1109/TBME.1986.325867",
        }

    # ------------------------------------------------------------------ core
    def _filtered_chain(self, x: np.ndarray, eff_fs: float) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        nyq = eff_fs / 2.0
        low, high = max(cfg.lowcut / nyq, 1e-6), min(cfg.highcut / nyq, 1 - 1e-6)
        if not 0 < low < high < 1:
            raise ValueError(f"lowcut/highcut invalid for fs={eff_fs}")
        b, a = butter(cfg.order, [low, high], btype="bandpass")
        filtered = filtfilt(b, a, x)
        deriv = np.diff(filtered, prepend=filtered[0])
        squared = deriv * deriv
        win = max(1, int(round(cfg.integration_ms * eff_fs / 1000.0)))
        integrated = np.convolve(squared, np.ones(win, dtype=np.float64) / win, mode="same")
        return filtered, integrated

    @staticmethod
    def _candidate_peaks(y: np.ndarray) -> np.ndarray:
        """Local maxima (rising -> falling transitions)."""
        if y.size < 3:
            return np.arange(y.size, dtype=np.int64)
        rising = np.diff(y) > 0
        cand = np.where(rising[:-1] & ~rising[1:])[0] + 1
        cand = np.concatenate((cand, [int(np.argmax(y))]))
        return np.unique(cand)

    def _refine_rpeak(self, filtered: np.ndarray, idx: int, eff_fs: float) -> int:
        """Locate the actual R-peak symmetrically around a centered envelope peak.

        Both ``filtfilt`` and ``np.convolve(..., mode="same")`` are zero-phase /
        centered, so the true R-peak lies symmetrically around ``idx`` rather
        than strictly ahead of it.
        """
        half = max(6, int(round(self.cfg.refine_half_ms * eff_fs / 1000.0)))
        lo = max(0, int(idx) - half)
        hi = min(len(filtered), int(idx) + half + 1)
        if lo >= hi:
            return int(idx)
        return int(lo + np.argmax(np.abs(filtered[lo:hi])))

    def detect(self, signal: np.ndarray, fs: Optional[float] = None) -> np.ndarray:
        """Return sorted, unique R-peak sample indices without mutating ``self.fs``."""
        eff_fs = float(fs) if fs is not None else self.fs
        if eff_fs <= 0:
            raise ValueError("fs must be > 0")
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        min_len = max(32, int(0.3 * eff_fs))
        if x.size < min_len:
            return np.empty(0, dtype=np.int64)

        cfg = self.cfg
        filtered, y = self._filtered_chain(x, eff_fs)
        y = np.maximum(y, 0.0)
        refractory = max(1, int(round(cfg.refractory_ms * eff_fs / 1000.0)))
        min_rr = max(1, int(round(cfg.min_rr_s * eff_fs)))
        max_rr = max(min_rr + 1, int(round(cfg.max_rr_s * eff_fs)))

        init_n = min(y.size, max(1, int(cfg.init_seconds * eff_fs)))
        spki = 0.6 * float(np.max(y[:init_n])) + 1e-12
        npki = 0.01 * spki
        rr_avg = int(round(eff_fs))  # start at ~60 bpm

        peaks: list[int] = []
        last_peak = -refractory

        def _accept_peak(chosen_idx: int, peak_val: float) -> None:
            nonlocal spki, rr_avg, last_peak
            r = self._refine_rpeak(filtered, chosen_idx, eff_fs)
            if peaks and (r - peaks[-1]) < refractory:
                return
            peaks.append(r)
            spki = 0.125 * peak_val + 0.875 * spki
            if len(peaks) >= 2:
                rr = peaks[-1] - peaks[-2]
                if min_rr <= rr <= max_rr:
                    rr_avg = int(round(0.875 * rr_avg + 0.125 * rr))
            last_peak = r

        for p in self._candidate_peaks(y):
            p = int(p)
            if p - last_peak < refractory:
                continue

            th1 = npki + cfg.noise_gain * (spki - npki)
            th2 = cfg.search_back_gain * th1
            val = float(y[p])

            # True Hamilton-Tompkins search-back: if a long RR gap (>1.66 * rr_avg)
            # occurred BEFORE this peak, recover any missed beat >= TH2 inside the gap.
            if peaks and (p - last_peak) > cfg.search_back_factor * rr_avg:
                sb_lo = max(0, last_peak + refractory)
                sb_hi = min(y.size, p - refractory + 1)
                if sb_lo < sb_hi:
                    sb_rel = int(np.argmax(y[sb_lo:sb_hi]))
                    sb_val = float(y[sb_lo + sb_rel])
                    if sb_val >= th2:
                        _accept_peak(sb_lo + sb_rel, sb_val)
                        # Recompute thresholds after recovering the missed beat
                        th1 = npki + cfg.noise_gain * (spki - npki)
                        th2 = cfg.search_back_gain * th1
                        if p - last_peak < refractory:
                            continue

            if val >= th1:
                _accept_peak(p, val)
            elif val >= th2 and peaks and (p - last_peak) > cfg.search_back_factor * rr_avg:
                _accept_peak(p, val)
            else:
                npki = 0.125 * val + 0.875 * npki

        return np.asarray(peaks, dtype=np.int64)
