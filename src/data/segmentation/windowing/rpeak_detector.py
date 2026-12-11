"""R-peak detection for the adaptive RR-interval pipeline.

The adaptive stage follows Niroshana et al. (2023), which relies on two learned
predictors: ``f^p()`` (does a window contain a beat?) and ``f^c()`` (where is the
critical point / R-peak?).  A trained BeatCNN is optional here, so this module
also provides a deterministic, well-understood stand-in: the Hamilton-Tompkins
QRS detector.  It supplies both ``f^p`` (a detected QRS is treated as a valid
beat) and ``f^c`` (the refined R-peak sample).

Hamilton-Tompkins chain implemented below:

1. band-pass 5-15 Hz (removes baseline wander and muscle noise),
2. derivative -> square (emphasises the high-frequency QRS slope),
3. moving-window integration (~150 ms) -> QRS energy envelope,
4. adaptive SPKI/NPKI thresholds + 200 ms refractory + search-back.

``detect`` is run **once over the whole record**; running it on short windows
creates spurious peaks at the filter boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt

__all__ = [
    "HamiltonTompkinsConfig",
    "HamiltonTompkinsDetector",
]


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
    def _filtered_chain(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        nyq = self.fs / 2.0
        low, high = max(cfg.lowcut / nyq, 1e-6), min(cfg.highcut / nyq, 1 - 1e-6)
        if not 0 < low < high < 1:
            raise ValueError(f"lowcut/highcut invalid for fs={self.fs}")
        b, a = butter(cfg.order, [low, high], btype="bandpass")
        filtered = filtfilt(b, a, x)
        deriv = np.diff(filtered, prepend=filtered[0])
        squared = deriv * deriv
        win = max(1, int(round(cfg.integration_ms * self.fs / 1000.0)))
        integrated = np.convolve(squared, np.ones(win, dtype=np.float64) / win, mode="same")
        return filtered, integrated

    @staticmethod
    def _candidate_peaks(y: np.ndarray) -> np.ndarray:
        """Local maxima (rising -> falling transitions)."""
        rising = np.diff(y) > 0
        cand = np.where(rising[:-1] & ~rising[1:])[0] + 1
        cand = np.concatenate((cand, [int(np.argmax(y))])) if y.size else cand
        return np.unique(cand)

    def _refine_rpeak(self, filtered: np.ndarray, idx: int, win: int) -> int:
        """Locate the actual R-peak around an integration-envelope maximum.

        ``convolve(..., mode="same")`` centres the envelope, so its maximum
        leads the true R-peak by roughly 0-0.5*win samples.  The search window
        is therefore biased forward.
        """
        back = max(2, int(round(0.01 * self.fs)))
        ahead = max(8, int(round(0.45 * win)))
        lo = max(0, idx - back)
        hi = min(len(filtered), idx + ahead + 1)
        if lo >= hi:
            return int(idx)
        return int(lo + np.argmax(np.abs(filtered[lo:hi])))

    def detect(self, signal: np.ndarray, fs: Optional[float] = None) -> np.ndarray:
        """Return sorted, unique R-peak sample indices."""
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
        rr_avg = int(round(self.fs))  # start at ~60 bpm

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
                # search-back: recover a QRS missed by the high threshold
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
