from __future__ import annotations

from abc import ABC, abstractmethod

from typing import List, Tuple
import numpy as np


class BaseWindower(ABC):
    """Common interface: ``(T, leads)`` plus sample spans for each window."""

    @abstractmethod
    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into windows.

        Args:
            signals: Record with shape ``(T, leads)``.

        Returns:
            A pair ``(windows, spans)`` with the cut windows and their
            half-open ``(start, end)`` sample spans.

        Raises:
            NotImplementedError: Subclasses must implement this method.
        """
        raise NotImplementedError



"""
CNN classifier 
"""

# """Bridge between the BeatCNN models and the adaptive windowing algorithm."""
#
# from __future__ import annotations
#
# from pathlib import Path
# from typing import Optional
#
# import numpy as np
# import torch
#
# __all__ = ["CNNBeatScorer", "build_beat_scorer"]
#
#
# class CNNBeatScorer:
#     """Score a candidate beat window with the ``f^p`` CNN probability.
#
#     The returned value is the model's probability for class 1 (a valid beat).
#     """
#
#     def __init__(self, model: torch.nn.Module, device=None):
#         """Move the model to the target device and switch it to evaluation mode.
#
#         Args:
#             model: Trained BeatCNN module producing two class logits.
#             device: Torch device override; auto-detected when omitted.
#         """
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.model = model.to(self.device).eval()
#
#     @torch.no_grad()
#     def __call__(self, x: np.ndarray) -> float:
#         """Return the valid-beat probability of a one-dimensional signal segment.
#
#         Constant segments (degenerate min-max range) are assigned zero without
#         invoking the model.
#
#         Args:
#             x: One-dimensional beat window of samples.
#
#         Returns:
#             Probability in ``[0, 1]`` that the window contains a valid beat.
#         """
#         x = np.asarray(x, dtype=np.float32)
#         # Constant segments (degenerate min-max range) contain no beat.
#         if float(x.max() - x.min()) < 1e-6:
#             return 0.0
#         t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(1, 1, -1).to(
#             self.device
#         )
#         return float(torch.softmax(self.model(t), dim=1)[0, 1])
#
#     @classmethod
#     def from_checkpoint(cls, path: str | Path, device=None):
#         """Build a scorer from saved BeatCNN weights.
#
#         Args:
#             path: Path to the checkpoint file.
#             device: Torch device override; auto-detected when omitted.
#
#         Returns:
#             A scorer holding the restored model in evaluation mode.
#         """
#         from src.models.beatcnn import load_checkpoint
#
#         return cls(load_checkpoint(path, map_location="cpu"), device)
#
#
# def build_beat_scorer(
#     checkpoint: Optional[str | Path] = None,
#     arch: str = "paper",
#     device=None,
# ) -> CNNBeatScorer:
#     """Build the ``f^p`` scorer used by adaptive windowing.
#
#     A missing checkpoint is only intended for smoke tests with randomly
#     initialized weights; real pipelines pass
#     ``AdaptiveWindowingConfig.checkpoint``.
#
#     Args:
#         checkpoint: Optional path to trained BeatCNN weights.
#         arch: Architecture key used when ``checkpoint`` is not supplied.
#         device: Torch device override; auto-detected when omitted.
#
#     Returns:
#         A scorer ready to evaluate candidate beat windows.
#     """
#     from src.models.beatcnn import build_model, load_checkpoint
#
#     if checkpoint:
#         model = load_checkpoint(checkpoint, map_location="cpu")
#     else:
#         model = build_model(arch)
#     return CNNBeatScorer(model, device=device)
#
#
# """Hamilton-Tompkins R-peak detection, a temporary stand-in for BeatCNN.
#
# The beat classifier has no usable checkpoint yet, so the adaptive pipeline
# needs another predictor. :class:`HamiltonTompkinsDetector` plays the role of
# ``f^p()`` (is there a beat in the window?) and ``f^c()`` (where is the critical
# point?) from Niroshana et al. 2023:
#
#     1. band-pass 5-15 Hz (remove baseline wander and muscle noise)
#     2. derivative -> squaring (emphasize high-frequency QRS content)
#     3. moving-window integration (~150 ms) -> QRS energy envelope
#     4. adaptive SPKI/NPKI thresholding + 200 ms refractory + search-back
#
# Main API::
#
#     det = HamiltonTompkinsDetector(fs=360)
#     peaks = det.detect(signal)              # np.ndarray[int] R-peak positions
#
# The detector runs once on the whole signal and its peak sequence is passed to
# ``AdaptiveRRIntervalSegmenter``. Running it on short windows creates spurious
# peaks from band-pass edge effects.
#
# Note (Vietnamese): Detector chạy một lần trên toàn tín hiệu, không chạy trên
# từng cửa sổ ngắn để tránh đỉnh giả ở biên band-pass.
# """
#
# from __future__ import annotations
#
# from dataclasses import dataclass
# from typing import Optional
#
# import numpy as np
# from scipy.signal import butter, filtfilt
#
# __all__ = [
#     "HamiltonTompkinsConfig",
#     "HamiltonTompkinsDetector",
# ]
#
#
# @dataclass(frozen=True)
# class HamiltonTompkinsConfig:
#     """Detector parameters, defaulting to classic Pan/Tompkins values.
#
#     Attributes:
#         lowcut: Lower band-pass cutoff in Hz.
#         highcut: Upper band-pass cutoff in Hz.
#         order: Butterworth order applied twice by ``filtfilt`` (effective 4).
#         integration_ms: Moving-window integration length in milliseconds.
#         refractory_ms: Minimum spacing between two accepted peaks.
#         noise_gain: Weight of NPKI in ``TH1 = NPKI + noise_gain*(SPKI-NPKI)``.
#         search_back_factor: Interval multiple that triggers search-back.
#         search_back_gain: Fraction of ``TH1`` used as the search-back threshold
#             ``TH2``.
#         min_rr_s: Shortest plausible RR interval in seconds.
#         max_rr_s: Longest plausible RR interval in seconds.
#         init_seconds: Length of the initialization window in seconds.
#     """
#
#     lowcut: float = 5.0
#     highcut: float = 15.0
#     order: int = 2
#     integration_ms: float = 150.0
#     refractory_ms: float = 200.0
#     noise_gain: float = 0.25
#     search_back_factor: float = 1.66
#     search_back_gain: float = 0.5
#     min_rr_s: float = 0.2
#     max_rr_s: float = 2.0
#     init_seconds: float = 2.0
#
#
# class HamiltonTompkinsDetector:
#     """Adaptive QRS detector returning R-peak sample indices."""
#
#     def __init__(self, fs: float = 360.0, config: Optional[HamiltonTompkinsConfig] = None):
#         """Initialize the detector.
#
#         Args:
#             fs: Sampling rate in Hz.
#             config: Detector parameters; defaults are used when omitted.
#
#         Raises:
#             ValueError: If ``fs`` is not positive.
#         """
#         if fs <= 0:
#             raise ValueError("fs must be > 0")
#         self.fs = float(fs)
#         self.cfg = config or HamiltonTompkinsConfig()
#
#     # ------------------------------------------------------------------ core
#     def _filtered_chain(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
#         """Band-pass filter the signal and build the QRS energy envelope.
#
#         Args:
#             x: One-dimensional ECG signal.
#
#         Returns:
#             A pair ``(filtered, integrated)`` with the band-passed signal and
#             its squared-and-integrated envelope.
#
#         Raises:
#             ValueError: If the configured cutoffs are invalid for ``fs``.
#         """
#         cfg = self.cfg
#         nyq = self.fs / 2.0
#         low, high = max(cfg.lowcut / nyq, 1e-6), min(cfg.highcut / nyq, 1 - 1e-6)
#         if not 0 < low < high < 1:
#             raise ValueError(f"Invalid lowcut/highcut for fs={self.fs}")
#         b, a = butter(cfg.order, [low, high], btype="bandpass")
#         filtered = filtfilt(b, a, x)
#         deriv = np.diff(filtered, prepend=filtered[0])
#         squared = deriv * deriv
#         win = max(1, int(round(cfg.integration_ms * self.fs / 1000.0)))
#         integrated = np.convolve(squared, np.ones(win, dtype=np.float64) / win, mode="same")
#         return filtered, integrated
#
#     @staticmethod
#     def _candidate_peaks(y: np.ndarray) -> np.ndarray:
#         """Return local maxima of an envelope (rising slope -> falling slope).
#
#         Args:
#             y: One-dimensional QRS energy envelope.
#
#         Returns:
#             Sorted unique indices of the envelope maxima.
#         """
#         rising = np.diff(y) > 0
#         cand = np.where(rising[:-1] & ~rising[1:])[0] + 1
#         cand = np.concatenate((cand, [int(np.argmax(y))])) if y.size else cand
#         return np.unique(cand)
#
#     def _refine_rpeak(self, filtered: np.ndarray, idx: int, win: int) -> int:
#         """Refine the R-peak location around an envelope maximum.
#
#         Because ``convolve(..., mode="same")`` centers the envelope, its
#         maximum precedes the R peak by roughly 0-0.5*win samples rather than
#         following it by win/2 as with a causal filter. The search window is
#         therefore shifted backwards.
#
#         Args:
#             filtered: Band-pass filtered signal.
#             idx: Index of the envelope maximum.
#             win: Integration window length in samples.
#
#         Returns:
#             Sample index of the largest absolute filtered value nearby.
#         """
#         back = max(2, int(round(0.01 * self.fs)))
#         ahead = max(8, int(round(0.45 * win)))
#         lo = max(0, idx - back)
#         hi = min(len(filtered), idx + ahead + 1)
#         if lo >= hi:
#             return int(idx)
#         return int(lo + np.argmax(np.abs(filtered[lo:hi])))
#
#     def detect(self, signal: np.ndarray, fs: Optional[float] = None) -> np.ndarray:
#         """Detect unique, sorted R peaks in an ECG signal.
#
#         Args:
#             signal: ECG signal; any leading axes are flattened.
#             fs: Optional sampling rate overriding the one set at construction.
#
#         Returns:
#             Sorted array of R-peak sample indices, empty when the signal is
#             too short.
#         """
#         if fs is not None:
#             self.fs = float(fs)
#         x = np.asarray(signal, dtype=np.float64).reshape(-1)
#         min_len = max(32, int(0.3 * self.fs))
#         if x.size < min_len:
#             return np.empty(0, dtype=np.int64)
#
#         cfg = self.cfg
#         filtered, y = self._filtered_chain(x)
#         y = np.maximum(y, 0.0)
#         win = max(1, int(round(cfg.integration_ms * self.fs / 1000.0)))
#         refractory = max(1, int(round(cfg.refractory_ms * self.fs / 1000.0)))
#         min_rr = max(1, int(round(cfg.min_rr_s * self.fs)))
#         max_rr = max(min_rr + 1, int(round(cfg.max_rr_s * self.fs)))
#
#         init_n = min(y.size, max(1, int(cfg.init_seconds * self.fs)))
#         spki = 0.6 * float(np.max(y[:init_n])) + 1e-12
#         npki = 0.01 * spki
#         rr_avg = int(round(self.fs))  # initialize at 60 bpm
#
#         peaks: list[int] = []
#         last_peak = -refractory
#
#         for p in self._candidate_peaks(y):
#             p = int(p)
#             if p - last_peak < refractory:
#                 continue
#
#             th1 = npki + cfg.noise_gain * (spki - npki)
#             th2 = cfg.search_back_gain * th1
#             val = float(y[p])
#
#             if val >= th1:
#                 chosen, peak_val = p, val
#             elif val >= th2 and (p - last_peak) > cfg.search_back_factor * rr_avg:
#                 # search-back: recover a QRS missed by the high threshold during
#                 # the refractory wait interval
#                 lo, hi = max(0, last_peak + refractory), min(y.size, p + 1)
#                 if lo >= hi:
#                     npki = 0.125 * val + 0.875 * npki
#                     continue
#                 chosen = lo + int(np.argmax(y[lo:hi]))
#                 peak_val = float(y[chosen])
#             else:
#                 npki = 0.125 * val + 0.875 * npki
#                 continue
#
#             r = self._refine_rpeak(filtered, chosen, win)
#             if peaks and (r - peaks[-1]) < refractory:
#                 continue
#             peaks.append(r)
#             spki = 0.125 * peak_val + 0.875 * spki
#             if len(peaks) >= 2:
#                 rr = peaks[-1] - peaks[-2]
#                 if min_rr <= rr <= max_rr:
#                     rr_avg = int(round(0.875 * rr_avg + 0.125 * rr))
#             last_peak = r
#
#         return np.asarray(peaks, dtype=np.int64)
