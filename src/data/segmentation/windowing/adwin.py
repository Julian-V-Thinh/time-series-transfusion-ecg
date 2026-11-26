"""Adaptive R-R interval windowing for variable-length ECG segments."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from src.data.segmentation.windowing.fiwin import BaseWindower
from src.data.segmentation.windowing.utils import (
    HamiltonTompkinsConfig,
    HamiltonTompkinsDetector,
)

FS = 360


class AdaptiveRRintervalWindowing(BaseWindower):
    """Cut a record into one window per detected R-R cycle.

    Window boundaries are placed at the midpoints between consecutive R peaks,
    so each segment contains exactly one beat and its length follows the
    instantaneous heart rate.  The returned object array therefore holds
    variable-length ``(length, leads)`` windows, which the length-group-aware
    data loader consumes directly.

    Args:
        fs: Sampling frequency in Hz.
        min_rr_s: Shortest accepted R-R interval in seconds.
        max_rr_s: Longest accepted R-R interval in seconds.
        max_change: Maximum relative deviation from the representative R-R
            length; larger cycles are rejected as outliers.
        target_method: Representative-length estimator (``"median"`` or
            ``"mean"``), used only for outlier filtering.
        scorer: Optional callable returning a validity score for a window.
        score_threshold: Minimum score required when ``scorer`` is provided.
        detector_config: Optional Pan/Tompkins detector configuration.
    """

    def __init__(
        self,
        fs: float = FS,
        min_rr_s: float = 0.3,
        max_rr_s: float = 2.0,
        max_change: float = 0.10,
        target_method: str = "median",
        scorer: Optional[Any] = None,
        score_threshold: float = 0.5,
        detector_config: Optional[HamiltonTompkinsConfig] = None,
    ) -> None:
        if fs <= 0:
            raise ValueError("fs must be > 0.")
        self.fs = float(fs)
        self.min_rr_s = float(min_rr_s)
        self.max_rr_s = float(max_rr_s)
        self.max_change = float(max_change)
        self.target_method = str(target_method).lower()
        self.scorer = scorer
        self.score_threshold = float(score_threshold)
        self.detector = HamiltonTompkinsDetector(
            fs=fs,
            config=detector_config
            or HamiltonTompkinsConfig(
                min_rr_s=min_rr_s,
                max_rr_s=max_rr_s,
            ),
        )
        self.target_length: Optional[int] = None

    def _representative_length(self, lengths: Sequence[int]) -> int:
        """Return the representative R-R length used for outlier filtering."""
        values = np.asarray(lengths, dtype=np.float64)
        if len(values) == 0:
            return 0
        if self.target_method == "mean":
            return int(round(float(values.mean())))
        return int(round(float(np.median(values))))

    def apply(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut ``(T, leads)`` signals into adaptive R-R windows.

        Args:
            signals: ECG record with shape ``(T, leads)``.

        Returns:
            Tuple ``(windows, spans)``. ``windows`` is an object array of
            ``(length, leads)`` float32 arrays; ``spans`` contains the matching
            half-open ``(start, end)`` sample intervals.
        """
        record = np.asarray(signals, dtype=np.float32)
        if record.ndim == 1:
            record = record[:, None]
        if record.ndim != 2:
            raise ValueError(
                f"signals must have shape (T, leads), got {record.shape}."
            )

        peaks = self.detector.detect(record[:, 0], fs=self.fs)
        if len(peaks) < 2:
            return np.empty((0,), dtype=object), []

        total = len(record)
        min_len = max(1, int(round(self.min_rr_s * self.fs)))
        max_len = max(min_len + 1, int(round(self.max_rr_s * self.fs)))

        spans: List[Tuple[int, int]] = []
        for index in range(len(peaks) - 1):
            current = int(peaks[index])
            start = (
                int((peaks[index - 1] + current) // 2)
                if index > 0
                else max(0, current - (int(peaks[index + 1]) - current) // 2)
            )
            end = min(
                total,
                int((current + peaks[index + 1]) // 2),
            )
            length = end - start
            if length < min_len or length > max_len or length < 1:
                continue
            spans.append((start, end))

        if not spans:
            return np.empty((0,), dtype=object), []

        lengths = [end - start for start, end in spans]
        self.target_length = self._representative_length(lengths)
        if self.max_change > 0 and self.target_length:
            lower = self.target_length * (1.0 - self.max_change)
            upper = self.target_length * (1.0 + self.max_change)
            filtered = [
                span for span in spans if lower <= (span[1] - span[0]) <= upper
            ]
            if filtered:
                spans = filtered

        windows_list: List[np.ndarray] = []
        kept_spans: List[Tuple[int, int]] = []
        for start, end in spans:
            window = np.ascontiguousarray(record[start:end], dtype=np.float32)
            if self.scorer is not None:
                try:
                    score = float(self.scorer(window[:, 0]))
                except Exception:
                    score = 0.0
                if score < self.score_threshold:
                    continue
            windows_list.append(window)
            kept_spans.append((start, end))

        if not windows_list:
            return np.empty((0,), dtype=object), []
        windows = np.empty((len(windows_list),), dtype=object)
        for index, window in enumerate(windows_list):
            windows[index] = window
        return windows, kept_spans
