from __future__ import annotations

import numpy  as np
from typing import List, Optional, Sequence, Tuple

class BaseWindower:
    """Common interface: ``(T, leads)`` plus sample spans for each window."""
    def apply(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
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

class HardFixedWindowing(BaseWindower):
    """Cut evenly from start to end with a fixed stride."""

    def __init__(self, seq_len: int, stride: int):
        """Initialize the window length and stride.

        Args:
            seq_len: Number of samples in each window.
            stride: Sample offset between consecutive windows.

        Raises:
            ValueError: If ``seq_len`` or ``stride`` is not positive.
        """
        if seq_len <= 0 or stride <= 0:
            raise ValueError("seq_len and stride must be > 0")
        self.seq_len = int(seq_len)
        self.stride = int(stride)
    
    def apply(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into consecutive fixed-length windows.

        Args:
            signals: Record with shape ``(T, leads)``.

        Returns:
            A pair ``(windows, spans)`` with stacked ``(N, seq_len, leads)``
            windows and their half-open sample spans. Empty windows are
            returned when the record is shorter than ``seq_len``.
        """
        total, leads = signals.shape
        if total < self.seq_len:
            return np.empty((0, self.seq_len, leads), dtype=np.float32), []

        spans = [
            (start, start + self.seq_len)
            for start in range(0, total - self.seq_len + 1, self.stride)
        ]
        windows = np.stack(
            [signals[start:end] for start, end in spans],
            axis=0,
        ).astype(np.float32)
        return windows, spans

