"""Fixed-length windowing strategies for multi-lead ECG records."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from configs.data import MITBIHDataset

_DEFAULT_FS = float(MITBIHDataset().fs)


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


class FixedWindower(BaseWindower):
    """Windower whose output windows all have the same length."""

    seq_len: int


class HardFixedWindowing(FixedWindower):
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


class FixedRpeakWindowing(FixedWindower):
    """Cut fixed-length windows centered on detected or supplied R peaks.

    The half-open interval ``[start, end)`` follows the same convention as
    :class:`HardFixedWindowing`::

        start = r - left
        end   = r + right            # = start + seq_len
        seq_len = left + right

    With ``left=197, right=186`` (``seq_len=383``), an R peak at sample
    ``r=1000`` yields ``[803, 1186)``: 197 samples before R, R at local index
    197, and 186 samples from R onward (including R).

    R peaks can be supplied at construction time (e.g. from annotations) or
    via ``apply(..., rpeaks=...)``. Otherwise they are detected on lead 0 with
    ``neurokit2.ecg_peaks``. Beats too close to the signal boundaries
    (``start < 0`` or ``end > T``) are skipped so every window has exactly
    ``seq_len`` samples.
    """

    def __init__(
        self,
        left: int,
        right: int,
        *,
        fs: float = _DEFAULT_FS,
        rpeaks: Optional[Sequence[int]] = None,
    ):
        """Initialize R-peak windowing.

        Args:
            left: Number of samples before each R peak.
            right: Number of samples from each R peak onward, including R.
            fs: Sampling rate in Hz, used for automatic peak detection.
            rpeaks: Optional R-peak positions; detected lazily when omitted.

        Raises:
            ValueError: If ``left`` or ``right`` is not positive.
        """
        if left <= 0 or right <= 0:
            raise ValueError("left and right must be > 0")
        self.left = int(left)
        self.right = int(right)
        self.seq_len = self.left + self.right
        self.fs = float(fs)
        self.rpeaks = self._normalize_rpeaks(rpeaks)

    @staticmethod
    def _normalize_rpeaks(
        rpeaks: Optional[Sequence[int]],
    ) -> Optional[np.ndarray]:
        """Round, sort and deduplicate R-peak positions.

        Args:
            rpeaks: R-peak sample indices, or ``None``.

        Returns:
            Sorted unique integer indices, or ``None`` when input is ``None``.
        """
        if rpeaks is None:
            return None
        peaks = np.asarray(rpeaks, dtype=np.float64).reshape(-1)
        return np.unique(np.rint(peaks).astype(np.int64))

    @staticmethod
    def _detect_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
        """Detect R peaks on a single lead using neurokit2.

        Args:
            ecg: One-dimensional ECG signal.
            fs: Sampling rate in Hz.

        Returns:
            Array of detected R-peak sample indices.

        Raises:
            ImportError: If ``neurokit2`` is unavailable and no peaks were
                supplied by the caller.
        """
        try:
            import neurokit2 as nk
        except ImportError as exc:
            raise ImportError(
                "FixedRpeakWindowing requires neurokit2 to detect R peaks; "
                "otherwise pass `rpeaks=` from annotations."
            ) from exc

        _, info = nk.ecg_peaks(ecg, sampling_rate=fs)
        return np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64).reshape(-1)

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut one fixed-length window around each usable R peak.

        Args:
            signals: Record with shape ``(T, leads)`` or ``(T,)``.
            rpeaks: Optional R peaks overriding the ones given at construction.

        Returns:
            A pair ``(windows, spans)`` with stacked ``(N, seq_len, leads)``
            windows and their half-open sample spans. Empty windows are
            returned when the record is too short or no peak fits.

        Raises:
            ValueError: If ``signals`` is not one- or two-dimensional.
        """
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must have shape (T, leads), got {arr.shape}")

        total, leads = arr.shape
        empty = np.empty((0, self.seq_len, leads), dtype=np.float32)
        if total < self.seq_len:
            return empty, []

        peaks = self._normalize_rpeaks(rpeaks) if rpeaks is not None else self.rpeaks
        if peaks is None:
            peaks = np.unique(self._detect_rpeaks(arr[:, 0], self.fs))

        spans: List[Tuple[int, int]] = []
        for r in peaks:
            r = int(r)
            if not 0 <= r < total:
                continue
            start = r - self.left
            end = r + self.right
            if start < 0 or end > total:
                continue
            spans.append((start, end))

        if not spans:
            return empty, []

        windows = np.stack([arr[s:e] for s, e in spans], axis=0).astype(np.float32)
        return windows, spans
