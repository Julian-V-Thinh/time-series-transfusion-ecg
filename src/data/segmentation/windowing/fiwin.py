from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .base import BaseWindower


class HardFixedWindowing(BaseWindower):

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




def compute_matched_stride(
    records_lengths: Sequence[int],
    records_r_peaks: Sequence[np.ndarray],
    seq_len: int = 512,
    step_beats: int = 2,
    r_peak_offset: int = 256,
) -> int:
    """Tính toán tham số stride cho HardFixedWindowing sao cho tổng số cửa sổ
    sinh ra trên toàn bộ dataset khớp với RPeakAlignedWindowing.

    Args:
        records_lengths: Danh sách tổng số mẫu (T) của từng bản ghi.
        records_r_peaks: Danh sách mảng r_peaks tương ứng của từng bản ghi.
        seq_len: Độ dài cửa sổ (mặc định 512).
        step_beats: Bước nhảy số nhịp của phương pháp đối chiếu.
        r_peak_offset: Vị trí neo đỉnh R của phương pháp đối chiếu.

    Returns:
        Giá trị stride nguyên tối ưu cho HardFixedWindowing.
    """
    target_total_windows = 0
    valid_spans_lengths = []

    for total, r_peaks in zip(records_lengths, records_r_peaks):
        if total < seq_len or len(r_peaks) == 0:
            continue

        # Đếm chính xác số cửa sổ R-aligned hợp lệ sẽ sinh ra
        r_sorted = np.sort(np.asarray(r_peaks, dtype=np.int64))
        count = 0
        for idx in range(0, len(r_sorted), step_beats):
            start = int(r_sorted[idx]) - r_peak_offset
            if start >= 0 and (start + seq_len) <= total:
                count += 1

        target_total_windows += count
        valid_spans_lengths.append(total - seq_len)

    if target_total_windows == 0 or not valid_spans_lengths:
        return seq_len  # Fallback mặc định không chồng lấp

    # Giải phương trình xấp xỉ: sum((T_i - seq_len) // stride + 1) ≈ target_total_windows
    # => stride ≈ sum(T_i - seq_len) / max(1, target_total_windows - num_valid_records)
    num_records = len(valid_spans_lengths)
    denominator = max(1, target_total_windows - num_records)
    estimated_stride = int(round(sum(valid_spans_lengths) / denominator))

    return max(1, estimated_stride)


class SingleBeatFixedWindowing(BaseWindower):
    """B1b baseline: one beat ``[-before, +after]`` edge-padded to ``pad_to``.

    The source window is ``108 + 180 = 288`` samples around each annotated /
    detected R-peak.  It is placed inside the ``pad_to = 512`` output so the R
    peak sits at ``r_peak_offset`` (default 256), then edge padding fills the
    remainder.  Edge padding (replication) is used instead of zeros because
    after z-scoring zero is the signal mean, not the isoelectric baseline.
    """

    def __init__(
        self,
        before: int = 108,
        after: int = 180,
        pad_to: int = 512,
        r_peak_offset: int = 256,
        step_beats: int = 1,
    ):
        if before <= 0 or after <= 0:
            raise ValueError("before and after must be > 0")
        if pad_to < before + after:
            raise ValueError("pad_to must be >= before + after")
        if not (before <= r_peak_offset < pad_to):
            raise ValueError("r_peak_offset must place the R inside the output")
        if step_beats <= 0:
            raise ValueError("step_beats must be > 0")
        self.before = int(before)
        self.after = int(after)
        self.pad_to = int(pad_to)
        self.r_peak_offset = int(r_peak_offset)
        self.step_beats = int(step_beats)
        self.source_len = self.before + self.after
        self.pad_left = self.r_peak_offset - self.before
        self.pad_right = self.pad_to - self.pad_left - self.source_len

    @staticmethod
    def _extract_edge(arr: np.ndarray, start: int, end: int, target: int) -> np.ndarray:
        """Extract ``[start, end)`` and edge-pad clipped samples to ``target``."""
        total = int(arr.shape[0])
        left = max(0, -int(start))
        right = max(0, int(end) - total)
        s0 = max(0, int(start))
        e0 = min(total, int(end))
        seg = np.asarray(arr[s0:e0])
        if seg.shape[0] == 0:
            raise ValueError("cannot edge-pad an empty segment")
        seg = np.pad(seg, ((left, right), (0, 0)), mode="edge")
        if seg.shape[0] < target:
            seg = np.pad(seg, ((0, target - seg.shape[0]), (0, 0)), mode="edge")
        return seg[:target]

    def apply(
        self,
        signals: np.ndarray,
        r_peaks: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must be (T, leads), got {arr.shape}")
        peaks = np.unique(np.asarray(r_peaks, dtype=np.int64).reshape(-1))
        if peaks.size == 0 or arr.shape[0] == 0:
            return np.empty((0, self.pad_to, arr.shape[1]), dtype=np.float32), []

        windows: list[np.ndarray] = []
        spans: list[Tuple[int, int]] = []
        for idx, peak in enumerate(peaks):
            if idx % self.step_beats:
                continue
            start = int(peak) - self.before
            end = start + self.source_len
            seg = self._extract_edge(arr, start, end, self.source_len)
            out = np.pad(
                seg,
                ((self.pad_left, self.pad_right), (0, 0)),
                mode="edge",
            )
            windows.append(out.astype(np.float32))
            spans.append((start, end))

        if not windows:
            return np.empty((0, self.pad_to, arr.shape[1]), dtype=np.float32), []
        return np.stack(windows, axis=0), spans


class RPeakAlignedWindowing(BaseWindower):
    """Cut a preprocessed ECG record into fixed-length windows aligned to R-peaks."""

    def __init__(
        self,
        seq_len: int = 512,
        r_peak_offset: int = 256,
        step_beats: int = 2,
    ):
        """Initialize the window length, R-peak anchor offset, and beat stride.

        Args:
            seq_len: Number of samples in each window (default: 512 at 360Hz).
            r_peak_offset: Target index of the anchor R-peak within each window
                (default: 256, centering the R-peak).
            step_beats: Number of R-peaks to advance between consecutive windows
                (default: 2 to reduce overlap across ~1.42s windows).

        Raises:
            ValueError: If ``seq_len`` or ``step_beats`` is not positive, or if
                ``r_peak_offset`` is outside ``[0, seq_len - 1]``.
        """
        if seq_len <= 0 or step_beats <= 0:
            raise ValueError("seq_len and step_beats must be > 0")
        if not (0 <= r_peak_offset < seq_len):
            raise ValueError("r_peak_offset must be within [0, seq_len - 1]")

        self.seq_len = int(seq_len)
        self.r_peak_offset = int(r_peak_offset)
        self.step_beats = int(step_beats)

    def apply(
        self,
        signals: np.ndarray,
        r_peaks: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into consecutive R-peak-aligned fixed-length windows.

        Args:
            signals: Preprocessed ECG record with shape ``(T, leads)``.
            r_peaks: 1D array of sample indices corresponding to R-peaks.

        Returns:
            A pair ``(windows, spans)`` with stacked ``(N, seq_len, leads)``
            windows and their half-open sample spans. Empty windows are
            returned when no valid R-peak window fits within the record.
        """
        total, leads = signals.shape
        if total < self.seq_len or len(r_peaks) == 0:
            return np.empty((0, self.seq_len, leads), dtype=np.float32), []

        r_peaks = np.sort(np.asarray(r_peaks, dtype=np.int64))

        spans: List[Tuple[int, int]] = []
        for idx in range(0, len(r_peaks), self.step_beats):
            r_pos = int(r_peaks[idx])
            start = r_pos - self.r_peak_offset
            end = start + self.seq_len

            if start >= 0 and end <= total:
                spans.append((start, end))

        if not spans:
            return np.empty((0, self.seq_len, leads), dtype=np.float32), []

        windows = np.stack(
            [signals[start:end] for start, end in spans],
            axis=0,
        ).astype(np.float32)

        return windows, spans
