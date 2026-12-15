
from __future__ import annotations
from typing import List, Optional, Sequence, Tuple
from dataclasses import dataclass
import numpy as np

from .base import BaseWindower
from . import register_windower

# [Loại]_[Cơ chế]_[Ràng buộc]

@register_windower("fixed_stride")
class FixedStrideWindowing(BaseWindower):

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
    """Tính toán tham số stride cho FixedStrideWindowing sao cho tổng số cửa sổ
    sinh ra trên toàn bộ dataset khớp với RPeakAlignedFixedWindowing.

    Args:
        records_lengths: Danh sách tổng số mẫu (T) của từng bản ghi.
        records_r_peaks: Danh sách mảng r_peaks tương ứng của từng bản ghi.
        seq_len: Độ dài cửa sổ (mặc định 512).
        step_beats: Bước nhảy số nhịp của phương pháp đối chiếu.
        r_peak_offset: Vị trí neo đỉnh R của phương pháp đối chiếu.

    Returns:
        Giá trị stride nguyên tối ưu cho FixedStrideWindowing.
    """
    target_total_windows = 0
    valid_spans_lengths = []

    for total, r_peaks in zip(records_lengths, records_r_peaks):
        if total < seq_len or len(r_peaks) == 0:
            continue


        r_sorted = np.sort(np.asarray(r_peaks, dtype=np.int64))
        count = 0
        for idx in range(0, len(r_sorted), step_beats):
            start = int(r_sorted[idx]) - r_peak_offset
            if start >= 0 and (start + seq_len) <= total:
                count += 1

        target_total_windows += count
        valid_spans_lengths.append(total - seq_len)

    if target_total_windows == 0 or not valid_spans_lengths:
        return seq_len


    num_records = len(valid_spans_lengths)
    denominator = max(1, target_total_windows - num_records)
    estimated_stride = int(round(sum(valid_spans_lengths) / denominator))

    return max(1, estimated_stride)


@register_windower("single_beat_edge_padded")
class SingleBeatEdgePaddedWindowing(BaseWindower):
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


@register_windower("r_peak_aligned-fixed")
class RPeakAlignedFixedWindowing(BaseWindower):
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


@dataclass
class RPeakAlignedFixedWindowConfig:
    """R-aligned Fixed-512 baseline configuration (B1a raw / B1b single-beat edge-pad)."""

    window_len: int = 512
    r_offset: int = 256
    mode: str = "raw"
    pad_boundary: bool = False

def segment_fixed_window(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    y_binary: Optional[Sequence[int]] = None,
    y_aami: Optional[Sequence[Any]] = None,
    keep_mask: Optional[Sequence[bool]] = None,
    record_id: Optional[Any] = None,
    cfg: Optional[RPeakAlignedFixedWindowConfig] = None,
    adaptive_cfg: Optional[AdaptiveRRConfig] = None,
) -> Dict[str, Any]:
    """
    Segment one already-filtered & normalized 1D ECG recording into R-aligned
    fixed-length windows (default Fixed-512, r_offset=256):
      - `mode="raw"` (Baseline B1a): direct slice `[R_j - r_offset : R_j - r_offset + W]`
        from the continuous signal (naturally captures adjacent-beat bleed for comparison).
      - `mode="single_beat_edge_pad"` (Baseline B1b): takes the clean single-beat Adaptive-RR
        waveform and places its R-peak at `r_offset` inside a `W`-sample canvas, edge-padding
        unused left/right tails (0.0% neighbor bleed, isolates padding-tail effect).
    """
    cfg = cfg or RPeakAlignedFixedWindowConfig()
    if cfg.mode not in ("raw", "single_beat_edge_pad"):
        raise ValueError(f"Unsupported RPeakAlignedFixedWindowConfig.mode: {cfg.mode}")

    sig = np.asarray(signal, dtype=np.float32).reshape(-1)
    n_sig = len(sig)
    peaks = np.asarray(r_peaks, dtype=np.int64).reshape(-1)
    n_peaks = len(peaks)
    W = int(cfg.window_len)
    r_off = int(cfg.r_offset)
    if not (0 < r_off < W):
        raise ValueError(f"r_offset={r_off} must lie strictly inside (0, {W}).")

    if cfg.mode == "single_beat_edge_pad":

        adapt = segment_adaptive_rr(
            signal=sig,
            r_peaks=peaks,
            y_binary=y_binary,
            y_aami=y_aami,
            keep_mask=keep_mask,
            record_id=record_id,
            cfg=adaptive_cfg,
        )
        beats_pad: List[np.ndarray] = []
        pad_fracs: List[float] = []
        for beat, r_loc in zip(adapt["beats"], adapt["r_idx"]):
            L = len(beat)
            canvas = np.empty((W,), dtype=np.float32)

            dst_start = r_off - int(r_loc)
            src_start = 0
            if dst_start < 0:
                src_start = -dst_start
                dst_start = 0
            copy_len = min(L - src_start, W - dst_start)
            dst_end = dst_start + copy_len
            canvas[dst_start:dst_end] = beat[src_start : src_start + copy_len]
            if dst_start > 0:
                canvas[:dst_start] = canvas[dst_start]
            if dst_end < W:
                canvas[dst_end:] = canvas[dst_end - 1]
            beats_pad.append(canvas)
            pad_fracs.append(1.0 - float(copy_len) / float(W))

        n_kept = len(beats_pad)
        stats = {
            "method": f"fixed_{W}_single_beat_edge_pad",
            "record_id": record_id,
            "n_input_rpeaks": int(n_peaks),
            "n_kept": n_kept,
            "n_dropped_boundary": adapt["stats"]["n_dropped_boundary"],
            "n_dropped_too_short": adapt["stats"]["n_dropped_too_short"],
            "neighbor_rpeak_contamination_pct": 0.0,
            "mean_edge_padded_fraction_pct": (
                round(100.0 * float(np.mean(pad_fracs)), 2) if pad_fracs else 0.0
            ),
            "len_min": W if n_kept else 0,
            "len_median": float(W) if n_kept else 0.0,
            "len_max": W if n_kept else 0,
            "r_ratio_mean": round(float(r_off / W), 4) if n_kept else 0.0,
        }
        return {
            "beats": beats_pad,
            "lengths": np.full((n_kept,), W, dtype=np.int32),
            "r_idx": np.full((n_kept,), r_off, dtype=np.int32),
            "r_ratio": np.full((n_kept,), float(r_off / W), dtype=np.float32),
            "source_peak_indices": adapt["source_peak_indices"],
            "y_binary": adapt["y_binary"],
            "y_aami": adapt["y_aami"],
            "record_ids": adapt["record_ids"],
            "stats": stats,
        }


    y_bin_in = np.asarray(y_binary, dtype=np.int64).reshape(-1) if y_binary is not None else None
    y_aami_in = np.asarray(y_aami).reshape(-1) if y_aami is not None else None
    keep_in = np.asarray(keep_mask, dtype=bool).reshape(-1) if keep_mask is not None else None

    beats_out: List[np.ndarray] = []
    starts_out: List[int] = []
    ends_out: List[int] = []
    src_idx_out: List[int] = []
    y_bin_out: List[int] = []
    y_aami_out: List[Any] = []
    rec_out: List[Any] = []

    n_filtered_mask = 0
    n_dropped_boundary = 0
    n_neighbor_contaminated = 0
    neighbor_counts: List[int] = []

    for j in range(n_peaks):
        if keep_in is not None and not bool(keep_in[j]):
            n_filtered_mask += 1
            continue

        r_cur = int(peaks[j])
        start = r_cur - r_off
        end = start + W

        if start < 0 or end > n_sig:
            if not cfg.pad_boundary:
                n_dropped_boundary += 1
                continue
            pad_l = max(0, -start)
            pad_r = max(0, end - n_sig)
            core = sig[max(0, start) : min(n_sig, end)]
            beat = np.pad(core, (pad_l, pad_r), mode="edge").astype(np.float32, copy=False)
        else:
            beat = sig[start:end].copy()

        n_nb = _count_neighbor_r_peaks(peaks, j, max(0, start), min(n_sig, end))
        neighbor_counts.append(n_nb)
        if n_nb > 0:
            n_neighbor_contaminated += 1

        beats_out.append(beat)
        starts_out.append(int(start))
        ends_out.append(int(end))
        src_idx_out.append(int(j))
        if y_bin_in is not None:
            y_bin_out.append(int(y_bin_in[j]))
        if y_aami_in is not None:
            y_aami_out.append(y_aami_in[j])
        if record_id is not None:
            rec_out.append(record_id)

    n_kept = len(beats_out)
    stats = {
        "method": f"fixed_{W}_raw",
        "record_id": record_id,
        "n_input_rpeaks": int(n_peaks),
        "n_kept": n_kept,
        "n_filtered_by_keep_mask": int(n_filtered_mask),
        "n_dropped_boundary": int(n_dropped_boundary),
        "neighbor_rpeak_contamination_pct": (
            round(100.0 * n_neighbor_contaminated / n_kept, 2) if n_kept else 0.0
        ),
        "mean_neighbor_rpeaks_per_window": (
            round(float(np.mean(neighbor_counts)), 3) if neighbor_counts else 0.0
        ),
        "len_min": W if n_kept else 0,
        "len_median": float(W) if n_kept else 0.0,
        "len_max": W if n_kept else 0,
        "r_ratio_mean": round(float(r_off / W), 4) if n_kept else 0.0,
    }

    return {
        "beats": beats_out,
        "lengths": np.full((n_kept,), W, dtype=np.int32),
        "r_idx": np.full((n_kept,), r_off, dtype=np.int32),
        "r_ratio": np.full((n_kept,), float(r_off / W), dtype=np.float32),
        "starts": np.asarray(starts_out, dtype=np.int64),
        "ends": np.asarray(ends_out, dtype=np.int64),
        "source_peak_indices": np.asarray(src_idx_out, dtype=np.int64),
        "y_binary": np.asarray(y_bin_out, dtype=np.int64) if y_bin_in is not None else None,
        "y_aami": np.asarray(y_aami_out) if y_aami_in is not None else None,
        "record_ids": np.asarray(rec_out) if record_id is not None else None,
        "stats": stats,
    }
