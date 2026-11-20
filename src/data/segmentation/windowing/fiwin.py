from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from configs.data import MITBIHDataset

_DEFAULT_FS = float(MITBIHDataset().fs)


class BaseWindower:
    """Giao diện chung: (T, leads) -> (N, seq_len, leads) + spans."""

    def apply(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        raise NotImplementedError


class FixedWindower(BaseWindower):
    """Windower có cùng độ dài đầu ra cho mọi segment."""

    seq_len: int


class HardFixedWindowing(FixedWindower):
    """Cắt đều từ đầu đến cuối với stride cố định."""

    def __init__(self, seq_len: int, stride: int):
        if seq_len <= 0 or stride <= 0:
            raise ValueError("seq_len và stride phải > 0")
        self.seq_len = int(seq_len)
        self.stride = int(stride)

    def apply(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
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
    """Cắt cửa sổ cố định quanh R-peak.

    Quy ước (khoảng nửa mở ``[start, end)``, giống ``HardFixedWindowing``)::

        start = r - left
        end   = r + right            # = start + seq_len
        seq_len = left + right

    Với ``left=197, right=186`` thì ``seq_len=383``. Nếu R ở mẫu ``r=1000``
    ta lấy ``[803, 1186)``: có 197 mẫu trước R, R nằm ở local index 197,
    và 186 mẫu tính từ R trở đi (kể cả R).

    R-peak có thể được truyền thẳng (từ annotation) qua ``rpeaks`` hoặc qua
    ``apply(..., rpeaks=...)``. Nếu không có, đỉnh R được phát hiện trên
    lead 0 bằng ``neurokit2.ecg_peaks``.

    Các nhịp quá gần biên (``start < 0`` hoặc ``end > T``) bị bỏ qua để mọi
    cửa sổ đều có đúng ``seq_len`` mẫu.
    """

    def __init__(
        self,
        left: int,
        right: int,
        *,
        fs: float = _DEFAULT_FS,
        rpeaks: Optional[Sequence[int]] = None,
    ):
        if left <= 0 or right <= 0:
            raise ValueError("left và right phải > 0")
        self.left = int(left)
        self.right = int(right)
        self.seq_len = self.left + self.right
        self.fs = float(fs)
        self.rpeaks = self._normalize_rpeaks(rpeaks)

    @staticmethod
    def _normalize_rpeaks(
        rpeaks: Optional[Sequence[int]],
    ) -> Optional[np.ndarray]:
        if rpeaks is None:
            return None
        peaks = np.asarray(rpeaks, dtype=np.float64).reshape(-1)
        return np.unique(np.rint(peaks).astype(np.int64))

    @staticmethod
    def _detect_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
        try:
            import neurokit2 as nk
        except ImportError as exc:
            raise ImportError(
                "FixedRpeakWindowing cần neurokit2 để phát hiện R-peak; "
                "hoặc truyền `rpeaks=` từ annotation."
            ) from exc

        _, info = nk.ecg_peaks(ecg, sampling_rate=fs)
        return np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64).reshape(-1)

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals cần (T, leads), nhận {arr.shape}")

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
