"""v1 - Paper của Niroshana kèm BatchNorm.

Biến thể này giữ nguyên 5 lớp conv/pool của v0 nhưng chèn BatchNorm1d sau
mỗi Conv1d. Nằm ở file riêng để dễ bật/tắt khi so sánh (xem ARCH_SPECS).
"""

from __future__ import annotations

from typing import Sequence

from .v0_paper import ECGBeatCNN

__all__ = ["ECGBeatCNNBatchNorm"]


class ECGBeatCNNBatchNorm(ECGBeatCNN):
    """v1: v0 + BatchNorm1d sau mỗi conv."""

    arch = "paper_bn"
    version = "v1"

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128, 128),
        kernels: Sequence[int] = (49, 25, 15, 9, 9),
        dropout: float = 0.5,
        coord: bool = False,
    ):
        super().__init__(
            channels=channels,
            kernels=kernels,
            dropout=dropout,
            batch_norm=True,
            coord=coord,
        )
        self.arch = "paper_bn"
        self.version = "v1"
