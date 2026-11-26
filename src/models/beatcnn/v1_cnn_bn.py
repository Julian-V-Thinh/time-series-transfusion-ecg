"""v1 - Niroshana's paper architecture with BatchNorm.

This variant keeps the five conv/pool layers of v0 but inserts BatchNorm1d
after each Conv1d. It lives in a separate file so it can be toggled easily
when comparing architectures (see ARCH_SPECS).

Note (Vietnamese): Biến thể này giữ nguyên v0 và chèn BatchNorm sau mỗi conv.
"""

from __future__ import annotations

from typing import Sequence

from .v0_paper import ECGBeatCNN

__all__ = ["ECGBeatCNNBatchNorm"]


class ECGBeatCNNBatchNorm(ECGBeatCNN):
    """v0 architecture with BatchNorm1d after every convolution.

    Args:
        channels: Output channels of the five convolutional stages.
        kernels: Kernel widths of the five convolutional stages; must be odd.
        dropout: Dropout probability applied before the classification head.
        coord: Whether to append a positional ramp channel to the input.
    """

    arch = "paper_bn"
    version = "v1"

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128, 128),
        kernels: Sequence[int] = (49, 25, 15, 9, 9),
        dropout: float = 0.5,
        coord: bool = False,
    ):
        """Construct a ECGBeatCNNBatchNorm instance.

        Args:
            channels: Output channels of the five convolutional stages.
            kernels: Kernel widths of the five convolutional stages; must be odd.
            dropout: Dropout probability applied before the classification head.
            coord: Whether to append a positional ramp channel to the input.
        """
        super().__init__(
            channels=channels,
            kernels=kernels,
            dropout=dropout,
            batch_norm=True,
            coord=coord,
        )
        self.arch = "paper_bn"
        self.version = "v1"
