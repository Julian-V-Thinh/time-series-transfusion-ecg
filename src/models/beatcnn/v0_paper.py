"""v0 - BeatCNN from the original paper.

Reference: Niroshana et al., Sci. Rep. 13:11039, 2023.

Architecture: 5 x (Conv1d -> ReLU -> MaxPool) -> Flatten -> Dropout -> Linear(2).
This is the baseline; variants live in v1_paper_bn.py and v2_resnet.py.

Note (Vietnamese): Đây là baseline; biến thể nằm ở v1_paper_bn.py và v2_resnet.py.
"""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn

from .base import INPUT_LEN, NUM_CLASSES, BeatNet, _init_weights

__all__ = ["ECGBeatCNN"]


class ECGBeatCNN(BeatNet):
    """Five-layer conv/pool CNN from the paper, without BatchNorm by default.

    Args:
        channels: Output channels of the five convolutional stages.
        kernels: Kernel widths of the five convolutional stages; must be odd.
        dropout: Dropout probability applied before the classification head.
        batch_norm: Insert BatchNorm1d after each convolution. This flag exists
            only for reading legacy checkpoints; v1 uses its own class.
        coord: Whether to append a positional ramp channel to the input.
    """

    arch = "paper"
    version = "v0"

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128, 128),
        kernels: Sequence[int] = (49, 25, 15, 9, 9),
        dropout: float = 0.5,
        # Kept only for reading old checkpoints; v1 has its own file and class.
        batch_norm: bool = False,
        coord: bool = False,
    ):
        """Construct a ECGBeatCNN instance.

        Args:
            channels: Output channels of the five convolutional stages.
            kernels: Kernel widths of the five convolutional stages; must be odd.
            dropout: Dropout probability applied before the classification head.
            batch_norm: Insert BatchNorm1d after each convolution. This flag exists
            only for reading legacy checkpoints; v1 uses its own class.
            coord: Whether to append a positional ramp channel to the input.
        """
        super().__init__(coord=coord)
        channels = tuple(int(c) for c in channels)
        kernels = tuple(int(k) for k in kernels)
        if len(channels) != len(kernels) or len(channels) != 5:
            raise ValueError("the paper uses exactly five conv/pool layers")
        if any(k % 2 == 0 for k in kernels):
            raise ValueError("kernels must be odd so 'same' padding preserves the length")
        if INPUT_LEN % (2 ** len(channels)) != 0:
            raise ValueError("INPUT_LEN must be divisible by 2 ** (number of pooling layers)")

        self.arch = "paper_bn" if batch_norm else "paper"
        self.version = "v1" if batch_norm else "v0"
        self.config = {
            "channels": list(channels),
            "kernels": list(kernels),
            "dropout": float(dropout),
            "batch_norm": bool(batch_norm),
            "coord": bool(coord),
        }

        layers: list[nn.Module] = []
        cin = self.in_ch
        for c, k in zip(channels, kernels):
            layers.append(nn.Conv1d(cin, c, k, padding=k // 2, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm1d(c))
            layers.extend([nn.ReLU(inplace=True), nn.MaxPool1d(2)])
            cin = c
        self.features = nn.Sequential(*layers)

        t = INPUT_LEN // (2 ** len(channels))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(cin * t, NUM_CLASSES),
        )
        self.apply(_init_weights)

    def forward(self, x):
        """Classify a batch of beats as NVB or VB.

        Args:
            x: Input with shape ``(512,)``, ``(B, 512)``, or ``(B, 1, 512)``.

        Returns:
            Logits with shape ``(B, 2)``.
        """
        return self.head(self.features(self._prepare(x)))
