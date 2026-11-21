"""v2 - Pre-activation ResNet with squeeze-excitation and a positional channel.

This is the proposed variant relative to the original paper (v0). The whole
feature extractor for v2 lives in this file; shared input/output and checkpoint
plumbing lives in ``base.py``.

Note (Vietnamese): Biến thể tự đề xuất so với paper gốc; phần chung ở base.py.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import INPUT_LEN, NUM_CLASSES, BeatNet, _init_weights

__all__ = ["ECGBeatResNet", "_SE", "_PreActRes"]


class _SE(nn.Module):
    """Squeeze-and-excitation block that rescales channels by learned gates.

    Args:
        c: Number of input and output channels.
        r: Reduction ratio for the gate's hidden layer.
    """

    def __init__(self, c: int, r: int = 8):
        """Construct a _SE instance.

        Args:
            c: Number of input and output channels.
            r: Reduction ratio for the gate's hidden layer.
        """
        super().__init__()
        mid = max(c // r, 4)
        self.fc1 = nn.Linear(c, mid)
        self.fc2 = nn.Linear(mid, c)

    def forward(self, x):
        """Gate input channels using global-average-pooled statistics.

        Args:
            x: Tensor with shape ``(B, C, L)``.

        Returns:
            Tensor with the same shape as ``x``.
        """
        s = x.mean(dim=2)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(2)


class _PreActRes(nn.Module):
    """Pre-activation residual block with optional squeeze-excitation.

    Args:
        cin: Number of input channels.
        cout: Number of output channels.
        k: Convolution kernel width; must be odd for symmetric padding.
        stride: Stride of the first convolution; values above one downsample.
        drop: Dropout probability between the two convolutions.
        se: Whether to apply squeeze-excitation to the residual branch.
    """

    def __init__(self, cin: int, cout: int, k: int, stride: int, drop: float, se: bool):
        """Construct a _PreActRes instance.

        Args:
            cin: Number of input channels.
            cout: Number of output channels.
            k: Convolution kernel width; must be odd for symmetric padding.
            stride: Stride of the first convolution; values above one downsample.
            drop: Dropout probability between the two convolutions.
            se: Whether to apply squeeze-excitation to the residual branch.
        """
        super().__init__()
        self.bn1 = nn.BatchNorm1d(cin)
        self.bn2 = nn.BatchNorm1d(cout)
        self.conv1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.conv2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.drop = nn.Dropout(float(drop))
        self.se = _SE(cout) if se else nn.Identity()

        skip: list[nn.Module] = []
        if stride > 1:
            skip.append(nn.MaxPool1d(stride))
        if cin != cout:
            skip.append(nn.Conv1d(cin, cout, 1, bias=False))
        self.skip = nn.Sequential(*skip) if skip else nn.Identity()

    def forward(self, x):
        """Apply the residual block to an input tensor.

        Args:
            x: Tensor with shape ``(B, cin, L)``.

        Returns:
            Tensor with shape ``(B, cout, L')``, where ``L'`` is reduced by
            ``stride`` when the block downsamples.
        """
        y = self.conv1(F.relu(self.bn1(x)))
        y = self.conv2(self.drop(F.relu(self.bn2(y))))
        return self.se(y) + self.skip(x)


class ECGBeatResNet(BeatNet):
    """Pre-activation 1D ResNet with SE blocks and a positional channel.

    Args:
        channels: Output channels of the five residual stages.
        stem_kernel: Kernel width of the initial convolution; must be odd.
        kernel: Kernel width inside residual blocks; must be odd.
        block_dropout: Dropout probability inside residual blocks.
        head_dropout: Dropout probability before the classification head.
        se: Whether to enable squeeze-excitation in residual blocks.
        coord: Whether to append a positional ramp channel to the input.
    """

    arch = "resnet"
    version = "v2"

    def __init__(
        self,
        channels: Sequence[int] = (32, 48, 64, 96, 128),
        stem_kernel: int = 15,
        kernel: int = 9,
        block_dropout: float = 0.1,
        head_dropout: float = 0.5,
        se: bool = True,
        coord: bool = True,
    ):
        """Construct a ECGBeatResNet instance.

        Args:
            channels: Output channels of the five residual stages.
            stem_kernel: Kernel width of the initial convolution; must be odd.
            kernel: Kernel width inside residual blocks; must be odd.
            block_dropout: Dropout probability inside residual blocks.
            head_dropout: Dropout probability before the classification head.
            se: Whether to enable squeeze-excitation in residual blocks.
            coord: Whether to append a positional ramp channel to the input.
        """
        super().__init__(coord=coord)
        channels = tuple(int(c) for c in channels)
        if stem_kernel % 2 == 0 or kernel % 2 == 0:
            raise ValueError("stem_kernel and kernel must be odd")
        if INPUT_LEN % (2 ** len(channels)) != 0:
            raise ValueError("INPUT_LEN must be divisible by 2 ** (number of stages)")

        self.config = {
            "channels": list(channels),
            "stem_kernel": int(stem_kernel),
            "kernel": int(kernel),
            "block_dropout": float(block_dropout),
            "head_dropout": float(head_dropout),
            "se": bool(se),
            "coord": bool(coord),
        }

        c0 = channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(self.in_ch, c0, stem_kernel, padding=stem_kernel // 2, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )

        blocks: list[nn.Module] = []
        cin = c0
        for c in channels:
            blocks.append(_PreActRes(cin, c, kernel, 2, block_dropout, se))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.post = nn.Sequential(nn.BatchNorm1d(cin), nn.ReLU(inplace=True))

        t = INPUT_LEN // (2 ** len(channels))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(head_dropout)),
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
        return self.head(self.post(self.blocks(self.stem(self._prepare(x)))))
