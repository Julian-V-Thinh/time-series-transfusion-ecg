"""v2 - ResNet pre-activation + squeeze-excitation + kênh vị trí.

Biến thể tự đề xuất so với paper gốc (v0). Toàn bộ phần đặc trưng của v2
nằm trong file này; phần chung (input/output, checkpoint) ở ``base.py``.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import INPUT_LEN, NUM_CLASSES, BeatNet, _init_weights

__all__ = ["ECGBeatResNet", "_SE", "_PreActRes"]


class _SE(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        mid = max(c // r, 4)
        self.fc1 = nn.Linear(c, mid)
        self.fc2 = nn.Linear(mid, c)

    def forward(self, x):
        s = x.mean(dim=2)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(2)


class _PreActRes(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int, drop: float, se: bool):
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
        y = self.conv1(F.relu(self.bn1(x)))
        y = self.conv2(self.drop(F.relu(self.bn2(y))))
        return self.se(y) + self.skip(x)


class ECGBeatResNet(BeatNet):
    """v2: 1D ResNet pre-activation + SE + kênh vị trí."""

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
        super().__init__(coord=coord)
        channels = tuple(int(c) for c in channels)
        if stem_kernel % 2 == 0 or kernel % 2 == 0:
            raise ValueError("stem_kernel và kernel phải lẻ")
        if INPUT_LEN % (2 ** len(channels)) != 0:
            raise ValueError("INPUT_LEN phải chia hết cho 2^(số stage)")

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
        return self.head(self.post(self.blocks(self.stem(self._prepare(x)))))
