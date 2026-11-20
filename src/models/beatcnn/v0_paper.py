"""v0 - BeatCNN của paper gốc.

Reference: Niroshana et al., Sci. Rep. 13:11039, 2023.

Kiến trúc: 5 x (Conv1d -> ReLU -> MaxPool) -> Flatten -> Dropout -> Linear(2).
Đây là baseline; các biến thể nằm ở v1_paper_bn.py và v2_resnet.py.
"""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn

from .base import INPUT_LEN, NUM_CLASSES, BeatNet, _init_weights

__all__ = ["ECGBeatCNN"]


class ECGBeatCNN(BeatNet):
    """v0: CNN 5 lớp conv/pool theo paper (không BatchNorm)."""

    arch = "paper"
    version = "v0"

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64, 128, 128),
        kernels: Sequence[int] = (49, 25, 15, 9, 9),
        dropout: float = 0.5,
        # Tham số này chỉ để đọc checkpoint cũ: v1 có file/class riêng.
        batch_norm: bool = False,
        coord: bool = False,
    ):
        super().__init__(coord=coord)
        channels = tuple(int(c) for c in channels)
        kernels = tuple(int(k) for k in kernels)
        if len(channels) != len(kernels) or len(channels) != 5:
            raise ValueError("bài báo: đúng 5 lớp conv/pool")
        if any(k % 2 == 0 for k in kernels):
            raise ValueError("kernel lẻ để padding 'same' giữ đúng độ dài")
        if INPUT_LEN % (2 ** len(channels)) != 0:
            raise ValueError("INPUT_LEN phải chia hết cho 2^(số lớp pool)")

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
        return self.head(self.features(self._prepare(x)))
