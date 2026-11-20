"""Hợp đồng chung cho mọi phiên bản BeatCNN.

Mọi kiến trúc (xem các file ``v*.py``) đều kế thừa ``BeatNet`` để đảm bảo:

    input : (B, 1, 512) float32 (cũng nhận (B, 512) / (512,))
    output: (B, 2) logits; 0 = NVB, 1 = VB

File này chỉ chứa phần dùng chung; riêng phần kiến trúc nằm ở:
    v0_paper.py    - paper gốc Niroshana et al. (Sci. Rep. 13:11039, 2023)
    v1_paper_bn.py - paper + BatchNorm
    v2_resnet.py   - ResNet pre-activation + SE + positional channel
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

INPUT_LEN = 512
NUM_CLASSES = 2
NVB, VB = 0, 1

__all__ = [
    "INPUT_LEN",
    "NUM_CLASSES",
    "NVB",
    "VB",
    "BeatNet",
    "_BeatNet",
    "_init_weights",
]


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class BeatNet(nn.Module):
    """Lớp cơ sở: chuẩn hoá đầu vào, hợp đồng (B,1,512)->(B,2), tiện ích suy luận."""

    arch: str = "base"
    version: str = "base"

    def __init__(self, coord: bool = False):
        super().__init__()
        self.coord = bool(coord)
        self.in_ch = 2 if self.coord else 1
        self.register_buffer(
            "_ramp",
            torch.linspace(-1.0, 1.0, INPUT_LEN).view(1, 1, INPUT_LEN),
            persistent=False,
        )
        self.config: dict[str, Any] = {}

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3 or x.shape[1] != 1 or x.shape[2] != INPUT_LEN:
            raise ValueError(
                f"expected input (B, 1, {INPUT_LEN}), got {tuple(x.shape)}"
            )
        x = x.float()
        if self.coord:
            ramp = self._ramp.to(dtype=x.dtype, device=x.device).expand(x.shape[0], -1, -1)
            x = torch.cat([x, ramp], dim=1)
        return x

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """P(B)=P(valid beat) cho từng mẫu, shape (B,)."""
        was_training = self.training
        self.eval()
        p = F.softmax(self(x), dim=1)[:, VB]
        self.train(was_training)
        return p

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> dict[str, Any]:
        """Thông số của đúng instance này (dùng để ghi log/so sánh)."""
        return {
            "version": getattr(self, "version", "base"),
            "arch": getattr(self, "arch", "base"),
            "params": dict(self.config),
            "n_params": self.n_params(),
        }


# Backward-compatible alias
_BeatNet = BeatNet
