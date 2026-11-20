"""Cầu nối giữa CNN (src/models/beatcnn/) và thuật toán windowing."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

__all__ = ["CNNBeatScorer", "build_beat_scorer"]


class CNNBeatScorer:
    """f^p(): xác suất đoạn x (M,) là nhịp hợp lệ P(B) (lớp 1 = VB)."""

    def __init__(self, model: torch.nn.Module, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32)
        # Đoạn hằng (min-max suy biến) không chứa nhịp
        if float(x.max() - x.min()) < 1e-6:
            return 0.0
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(1, 1, -1).to(
            self.device
        )
        return float(torch.softmax(self.model(t), dim=1)[0, 1])

    @classmethod
    def from_checkpoint(cls, path: str | Path, device=None):
        from src.models.beatcnn import load_checkpoint

        return cls(load_checkpoint(path, map_location="cpu"), device)


def build_beat_scorer(
    checkpoint: Optional[str | Path] = None,
    arch: str = "paper",
    device=None,
) -> CNNBeatScorer:
    """Tạo f^p() cho adaptive windowing từ checkpoint BeatCNN.

    `checkpoint=None` chỉ dùng cho smoke test (random-init); pipeline thật
    luôn truyền `AdaptiveWindowingConfig.checkpoint`.
    """
    from src.models.beatcnn import build_model, load_checkpoint

    if checkpoint:
        model = load_checkpoint(checkpoint, map_location="cpu")
    else:
        model = build_model(arch)
    return CNNBeatScorer(model, device=device)
