"""Bridge between the BeatCNN models and the adaptive windowing algorithm."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

__all__ = ["CNNBeatScorer", "build_beat_scorer"]


class CNNBeatScorer:
    """Score a candidate beat window with the ``f^p`` CNN probability.

    The returned value is the model's probability for class 1 (a valid beat).
    """

    def __init__(self, model: torch.nn.Module, device=None):
        """Move the model to the target device and switch it to evaluation mode.

        Args:
            model: Trained BeatCNN module producing two class logits.
            device: Torch device override; auto-detected when omitted.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> float:
        """Return the valid-beat probability of a one-dimensional signal segment.

        Constant segments (degenerate min-max range) are assigned zero without
        invoking the model.

        Args:
            x: One-dimensional beat window of samples.

        Returns:
            Probability in ``[0, 1]`` that the window contains a valid beat.
        """
        x = np.asarray(x, dtype=np.float32)
        # Constant segments (degenerate min-max range) contain no beat.
        if float(x.max() - x.min()) < 1e-6:
            return 0.0
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(1, 1, -1).to(
            self.device
        )
        return float(torch.softmax(self.model(t), dim=1)[0, 1])

    @classmethod
    def from_checkpoint(cls, path: str | Path, device=None):
        """Build a scorer from saved BeatCNN weights.

        Args:
            path: Path to the checkpoint file.
            device: Torch device override; auto-detected when omitted.

        Returns:
            A scorer holding the restored model in evaluation mode.
        """
        from src.models.beatcnn import load_checkpoint

        return cls(load_checkpoint(path, map_location="cpu"), device)


def build_beat_scorer(
    checkpoint: Optional[str | Path] = None,
    arch: str = "paper",
    device=None,
) -> CNNBeatScorer:
    """Build the ``f^p`` scorer used by adaptive windowing.

    A missing checkpoint is only intended for smoke tests with randomly
    initialized weights; real pipelines pass
    ``AdaptiveWindowingConfig.checkpoint``.

    Args:
        checkpoint: Optional path to trained BeatCNN weights.
        arch: Architecture key used when ``checkpoint`` is not supplied.
        device: Torch device override; auto-detected when omitted.

    Returns:
        A scorer ready to evaluate candidate beat windows.
    """
    from src.models.beatcnn import build_model, load_checkpoint

    if checkpoint:
        model = load_checkpoint(checkpoint, map_location="cpu")
    else:
        model = build_model(arch)
    return CNNBeatScorer(model, device=device)
