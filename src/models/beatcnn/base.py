"""Shared contract for all BeatCNN versions.

Every architecture (see the ``v*.py`` files) derives from :class:`BeatNet` to
guarantee:

    input : (B, 1, 512) float32 (also accepts (B, 512) and (512,))
    output: (B, 2) logits; 0 = NVB, 1 = VB

This file holds only the shared plumbing; architectures live in:
    v0_paper.py    - original paper by Niroshana et al. (Sci. Rep. 13:11039, 2023)
    v1_paper_bn.py - paper plus BatchNorm
    v2_resnet.py   - pre-activation ResNet with SE and positional channel

Note (Vietnamese): Phần chung (input/output, checkpoint) nằm ở file này.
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
    """Initialise Conv1d and Linear layers with Kaiming normal weights.

    Args:
        m: Module to inspect; other module types are left untouched.
    """
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class BeatNet(nn.Module):
    """Base class that normalises inputs and defines the BeatCNN I/O contract.

    Attributes:
        arch: Architecture name recorded in checkpoints and reports.
        version: Version identifier recorded in checkpoints and reports.

    Args:
        coord: Whether to append a positional ramp channel to the input.

    Note (Vietnamese): Lớp cơ sở chuẩn hoá đầu vào về (B, 1, 512).
    """

    arch: str = "base"
    version: str = "base"

    def __init__(self, coord: bool = False):
        """Construct a BeatNet instance.

        Args:
            coord: Whether to append a positional ramp channel to the input.

            Note (Vietnamese): Lớp cơ sở chuẩn hoá đầu vào về (B, 1, 512).
        """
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
        """Reshape and validate an input beat before passing it to the network.

        Args:
            x: Input with shape ``(512,)``, ``(B, 512)``, or ``(B, 1, 512)``.

        Returns:
            Float tensor with shape ``(B, 1, 512)``, or ``(B, 2, 512)`` when
            ``coord`` is enabled.

        Raises:
            ValueError: If the input shape does not match a supported form.
        """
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
        """Return P(VB) for each beat with dropout temporarily disabled.

        Args:
            x: Input accepted by :meth:`_prepare`.

        Returns:
            Tensor with shape ``(B,)`` containing the valid-beat probability.
        """
        was_training = self.training
        self.eval()
        p = F.softmax(self(x), dim=1)[:, VB]
        self.train(was_training)
        return p

    def n_params(self) -> int:
        """Return the total number of model parameters."""
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> dict[str, Any]:
        """Return a serialisable summary of this instance for logs and reports.

        Returns:
            Dictionary with version, arch, config, and parameter count.
        """
        return {
            "version": getattr(self, "version", "base"),
            "arch": getattr(self, "arch", "base"),
            "params": dict(self.config),
            "n_params": self.n_params(),
        }


# Backward-compatible alias
_BeatNet = BeatNet
