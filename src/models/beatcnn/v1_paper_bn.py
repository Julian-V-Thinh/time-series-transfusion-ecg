"""v1 (paper + BatchNorm) module name used by the public BeatCNN registry.

The implementation lives in :mod:`src.models.beatcnn.v1_cnn_bn`; this shim
keeps the documented ``v1_paper_bn`` import path working.

Note (Vietnamese): Giữ tên import v1_paper_bn tương thích với registry.
"""

from __future__ import annotations

from .v1_cnn_bn import ECGBeatCNNBatchNorm

__all__ = ["ECGBeatCNNBatchNorm"]
