"""v0 architecture module name used by the public BeatCNN registry.

The implementation lives in :mod:`src.models.beatcnn.v0_cnn`; this shim keeps
the documented ``v0_paper`` import path working.

Note (Vietnamese): Giữ tên import v0_paper tương thích với registry.
"""

from __future__ import annotations

from .v0_cnn import ECGBeatCNN

__all__ = ["ECGBeatCNN"]
