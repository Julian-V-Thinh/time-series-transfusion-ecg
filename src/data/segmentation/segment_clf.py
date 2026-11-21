"""Compatibility wrapper for segment normalization used by BeatCNN/CF (f^a)."""

from __future__ import annotations

from src.data.preprocessing.augmentation import M, prepare_segment

__all__ = ["M", "prepare_segment"]
