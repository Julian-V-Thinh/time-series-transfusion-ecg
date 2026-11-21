"""Configuration values for beat-level data augmentation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AugmentationConfigs:
    """Fixed-size sampling settings used when augmenting beat windows.

    Args:
        length: Number of samples in each generated beat window.
        pos_sample: Number of positive-class samples drawn per source record.
        samples: Total number of samples drawn per source record.

    Example:
        >>> cfg = AugmentationConfigs(length=256, pos_sample=8, samples=16)
        >>> cfg.length
        256
    """

    length: int = 512
    pos_sample: int = 12
    samples: int = 24

