"""Factories that turn multi-lead ECG records into training windows."""

from __future__ import annotations

from configs.preprocessing import (
    AdaptiveWindowingConfig,
    BaseWindowingConfig,
    FixedWindowingConfig,
)
from src.utils.logging_utils import log

from .adwin import AdaptiveBeatWindower, AdaptiveWindowSegmenter
from .adwin_rr import (
    AdaptiveRRIntervalSegmenter,
    AdaptiveRRWindower,
    RRDetection,
    RRSegmentationResult,
    legacy_rpeak_bounds,
)
from .fiwin import BaseWindower, FixedRpeakWindowing, FixedWindower, HardFixedWindowing
from .rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector

__all__ = [
    "BaseWindower",
    "FixedWindower",
    "FixedRpeakWindowing",
    "HardFixedWindowing",
    "AdaptiveWindowSegmenter",
    "AdaptiveBeatWindower",
    "AdaptiveRRIntervalSegmenter",
    "AdaptiveRRWindower",
    "HamiltonTompkinsConfig",
    "HamiltonTompkinsDetector",
    "RRDetection",
    "RRSegmentationResult",
    "legacy_rpeak_bounds",
    "windowing",
]


def windowing(cfg: BaseWindowingConfig, *, scorer=None) -> BaseWindower:
    """Create the windower that matches the given configuration.

    Args:
        cfg: Fixed or adaptive windowing configuration.
        scorer: Beat-probability scorer required by adaptive windowing.

    Returns:
        A windower instance ready to cut records into windows.

    Raises:
        ValueError: If the config type is unsupported, or adaptive windowing
            is requested without a scorer.
    """
    if isinstance(cfg, FixedWindowingConfig):
        log(
            "windowing",
            f"method={cfg.method}, seq_len={cfg.seq_len}, stride={cfg.stride}",
        )
        return HardFixedWindowing(seq_len=cfg.seq_len, stride=cfg.stride)

    if isinstance(cfg, AdaptiveWindowingConfig):
        if scorer is None:
            raise ValueError(
                "Adaptive windowing requires a `scorer` (BeatCNN/CNNBeatScorer). "
                "Provide a scorer or use scripts/run_cf_adaptive.py for the CF pipeline."
            )
        segmenter = AdaptiveWindowSegmenter(scorer=scorer, **cfg.segmenter_kwargs())
        log(
            "windowing",
            f"method=adaptive, boundary={cfg.boundary_method}, "
            f"checkpoint={cfg.checkpoint or 'none'}",
        )
        return AdaptiveBeatWindower(segmenter, method=cfg.boundary_method)

    raise ValueError(f"Unsupported windowing config: {type(cfg).__name__}")
