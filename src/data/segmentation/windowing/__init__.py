from __future__ import annotations

from configs.preprocessing import (
    AdaptiveWindowingConfig,
    BaseWindowingConfig,
    FixedWindowingConfig,
)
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
    """Trả về windower tương ứng với ``windowing_cfg``."""
    if isinstance(cfg, FixedWindowingConfig):
        print(
            f"[WINDOWING] method={cfg.method} "
            f"seq_len={cfg.seq_len} stride={cfg.stride}"
        )
        return HardFixedWindowing(seq_len=cfg.seq_len, stride=cfg.stride)


    if isinstance(cfg, AdaptiveWindowingConfig):
        if scorer is None:
            raise ValueError(
                "Adaptive windowing cần `scorer` (BeatCNN/CNNBeatScorer). "
                "Truyền scorer hoặc dùng scripts/run_cf_adaptive.py cho luồng CF."
            )
        segmenter = AdaptiveWindowSegmenter(scorer=scorer, **cfg.segmenter_kwargs())
        print(
            f"[WINDOWING] method=adaptive boundary={cfg.boundary_method} "
            f"checkpoint={cfg.checkpoint or 'none'}"
        )
        return AdaptiveBeatWindower(segmenter, method=cfg.boundary_method)

    raise ValueError(f"Chưa hỗ trợ windowing config: {type(cfg).__name__}")
