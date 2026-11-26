"""Factories that turn multi-lead ECG records into training windows."""

from __future__ import annotations

from typing import Any

from src.data.segmentation.windowing.adwin import AdaptiveRRintervalWindowing
from src.data.segmentation.windowing.fiwin import BaseWindower, HardFixedWindowing

__all__ = [
    "BaseWindower",
    "HardFixedWindowing",
    "AdaptiveRRintervalWindowing",
    "build_windower",
]


def build_windower(cfg: Any = None, fs: float = 360.0) -> BaseWindower:
    """Build a windower from a configuration object or mapping.

    Args:
        cfg: Config with ``method``, ``seq_len``, ``stride``, ``min_rr_s`` and
            ``max_rr_s`` attributes or keys.  Missing values use defaults.
        fs: Sampling frequency in Hz.

    Returns:
        A configured windower instance.
    """
    def value(key: str, default: Any) -> Any:
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    method = str(value("method", "hard_fixed"))
    if method in {"hard_fixed", "fixed", "rpeak"}:
        return HardFixedWindowing(
            seq_len=int(value("seq_len", 512)),
            stride=int(value("stride", 512)),
        )
    return AdaptiveRRintervalWindowing(
        fs=fs,
        min_rr_s=float(value("min_rr_s", 0.3)),
        max_rr_s=float(value("max_rr_s", 2.0)),
        max_change=float(value("max_change", 0.10)),
        target_method=str(value("target_method", "median")),
    )
