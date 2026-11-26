# deprecated — moved to src/configs/schema.py
"""Backward-compatible, explicit re-exports of the BeatCNN config schema."""

from __future__ import annotations

from typing import Any

from src.configs import schema as _schema
from src.configs.schema import (
    arch_aliases,
    arch_choices,
    arch_specs,
    arch_specs_to_dict,
    augmentation_settings,
    augmentation_types,
    beatcnn_settings,
    config_types,
    model_defaults,
    resolve_spec,
)

__all__ = [
    "ARCH_ALIASES",
    "ARCH_CHOICES",
    "ARCH_SPECS",
    "ArchSpec",
    "AugmentationConfig",
    "BeatCNNConfig",
    "arch_aliases",
    "arch_choices",
    "arch_specs",
    "arch_specs_to_dict",
    "augmentation_settings",
    "augmentation_types",
    "beatcnn_settings",
    "config_types",
    "resolve_spec",
]


def __getattr__(name: str) -> Any:
    """Forward the lazily published dataclasses and cached config objects."""
    if name in {"BeatCNNConfig", "ArchSpec"}:
        return getattr(_schema, name)
    if name == "AugmentationConfig":
        return getattr(_schema, name)
    if name in {"ARCH_SPECS", "ARCH_ALIASES", "ARCH_CHOICES"}:
        return getattr(_schema, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
