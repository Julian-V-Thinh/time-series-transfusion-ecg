# deprecated — moved to src/configs/schema.py
"""Backward-compatible, explicit re-exports of the MIT-BIH config schema."""

from __future__ import annotations

from typing import Any

from src.configs import schema as _schema
from src.configs.schema import beat_symbols, data_types, mitbih_dataset

__all__ = [
    "BEAT_SYMBOLS",
    "MITBIHDataset",
    "beat_symbols",
    "data_types",
    "mitbih_dataset",
]


def __getattr__(name: str) -> Any:
    """Forward the lazily published dataclass and beat symbols."""
    if name in {"MITBIHDataset", "BEAT_SYMBOLS"}:
        return getattr(_schema, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
