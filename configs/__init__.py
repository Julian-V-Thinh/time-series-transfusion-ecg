# deprecated — moved to src/configs/loader.py
"""Backward-compatible, explicit re-exports of the shared config loader."""

from __future__ import annotations

from src.configs.loader import (
    ROOT,
    MITBIH_SPLITS,
    ConfigNode,
    get_mitbih_records,
    get_mitbih_records_smoke_test,
    load_config,
    normalize_config,
    save_config,
    update_config,
)

__all__ = [
    "ConfigNode",
    "MITBIH_SPLITS",
    "ROOT",
    "get_mitbih_records",
    "get_mitbih_records_smoke_test",
    "load_config",
    "normalize_config",
    "save_config",
    "update_config",
]
