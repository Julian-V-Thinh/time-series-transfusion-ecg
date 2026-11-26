"""Compatibility import path for the BeatCNN classifier loader.

The implementation lives in :mod:`src.data.loader.ld_clf`; older training
scripts import ``src.data.loader.loader_clf``.

Note (Vietnamese): Giữ đường dẫn import cũ cho script huấn luyện BeatCNN.
"""

from __future__ import annotations

from src.data.loader.ld_clf import (
    BEAT_SYMBOLS,
    MITBIH_RECORDS,
    USELESS_RECORDS,
    BeatAlternativeDataset,
    collate_skip_invalid,
    load_all,
    make_folds,
)

__all__ = [
    "BEAT_SYMBOLS",
    "MITBIH_RECORDS",
    "USELESS_RECORDS",
    "BeatAlternativeDataset",
    "collate_skip_invalid",
    "load_all",
    "make_folds",
]
