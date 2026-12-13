"""Compatibility shim for the historical ``preprocess`` module name.

The implementation lives in :mod:`src.data.processing.preprocessing`.  Older
scripts and tests import ``src.data.processing.preprocess``; re-export the
public API here so both import paths stay valid.
"""

from __future__ import annotations

from .preprocessing import (
    Normalizer,
    PreprocessConfig,
    RecordNormStats,
    RecordPreprocessResult,
    bandpass_filter,
    denormalize_record,
    filter_metadata,
    normalization_metadata,
    normalize,
    preprocess_record,
    preprocess_record_traced,
)

from .augmentation import (
    negative_bounds,
    alternative_bounds,
    extract_alternative,
)
    

__all__ = [
    "Normalizer",
    "PreprocessConfig",
    "RecordNormStats",
    "RecordPreprocessResult",
    "bandpass_filter",
    "denormalize_record",
    "filter_metadata",
    "normalization_metadata",
    "normalize",
    "preprocess_record",
    "preprocess_record_traced",
    "negative_bounds",
    "alternative_bounds",
    "extract_alternative",
]
