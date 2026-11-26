"""Compatibility package for :mod:`src.evaluation.metrics.utils`.

The implementation lives in :mod:`src.evaluation.metrics.utils.utils`; this
module re-exports its public and private helpers so existing imports such as
``from src.evaluation.metrics.utils import _as_3d`` keep working.

Note (Vietnamese): Giữ đường dẫn import cũ cho các metric đánh giá.
"""

from .utils import *  # noqa: F401,F403
from .utils import (
    _SklearnDiscriminativeModel,
    _align_xy,
    _as_3d,
    _as_cfg,
    _as_labels,
    _as_tsgm_dataset,
    _concat_datasets,
    _extract_xy,
    _flatten_ts,
    _labels_to_tsgm_dataset,
    _load_tsgm,
    _normalize_metric,
    _positive_scores,
    _specificity_macro,
    _split_real_if_needed,
    prepare_and_subsample,
)

__all__ = [name for name in dir() if not name.startswith(".")]
