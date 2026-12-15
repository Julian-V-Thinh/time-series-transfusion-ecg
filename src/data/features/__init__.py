"""Beat-level ECG feature extraction, labeling, and R-peak detection modules."""

from .beat_labels import filter_beat_annotations, load_atr_annotations, nearest_annotation_label
from .beat_morphology import detect_single_beat_rpeak, estimate_beat_qrs_ms, rr_summary
from .rpeak_detector import HamiltonTompkinsConfig, HamiltonTompkinsDetector
from .rpeak_ops import (
    DEFAULT_REFINE_HALF,
    refine_rpeaks_argmax_median,
    rr_context,
    sanitize_rpeaks,
)
from .rpeak_sources import (
    PROVENANCE,
    AnnRPeakSource,
    CNNRPeakSource,
    DetectorRPeakSource,
    RPeakResult,
    RPeakSource,
    RPeakStrategy,
    build_rpeak_source,
)

__all__ = [
    "load_atr_annotations",
    "filter_beat_annotations",
    "nearest_annotation_label",
    "detect_single_beat_rpeak",
    "estimate_beat_qrs_ms",
    "rr_summary",
    "HamiltonTompkinsConfig",
    "HamiltonTompkinsDetector",
    "DEFAULT_REFINE_HALF",
    "refine_rpeaks_argmax_median",
    "sanitize_rpeaks",
    "rr_context",
    "RPeakStrategy",
    "PROVENANCE",
    "RPeakResult",
    "RPeakSource",
    "AnnRPeakSource",
    "DetectorRPeakSource",
    "CNNRPeakSource",
    "build_rpeak_source",
]



