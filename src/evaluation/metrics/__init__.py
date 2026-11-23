"""Public metric and plotting helpers for generative ECG evaluation."""

from __future__ import annotations

from .clinical_validity import compute_hrv_metrics, compute_morphology_metrics, hrv_comparison
from .diversity_coverage import (
    compute_coverage,
    compute_pairwise_dist,
    compute_shannon_entropy_diff,
    compute_spectral_entropy_diff,
    discriminative_score,
)
from .context_fid import ContextFID, DEFAULT_CONTEXT_FID_PATH
from .fidelity import compute_context_fid, compute_ftd, compute_mmd
from .mathematic_statistic import compute_ks_test_score
from .visualization import plot_fft_spectrum, plot_pca_tsne, plot_sample_traces

__all__ = [
    "ContextFID",
    "DEFAULT_CONTEXT_FID_PATH",
    "compute_context_fid",
    "compute_coverage",
    "compute_ftd",
    "compute_hrv_metrics",
    "compute_ks_test_score",
    "compute_mmd",
    "compute_morphology_metrics",
    "compute_pairwise_dist",
    "compute_shannon_entropy_diff",
    "compute_spectral_entropy_diff",
    "discriminative_score",
    "hrv_comparison",
    "plot_fft_spectrum",
    "plot_pca_tsne",
    "plot_sample_traces",
]
