# """Public metric registry for synthetic ECG evaluation.
#
# Importing this module is intentionally lightweight: metric implementations
# import PyTorch, scikit-learn or optional packages lazily inside the methods
# that need them.
#
# Example:
#     >>> from src.evaluation.metrics import MMD, SpectralEntropy
#     >>> mmd = MMD()
#     >>> score = mmd.compute(real_windows, fake_windows)
#
# References
# ----------
# Thambawita, V. (2024). *ECGEN-Eval: Evaluation metrics and interactive
#     reports for synthetic ECG quality assessment*.
#     https://github.com/vlbthambawita/ECGEN-Eval
# """
#
# from __future__ import annotations
#
# # from .clinical import ClinicalIntervals
# # from .diversity import (
# #     DensityCoverage,
# #     DiscriminativeScore,
# #     ShannonEntropy,
# #     SpectralEntropy,
# # )
# from .downstream import (
#     TRTS,
#     TSTR,
#     classification_metrics,
# )
# from .fidelity import (
#     ACF,
#     DTW,
#     FED,
#     FFTMAE,
#     # MMD,
#     PSD,
#     RMSE,
#     ContextFID,
#     PearsonCorrelation,
#     PrecisionRecall,
# )
# from .mathematical_primitives import KSTest
# from .base import BaseMetric
# # from .utils import (
# #     acf_statistic,
# #     as_3d,
# #     as_labels,
# #     as_pair,
# #     as_pair_with_indices,
# #     frechet_distance,
# #     ks_statistic,
# #     multi_scale_mmd,
# # )
#
# __all__ = [
#     "ACF",
#     "BaseMetric",
#     "ClinicalIntervals",
#     "ContextFID",
#     "DTW",
#     "DensityCoverage",
#     "DiscriminativeScore",
#     "FED",
#     "FFTMAE",
#     "KSTest",
#     "MMD",
#     "PSD",
#     "PearsonCorrelation",
#     "PrecisionRecall",
#     "RMSE",
#     "ShannonEntropy",
#     "SpectralEntropy",
#     "TSTR",
#     "TRTS",
#     "acf_statistic",
#     "as_3d",
#     "as_labels",
#     "as_pair",
#     "as_pair_with_indices",
#     "classification_metrics",
#     "frechet_distance",
#     "ks_statistic",
#     "multi_scale_mmd",
# ]
