"""Clinical-validity metrics for synthetic ECG.

Clinical validity checks whether synthetic signals preserve rhythm and
morphology statistics that clinicians rely on: RR intervals, heart rate, QRS
width and signal amplitude.  The metrics compare distributions rather than
individual waveform samples, so they remain meaningful when synthetic windows
are not paired with real windows.

The R-peak detector and QRS-width estimator in this module are deliberately
lightweight approximations.  They are suitable for evaluation and monitoring,
not for clinical decision-making.

References
----------
Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm.
    *IEEE Transactions on Biomedical Engineering*, 32(3), 230-236.
    https://doi.org/10.1109/TBME.1985.325532
Task Force of the ESC and NASPE (1996). Heart rate variability: Standards of
    measurement, physiological interpretation, and clinical use.
    *Circulation*, 93(5), 1043-1065.
    https://doi.org/10.1161/01.CIR.93.5.1043
Thambawita, V. (2024). *ECGEN-Eval*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.stats import ks_2samp

from .metric import BaseMetric
from .utils import (
    as_3d,
    as_pair,
    clinical_summary,
    detect_r_peaks,
    estimate_qrs_width,
    rr_stats,
)


_CLINICAL_KEYS = (
    "rr_mean_ms",
    "rr_std_ms",
    "rr_rmssd_ms",
    "pnn50_percent",
    "hr_mean_bpm",
    "hr_std_bpm",
    "qrs_width_mean_ms",
    "qrs_width_std_ms",
    "amplitude_std",
    "amplitude_range",
    "n_peaks",
)


def summarize_clinical_distribution(
    data: Any,
    fs: float = 360.0,
    max_samples: int = 100,
) -> dict[str, float]:
    """Summarize clinical statistics over a set of ECG windows.

    Args:
        data: Windows with shape ``(N, T, C)``; only the first channel is
            used for rhythm and morphology analysis.
        fs: Sampling frequency in Hz.
        max_samples: Maximum number of windows processed.

    Returns:
        Dictionary mapping each clinical statistic to its mean across
        windows.  Statistics that cannot be estimated for any window are
        ``nan``.

    Raises:
        ValueError: If ``max_samples`` is not positive.
    """
    arr = as_3d(data)
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    n = min(len(arr), int(max_samples))
    rows = [clinical_summary(arr[i, :, 0], fs=fs) for i in range(n)]
    summary: dict[str, float] = {}
    for key in _CLINICAL_KEYS:
        values = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        summary[key] = float(values.mean()) if values.size else float("nan")
    summary["n_samples"] = float(n)
    return summary


def compare_clinical_distributions(
    real: Any,
    fake: Any,
    fs: float = 360.0,
    max_samples: int = 100,
) -> dict[str, Any]:
    """Compare clinical statistics between real and synthetic windows.

    For every statistic the comparison reports the absolute difference of the
    means and a two-sample Kolmogorov-Smirnov statistic computed over the
    per-window values.

    Args:
        real: Real windows with shape ``(N, T, C)``.
        fake: Synthetic windows with the same ``T`` and ``C``.
        fs: Sampling frequency in Hz.
        max_samples: Maximum number of windows processed from each side.

    Returns:
        Nested dictionary with ``real`` and ``fake`` summaries, ``abs_diff``
        and ``ks_statistic`` entries for every clinical key.

    Raises:
        ValueError: If shapes are incompatible.
    """
    real_arr, fake_arr = as_pair(
        real, fake, max_samples=max_samples, seed=0
    )

    def rows(arr: np.ndarray) -> dict[str, np.ndarray]:
        n = min(len(arr), int(max_samples))
        collected = [clinical_summary(arr[i, :, 0], fs=fs) for i in range(n)]
        return {
            key: np.asarray(
                [row.get(key, np.nan) for row in collected], dtype=np.float64
            )
            for key in _CLINICAL_KEYS
        }

    real_rows = rows(real_arr)
    fake_rows = rows(fake_arr)
    real_summary = summarize_clinical_distribution(real_arr, fs=fs, max_samples=max_samples)
    fake_summary = summarize_clinical_distribution(fake_arr, fs=fs, max_samples=max_samples)

    abs_diff: dict[str, float] = {}
    ks_values: dict[str, float] = {}
    for key in _CLINICAL_KEYS:
        r_values = real_rows[key][np.isfinite(real_rows[key])]
        f_values = fake_rows[key][np.isfinite(fake_rows[key])]
        abs_diff[key] = float(
            abs(real_summary.get(key, np.nan) - fake_summary.get(key, np.nan))
        )
        if r_values.size >= 2 and f_values.size >= 2:
            ks_values[key] = float(ks_2samp(r_values, f_values).statistic)
        else:
            ks_values[key] = float("nan")

    return {
        "real": real_summary,
        "fake": fake_summary,
        "abs_diff": abs_diff,
        "ks_statistic": ks_values,
    }


class ClinicalIntervals(BaseMetric):
    """Rhythm and morphology distribution comparison.

    The metric summarizes RR intervals, heart rate, QRS width and amplitude
    for each real and synthetic window, then reports mean differences and KS
    statistics between the two distributions.

    Args:
        name: Metric key used in reports.
        fs: Sampling frequency in Hz.
        max_samples: Maximum number of windows processed from each side.
        **kwargs: Extra configuration stored on the instance.

    References:
        Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection
        algorithm. https://doi.org/10.1109/TBME.1985.325532
        Task Force of the ESC and NASPE (1996). Heart rate variability.
        https://doi.org/10.1161/01.CIR.93.5.1043
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval
    """

    def __init__(
        self,
        name: str = "clinical_intervals",
        fs: float = 360.0,
        max_samples: int = 100,
        **kwargs: Any,
    ) -> None:
        """Configure the clinical-interval metric.

        Args:
            name: Metric key used in reports.
            fs: Sampling frequency in Hz.
            max_samples: Maximum number of windows processed from each side.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, fs=fs, max_samples=max_samples, **kwargs)
        self.fs = float(fs)
        self.max_samples = int(max_samples)

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        fs: Optional[float] = None,
        max_samples: Optional[int] = None,
    ) -> dict[str, Any]:
        """Compare clinical interval distributions.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            fs: Optional sampling-frequency override.
            max_samples: Optional sample-limit override.

        Returns:
            Output of :func:`compare_clinical_distributions`.

        Raises:
            ValueError: If shapes are incompatible.
        """
        return compare_clinical_distributions(
            real,
            fake,
            fs=self.fs if fs is None else float(fs),
            max_samples=self.max_samples if max_samples is None else int(max_samples),
        )

    def compute_peaks(self, signal: Any) -> np.ndarray:
        """Detect R peaks in one signal using the configured sampling rate.

        Args:
            signal: One-dimensional ECG signal.

        Returns:
            Sorted R-peak sample indices.
        """
        return detect_r_peaks(signal, fs=self.fs)

    def compute_rr(self, peaks: Any) -> dict[str, float]:
        """Compute RR statistics for a peak vector.

        Args:
            peaks: R-peak sample indices.

        Returns:
            RR and heart-rate statistics.
        """
        return rr_stats(peaks, fs=self.fs)

    def compute_qrs_width(self, signal: Any, peaks: Any) -> np.ndarray:
        """Estimate QRS widths for a signal and its R peaks.

        Args:
            signal: One-dimensional ECG signal.
            peaks: R-peak sample indices.

        Returns:
            QRS widths in milliseconds.
        """
        return estimate_qrs_width(signal, peaks, fs=self.fs)
