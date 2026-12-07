"""Mathematical distance primitives used by the ECG evaluation suite.

The module implements the Kolmogorov-Smirnov two-sample test and re-exports
the squared Fréchet distance used by Context-FID.  Both are kept in a small,
dependency-light module so they can be tested independently of the larger
metric classes.

References
----------
Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
    multivariate normal distributions. *Journal of Multivariate Analysis*,
    12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X
Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit.
    *Journal of the American Statistical Association*, 46(253), 68-78.
    https://doi.org/10.1080/01621459.1951.10500769
Schneider, K., et al. *syntheval*: Synthetic data evaluation.
    https://github.com/schneiderkamplab/syntheval
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .metric import BaseMetric
from .utils import as_3d, frechet_distance, ks_statistic


class KSTest(BaseMetric):
    """Two-sample Kolmogorov-Smirnov test across waveform coordinates.

    A separate test is performed for every timestamp/channel coordinate and
    the statistics are averaged.  Averaging keeps the metric sensitive to
    local marginal shifts while remaining cheap enough for validation runs.

    Args:
        name: Metric key used in reports.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        significance: P-value threshold used to report the fraction of
            coordinates that reject the null hypothesis.
        **kwargs: Extra configuration stored on the instance.

    References:
        Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of
        fit. https://doi.org/10.1080/01621459.1951.10500769
        Schneider, K., et al. *syntheval*.
        https://github.com/schneiderkamplab/syntheval/blob/main/src/syntheval/metrics/utility/metric_kolmogorov_smirnov.py
    """

    def __init__(
        self,
        name: str = "ks_test",
        max_samples: int = 500,
        seed: int = 42,
        significance: float = 0.05,
        **kwargs: Any,
    ) -> None:
        """Configure the KS-test metric.

        Args:
            name: Metric key used in reports.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling.
            significance: P-value threshold used for rejection counts.
            **kwargs: Extra configuration stored on the instance.

        Raises:
            ValueError: If ``significance`` is not in ``(0, 1)``.
        """
        super().__init__(name, significance=significance, **kwargs)
        if not 0.0 < significance < 1.0:
            raise ValueError("significance must be in (0, 1)")
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.significance = float(significance)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        """Run per-coordinate KS tests and aggregate the results.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.

        Returns:
            Dictionary with ``mean_statistic``, ``max_statistic``,
            ``mean_p_value`` and ``fraction_significant``.

        Raises:
            ValueError: If the arrays have incompatible shapes.
        """
        from scipy.stats import ks_2samp

        real_arr = as_3d(real, "real")
        fake_arr = as_3d(fake, "fake")
        if real_arr.shape[1:] != fake_arr.shape[1:]:
            raise ValueError("real and fake must share the same T and C")
        if len(real_arr) > self.max_samples or len(fake_arr) > self.max_samples:
            rng = np.random.default_rng(self.seed)
            real_arr = real_arr[
                rng.permutation(len(real_arr))[: self.max_samples]
            ]
            fake_arr = fake_arr[
                rng.permutation(len(fake_arr))[: self.max_samples]
            ]

        x = real_arr.reshape(len(real_arr), -1)
        y = fake_arr.reshape(len(fake_arr), -1)
        statistics = np.empty(x.shape[1], dtype=np.float64)
        p_values = np.empty(x.shape[1], dtype=np.float64)
        for column in range(x.shape[1]):
            result = ks_2samp(x[:, column], y[:, column])
            statistics[column] = float(result.statistic)
            p_values[column] = float(result.pvalue)
        return {
            "mean_statistic": float(statistics.mean()),
            "max_statistic": float(statistics.max()),
            "mean_p_value": float(p_values.mean()),
            "fraction_significant": float(np.mean(p_values < self.significance)),
        }


# Re-exported for callers that look for mathematical primitives here.
__all__ = ["KSTest", "frechet_distance", "ks_statistic"]
