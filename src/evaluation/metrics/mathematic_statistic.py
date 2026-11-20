from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import sqrtm

from src.utils.evaluation import _as_3d


def _covariance_with_regularisation(
    features: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Covariance matrix with diagonal regularisation for singular features."""
    n_samples, n_features = features.shape
    if n_samples < 2:
        return np.eye(n_features, dtype=np.float64) * eps
    covariance = np.atleast_2d(np.cov(features, rowvar=False))
    return covariance + np.eye(n_features, dtype=np.float64) * eps


def _frechet_distance_from_features(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Squared Fréchet distance between two Gaussian feature distributions.

    ``FD = ||mu_r - mu_f||^2 + Tr(Sigma_r + Sigma_f - 2 (Sigma_r Sigma_f)^(1/2))``.

    References
    ----------
    Dowson, D. C., & Landau, B. V. (1982). The Fréchet distance between
        multivariate normal distributions. Journal of Multivariate Analysis,
        12(3), 450-455. https://doi.org/10.1016/0047-259X(82)90077-X

    Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
        (2017). GANs trained by a two time-scale update rule converge to a
        local Nash equilibrium. Advances in Neural Information Processing
        Systems 30 (NeurIPS 2017), 6626-6637.
        https://papers.nips.cc/paper/7240
    """
    X_r = np.asarray(real_features, dtype=np.float64)
    X_f = np.asarray(fake_features, dtype=np.float64)

    if X_r.ndim == 1:
        X_r = X_r[:, np.newaxis]
    if X_f.ndim == 1:
        X_f = X_f[:, np.newaxis]
    if X_r.ndim != 2 or X_f.ndim != 2:
        raise ValueError("Features phải có shape (N, D) sau khi flatten.")
    if X_r.shape[1] != X_f.shape[1]:
        raise ValueError(
            "real_features và fake_features phải có cùng số chiều, "
            f"nhận {X_r.shape[1]} và {X_f.shape[1]}."
        )
    if len(X_r) == 0 or len(X_f) == 0:
        return float("nan")

    n_features = X_r.shape[1]
    mu_r = X_r.mean(axis=0)
    mu_f = X_f.mean(axis=0)
    diff = mu_r - mu_f

    if n_features == 1:
        var_r = float(np.var(X_r[:, 0], ddof=1) if len(X_r) > 1 else eps) + eps
        var_f = float(np.var(X_f[:, 0], ddof=1) if len(X_f) > 1 else eps) + eps
        value = diff[0] ** 2 + var_r + var_f - 2.0 * np.sqrt(var_r * var_f)
        return float(max(0.0, value))

    sigma_r = _covariance_with_regularisation(X_r, eps)
    sigma_f = _covariance_with_regularisation(X_f, eps)

    cov_mean, _ = sqrtm(sigma_r @ sigma_f, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    value = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))
    return float(max(0.0, value))


def _encode_context_features(
    encoder: Any, data: np.ndarray, batch_size: int = 64
) -> np.ndarray:
    """Encode time series with a TS2Vec-like or generic sequence encoder."""
    data = _as_3d(data, "data")
    if encoder is None:
        raise ValueError("Cần cung cấp encoder để sinh context embedding.")

    if hasattr(encoder, "encode"):
        try:
            encoded = encoder.encode(data, encoding_window="full_series")
        except TypeError:
            encoded = encoder.encode(data)
        return np.asarray(encoded, dtype=np.float64)

    if hasattr(encoder, "transform") and not hasattr(encoder, "forward"):
        return np.asarray(
            encoder.transform(data.reshape(len(data), -1)), dtype=np.float64
        )

    import torch

    if isinstance(encoder, torch.nn.Module):
        parameters = list(encoder.parameters())
        device = parameters[0].device if parameters else torch.device("cpu")
        encoder.eval()
        outputs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                batch = torch.from_numpy(
                    np.ascontiguousarray(data[start : start + batch_size])
                ).float().to(device)
                output = encoder(batch)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                output = output.detach().cpu().numpy()
                if output.ndim == 3:
                    output = output.mean(axis=1)
                elif output.ndim > 3:
                    output = output.reshape(output.shape[0], -1)
                outputs.append(output)
        if not outputs:
            return np.empty((0, 0), dtype=np.float64)
        return np.concatenate(outputs, axis=0).astype(np.float64)

    if callable(encoder):
        return np.asarray(encoder(data), dtype=np.float64)

    raise TypeError(f"Không hỗ trợ encoder kiểu {type(encoder)!r}.")



def compute_ks_test_score(
    real: Any,
    fake: Any,
    features: Optional[Sequence[Union[int, str]]] = None,
    *,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    n_permutations: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Two-sample Kolmogorov-Smirnov (KS) statistic between real and synthetic.

    For continuous features the statistic is computed with
    :func:`scipy.stats.ks_2samp`. For categorical/discrete features the
    Syntheval convention is followed: the total-variation distance is used as
    the test statistic and its null distribution is obtained by a permutation
    test. The returned scalar is the average statistic over all selected
    features; use ``return_details=True`` for per-feature statistics and
    p-values.

    Parameters
    ----------
    real, fake:
        Either pandas ``DataFrame`` objects or arrays with shape
        ``(N, T, C)``. ``features`` selects DataFrame columns or channel
        indices for array inputs (all features when ``None``).
    categorical_features:
        Columns (DataFrame) or channel indices (array) treated as discrete.
    n_permutations:
        Number of permutations for discrete features.
    alpha:
        Significance level used to count significant tests.
    return_details:
        Return a dictionary with average statistic, standard error, average
        p-value and per-feature results instead of a single float.

    References
    ----------
    Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di
        distribuzione. Giornale dell'Istituto Italiano degli Attuari, 4, 83-91.

    Smirnov, N. V. (1948). Table for estimating the goodness of fit of
        empirical distributions. The Annals of Mathematical Statistics,
        19(2), 279-281. https://doi.org/10.1214/aoms/1177730256

    Lautrup, A. D., Hyrup, T., Zimek, A., & Schneider-Kamp, P. (2024).
        Syntheval: a framework for detailed utility and privacy evaluation of
        tabular synthetic data. Data Mining and Knowledge Discovery, 39(1).
        https://doi.org/10.1007/s10618-024-01081-4

    Implementation follows Syntheval's
    ``metric_kolmogorov_smirnov.py`` (MIT license):
        https://github.com/schneiderkamplab/syntheval
    """
    from collections import Counter

    import pandas as pd
    from scipy.stats import ks_2samp, permutation_test

    def _total_variation_distance(x: Sequence[Any], y: Sequence[Any]) -> float:
        counts_x, counts_y = Counter(x), Counter(y)
        keys = counts_x.keys() | counts_y.keys()
        return float(
            0.5
            * sum(
                abs(counts_x[key] / len(x) - counts_y[key] / len(y))
                for key in keys
            )
        )

    def _discrete_ks(
        x: Sequence[Any], y: Sequence[Any], rng: np.random.Generator
    ) -> Tuple[float, float]:
        result = permutation_test(
            (x, y),
            _total_variation_distance,
            n_resamples=n_permutations,
            vectorized=False,
            permutation_type="independent",
            alternative="greater",
            rng=rng,
        )
        return float(result.statistic), float(result.pvalue)

    rng = np.random.default_rng(seed)
    categorical = set(categorical_features or [])
    per_feature: Dict[str, Dict[str, Any]] = {}
    statistics: List[float] = []
    pvalues: List[float] = []
    continuous_statistics: List[float] = []
    discrete_statistics: List[float] = []

    if isinstance(real, pd.DataFrame) and isinstance(fake, pd.DataFrame):
        columns = (
            list(features)
            if features is not None
            else [column for column in real.columns if column in fake.columns]
        )
        for column in columns:
            if column not in real.columns or column not in fake.columns:
                raise KeyError(f"Không tìm thấy cột {column!r} trong cả hai DataFrame.")
            x = real[column].to_numpy()
            y = fake[column].to_numpy()
            is_categorical = column in categorical or not (
                pd.api.types.is_numeric_dtype(real[column])
                and pd.api.types.is_numeric_dtype(fake[column])
            )
            if is_categorical:
                statistic, pvalue = _discrete_ks(x, y, rng)
                discrete_statistics.append(statistic)
                kind = "discrete"
            else:
                result = ks_2samp(x, y)
                statistic, pvalue = float(result.statistic), float(result.pvalue)
                continuous_statistics.append(statistic)
                kind = "continuous"
            statistics.append(statistic)
            pvalues.append(pvalue)
            per_feature[str(column)] = {
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "type": kind,
                "significant": bool(pvalue < alpha),
            }
    else:
        real_arr = _as_3d(np.asarray(real), "real")
        fake_arr = _as_3d(np.asarray(fake), "fake")
        if real_arr.shape[1:] != fake_arr.shape[1:]:
            raise ValueError(
                "real và fake phải có cùng shape (T, C), nhận "
                f"{real_arr.shape[1:]} và {fake_arr.shape[1:]}."
            )
        n_channels = real_arr.shape[2]
        channel_indices = (
            [int(index) for index in features]
            if features is not None
            else list(range(n_channels))
        )
        for channel in channel_indices:
            if not 0 <= channel < n_channels:
                raise IndexError(f"Channel index {channel} nằm ngoài phạm vi.")
            x = real_arr[:, :, channel].reshape(-1)
            y = fake_arr[:, :, channel].reshape(-1)
            if channel in categorical:
                statistic, pvalue = _discrete_ks(x, y, rng)
                discrete_statistics.append(statistic)
                kind = "discrete"
            else:
                result = ks_2samp(x, y)
                statistic, pvalue = float(result.statistic), float(result.pvalue)
                continuous_statistics.append(statistic)
                kind = "continuous"
            statistics.append(statistic)
            pvalues.append(pvalue)
            per_feature[str(channel)] = {
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "type": kind,
                "significant": bool(pvalue < alpha),
            }

    def _mean_and_se(values: Sequence[float]) -> Tuple[float, float]:
        if not values:
            return float("nan"), float("nan")
        mean_value = float(np.mean(values))
        if len(values) < 2:
            return mean_value, float("nan")
        se_value = float(np.std(values, ddof=1) / np.sqrt(len(values)))
        return mean_value, se_value

    average_statistic, statistic_error = _mean_and_se(statistics)
    details = {
        "avg_stat": average_statistic,
        "stat_err": statistic_error,
        "avg_ks": _mean_and_se(continuous_statistics)[0],
        "ks_err": _mean_and_se(continuous_statistics)[1],
        "avg_tvd": _mean_and_se(discrete_statistics)[0],
        "tvd_err": _mean_and_se(discrete_statistics)[1],
        "avg_pval": _mean_and_se(pvalues)[0],
        "pval_err": _mean_and_se(pvalues)[1],
        "num_significant": int(sum(value < alpha for value in pvalues)),
        "fraction_significant": (
            float(sum(value < alpha for value in pvalues) / len(pvalues))
            if pvalues
            else float("nan")
        ),
        "per_feature": per_feature,
    }
    return details if return_details else float(average_statistic)

