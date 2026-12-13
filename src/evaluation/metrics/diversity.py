"""Diversity metrics for synthetic ECG signals.

Diversity metrics ask whether a generative model produces a varied set of
waveforms rather than memorising a small number of real examples.  The
implementations follow the definitions used by TSGM and the PRDC literature,
but are written with NumPy/scikit-learn so they can run without a Keras
backend.

References
----------
Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical) time
    series generation with recurrent conditional GANs.
    https://arxiv.org/abs/1706.02633
Inouye, T., Shinosaki, K., Sakamoto, H., Toi, S., Ukai, S., Iyama, A., ...
    & Takeda, M. (1991). Quantification of EEG irregularity by use of the
    entropy of the power spectrum. *Electroencephalography and Clinical
    Neurophysiology*, 79(3), 204-210.
    https://doi.org/10.1016/0013-4694(91)90138-T
Kynkäänniemi, T., Karras, T., Laine, S., Lehtinen, J., & Aila, T. (2019).
    Improved precision and recall metric for assessing generative models.
    *NeurIPS 2019*. https://arxiv.org/abs/1904.06991
Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020). Reliable
    fidelity and diversity metrics for generative models. *ICML 2020*.
    https://arxiv.org/abs/2002.09797
Shannon, C. E. (1948). A mathematical theory of communication. *Bell System
    Technical Journal*, 27(3), 379-423.
    https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
Thambawita, V. (2024). *ECGEN-Eval*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import (
    BaseMetric,
    as_3d,
    as_labels,
    as_pair,
    flatten_samples,
    welch_band_psd,
)

def _sample_spectral_entropy(data: Any, fs: float = 360.0, channel: int = 0) -> np.ndarray:
    _, psd = welch_band_psd(data, fs=fs, channel=channel, fmin=0.5, fmax=40.0)
    psd = np.maximum(psd, 0.0)
    totals = psd.sum(axis=1, keepdims=True)
    valid = totals[:, 0] > 1e-12
    ent = np.zeros(len(psd), dtype=np.float64)
    if valid.any():
        probs = psd[valid] / totals[valid]
        raw_h = -np.sum(np.where(probs > 0.0, probs * np.log(probs + 1e-12), 0.0), axis=1)
        denom = np.log(psd.shape[1]) if psd.shape[1] > 1 else 1.0
        ent[valid] = np.maximum(raw_h / denom, 0.0)
    return ent

class DeltaSpectralEntropy(BaseMetric):
    """Absolute difference in mean normalized spectral entropy vs real."""

    def __init__(
        self,
        name: str = "delta_spectral_entropy",
        fs: float = 360.0,
        channel: int = 0,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.fs = float(fs)
        self.channel = int(channel)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        h_real = float(_sample_spectral_entropy(real_arr, fs=self.fs, channel=self.channel).mean())
        h_fake = float(_sample_spectral_entropy(fake_arr, fs=self.fs, channel=self.channel).mean())
        return {
            "abs_delta_entropy": float(abs(h_fake - h_real)),
            "real_entropy": h_real,
            "fake_entropy": h_fake,
        }


class BetaRecallAndCoverage(BaseMetric):
    """Compute beta-Recall and k-NN Coverage (default k=5)."""

    def __init__(
        self,
        name: str = "beta_recall_coverage",
        k: int = 5,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = int(k)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        from sklearn.neighbors import NearestNeighbors

        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        x = flatten_samples(real_arr)
        y = flatten_samples(fake_arr)
        if min(len(x), len(y)) <= self.k:
            raise ValueError(f"Need more than k={self.k} samples in both real and fake")

        real_nn = NearestNeighbors(n_neighbors=self.k + 1).fit(x)
        fake_nn = NearestNeighbors(n_neighbors=self.k + 1).fit(y)

        # Radius to k-th nearest neighbor inside each domain
        real_radius = real_nn.kneighbors(x, return_distance=True)[0][:, -1]
        fake_radius = fake_nn.kneighbors(y, return_distance=True)[0][:, -1]

        # Distances from each real sample to fake samples: shape (N_real, N_fake)
        dists_r2f = NearestNeighbors(n_neighbors=1).fit(y).kneighbors(x, return_distance=True)
        min_dist_r2f = dists_r2f[0][:, 0]
        coverage = float(np.mean(min_dist_r2f < real_radius))

        # Beta-recall: fraction of real samples falling inside any fake kNN ball
        all_dists_f2r = NearestNeighbors(n_neighbors=len(x)).fit(y).kneighbors(x, return_distance=True)[0]
        # Note: kneighbors(x) on fit(y) returns distances from x (real) to y (fake)
        inside_any_fake_ball = np.any(all_dists_f2r < fake_radius[np.newaxis, :], axis=1)
        beta_recall = float(np.mean(inside_any_fake_ball))

        return {
            "beta_recall": beta_recall,
            f"coverage_k{self.k}": coverage,
        }


def compute_real_entropy(real: Any, fs: float = 360.0, channel: int = 0) -> float:
    arr = as_3d(real, "real")
    return float(_sample_spectral_entropy(arr, fs=fs, channel=channel).mean())

# class SpectralEntropy(BaseMetric):
#     """Spectral entropy of synthetic windows.
#
#     Spectral entropy quantifies how spread out the signal energy is over
#     frequency.  A model that collapses to a single morphology or to a pure
#     sinusoid receives a low score, while a model that reproduces the broadband
#     content of ECG receives a higher score.
#
#     Args:
#         name: Metric key used in reports.
#         fs: Sampling frequency in Hz.
#         channel: Channel used for the spectrum.
#         normalize: Whether to divide entropy by ``log(F)``.
#         max_samples: Maximum number of windows evaluated.
#         seed: Seed controlling subsampling.
#         **kwargs: Extra configuration stored on the instance.
#
#     References:
#         Inouye, T., et al. (1991). Quantification of EEG irregularity by use
#         of the entropy of the power spectrum.
#         https://doi.org/10.1016/0013-4694(91)90138-T
#         TSGM: Time Series Generative Modelling framework.
#         https://github.com/irenahan/tsgm
#     """
#
#     def __init__(
#         self,
#         name: str = "spectral_entropy",
#         fs: float = 360.0,
#         channel: int = 0,
#         normalize: bool = True,
#         max_samples: int = 500,
#         seed: int = 42,
#         **kwargs: Any,
#     ) -> None:
#         """Configure the spectral-entropy metric.
#
#         Args:
#             name: Metric key used in reports.
#             fs: Sampling frequency in Hz.
#             channel: Channel used for the spectrum.
#             normalize: Whether to divide entropy by ``log(F)``.
#             max_samples: Maximum number of windows evaluated.
#             seed: Seed controlling subsampling.
#             **kwargs: Extra configuration stored on the instance.
#         """
#         super().__init__(name, fs=fs, channel=channel, normalize=normalize, **kwargs)
#         self.fs = float(fs)
#         self.channel = int(channel)
#         self.normalize = bool(normalize)
#         self.max_samples = int(max_samples)
#         self.seed = int(seed)
#
#     def compute(self, fake: Any, real: Optional[Any] = None) -> float:
#         """Compute mean spectral entropy of synthetic windows.
#
#         Args:
#             fake: Synthetic windows with shape ``(N, T, C)``.
#             real: Ignored.  Accepted so all metrics share a compatible
#                 ``compute(real, fake)`` calling convention.
#
#         Returns:
#             Mean normalized spectral entropy.  Higher values indicate a more
#             broadband and diverse frequency content.
#         """
#         arr = as_3d(fake, "fake")
#         if len(arr) > self.max_samples:
#             rng = np.random.default_rng(self.seed)
#             arr = arr[rng.permutation(len(arr))[: self.max_samples]]
#         return spectral_entropy(
#             arr, fs=self.fs, channel=self.channel, normalize=self.normalize
#         )
#
#
# class ShannonEntropy(BaseMetric):
#     """Shannon entropy over class labels.
#
#     Args:
#         name: Metric key used in reports.
#         normalize: Whether to divide entropy by ``log(number_of_classes)``.
#         **kwargs: Extra configuration stored on the instance.
#
#     References:
#         Shannon, C. E. (1948). A mathematical theory of communication.
#         https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
#         TSGM: Time Series Generative Modelling framework.
#         https://github.com/irenahan/tsgm
#     """
#
#     def __init__(
#         self,
#         name: str = "shannon_entropy",
#         normalize: bool = True,
#         **kwargs: Any,
#     ) -> None:
#         """Configure the Shannon-entropy metric.
#
#         Args:
#             name: Metric key used in reports.
#             normalize: Whether to divide entropy by ``log(number_of_classes)``.
#             **kwargs: Extra configuration stored on the instance.
#         """
#         super().__init__(name, normalize=normalize, **kwargs)
#         self.normalize = bool(normalize)
#
#     def compute(self, labels: Any) -> float:
#         """Compute Shannon entropy over a label vector.
#
#         Args:
#             labels: Sparse or one-hot class labels.
#
#         Returns:
#             Shannon entropy in nats, optionally normalized to ``[0, 1]``.
#         """
#         return shannon_entropy(as_labels(labels), normalize=self.normalize)
#
#
# class DiscriminativeScore(BaseMetric):
#     """Accuracy of a classifier trained to distinguish real from synthetic.
#
#     A discriminative score close to ``0.5`` means the classifier cannot tell
#     the two sets apart, which is the desired outcome.  Scores close to ``1.0``
#     indicate that synthetic windows are easily distinguishable.
#
#     Args:
#         name: Metric key used in reports.
#         test_size: Fraction of the combined data held out for evaluation.
#         max_samples: Maximum number of windows sampled from each side.
#         seed: Seed controlling subsampling and the train/test split.
#         classifier: Optional scikit-learn compatible classifier factory.  It
#             must be callable with ``random_state=seed`` and implement
#             ``fit``/``predict``.  Defaults to logistic regression.
#         **kwargs: Extra configuration stored on the instance.
#
#     References:
#         Esteban, C., Hyland, S. L., & Rätsch, G. (2017). Real-valued (medical)
#         time series generation with recurrent conditional GANs.
#         https://arxiv.org/abs/1706.02633
#         TSGM: Time Series Generative Modelling framework.
#         https://github.com/irenahan/tsgm
#     """
#
#     def __init__(
#         self,
#         name: str = "discriminative_score",
#         test_size: float = 0.3,
#         max_samples: int = 500,
#         seed: int = 42,
#         classifier: Optional[Any] = None,
#         **kwargs: Any,
#     ) -> None:
#         """Configure the discriminative-score metric.
#
#         Args:
#             name: Metric key used in reports.
#             test_size: Fraction of the combined data held out for evaluation.
#             max_samples: Maximum number of windows sampled from each side.
#             seed: Seed controlling subsampling and the split.
#             classifier: Optional scikit-learn compatible classifier factory.
#             **kwargs: Extra configuration stored on the instance.
#
#         Raises:
#             ValueError: If ``test_size`` is not in ``(0, 1)``.
#         """
#         super().__init__(name, test_size=test_size, **kwargs)
#         if not 0.0 < test_size < 1.0:
#             raise ValueError("test_size must be in (0, 1)")
#         self.test_size = float(test_size)
#         self.max_samples = int(max_samples)
#         self.seed = int(seed)
#         self.classifier = classifier
#
#     def _make_classifier(self) -> Any:
#         """Create the default logistic-regression classifier.
#
#         Returns:
#             An unfitted scikit-learn estimator.
#         """
#         if self.classifier is not None:
#             try:
#                 return self.classifier(random_state=self.seed)
#             except TypeError:
#                 return self.classifier()
#         from sklearn.linear_model import LogisticRegression
#         from sklearn.pipeline import make_pipeline
#         from sklearn.preprocessing import StandardScaler
#
#         return make_pipeline(
#             StandardScaler(),
#             LogisticRegression(max_iter=1000, random_state=self.seed),
#         )
#
#     def compute(self, real: Any, fake: Any) -> float:
#         """Train a classifier and return its held-out accuracy.
#
#         Args:
#             real: Real windows with shape ``(N, T, C)``.
#             fake: Synthetic windows with the same ``T`` and ``C``.
#
#         Returns:
#             Held-out accuracy in ``[0, 1]``.  Values near ``0.5`` are better.
#
#         Raises:
#             ValueError: If too few samples are available for the split.
#         """
#         from sklearn.metrics import accuracy_score
#         from sklearn.model_selection import train_test_split
#
#         real_arr, fake_arr = as_pair(
#             real, fake, max_samples=self.max_samples, seed=self.seed
#         )
#         n = min(len(real_arr), len(fake_arr))
#         if n < 4:
#             raise ValueError("DiscriminativeScore needs at least 4 samples per set")
#         x = np.concatenate(
#             [flatten_samples(real_arr[:n]), flatten_samples(fake_arr[:n])], axis=0
#         )
#         y = np.concatenate([np.ones(n), np.zeros(n)], axis=0)
#
#         # Collapse exact duplicate feature vectors before splitting.  When the
#         # synthetic set is a copy of the real set, every waveform occurs twice
#         # with opposite labels; without this step the classifier can memorise a
#         # label for a waveform in the training split and then meet an exact
#         # copy with the *opposite* label in the test split.  That artefact
#         # drives the score towards 0 even though the two sets are by
#         # construction indistinguishable.  For duplicates we keep one row with
#         # a random tie-broken label so the expected score is 0.5.
#         unique_x, inverse = np.unique(x, axis=0, return_inverse=True)
#         if len(unique_x) < len(x):
#             label_sums = np.zeros(len(unique_x), dtype=np.float64)
#             np.add.at(label_sums, inverse, y)
#             group_sizes = np.bincount(inverse, minlength=len(unique_x))
#             label_means = label_sums / group_sizes
#             rng = np.random.default_rng(self.seed)
#             resolved = (label_means > 0.5).astype(np.int64)
#             ties = np.isclose(label_means, 0.5)
#             if ties.any():
#                 resolved[ties] = rng.integers(0, 2, size=int(ties.sum()))
#             x, y = unique_x, resolved
#
#         if len(np.unique(y)) < 2:
#             # Only one class remains; a classifier cannot distinguish the sets.
#             return 0.5
#         x_train, x_test, y_train, y_test = train_test_split(
#             x,
#             y,
#             test_size=self.test_size,
#             random_state=self.seed,
#             stratify=y,
#         )
#         model = self._make_classifier()
#         model.fit(x_train, y_train)
#         prediction = model.predict(x_test)
#         return float(accuracy_score(y_test, prediction))
#
#
# class DensityCoverage(BaseMetric):
#     """Density and coverage of the synthetic manifold.
#
#     Density measures how tightly synthetic samples fill the real manifold and
#     coverage measures the fraction of real samples that have a nearby
#     synthetic neighbour.
#
#     Args:
#         name: Metric key used in reports.
#         nearest_k: Number of nearest neighbours used to estimate radii.
#         max_samples: Maximum number of windows compared.
#         seed: Seed controlling subsampling.
#         **kwargs: Extra configuration stored on the instance.
#
#     References:
#         Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020).
#         Reliable fidelity and diversity metrics for generative models.
#         *ICML 2020*. https://arxiv.org/abs/2002.09797
#         Salvy, N. *Clipped Density Coverage*.
#         https://github.com/nicolassalvy/ClippedDensityCoverage
#     """
#
#     def __init__(
#         self,
#         name: str = "density_coverage",
#         nearest_k: int = 5,
#         max_samples: int = 500,
#         seed: int = 42,
#         **kwargs: Any,
#     ) -> None:
#         """Configure the density/coverage metric.
#
#         Args:
#             name: Metric key used in reports.
#             nearest_k: Number of nearest neighbours used to estimate radii.
#             max_samples: Maximum number of windows compared.
#             seed: Seed controlling subsampling.
#             **kwargs: Extra configuration stored on the instance.
#         """
#         super().__init__(name, nearest_k=nearest_k, **kwargs)
#         self.nearest_k = int(nearest_k)
#         self.max_samples = int(max_samples)
#         self.seed = int(seed)
#
#     def compute(self, real: Any, fake: Any) -> dict[str, float]:
#         """Compute density and coverage.
#
#         Args:
#             real: Real windows with shape ``(N, T, C)``.
#             fake: Synthetic windows with the same ``T`` and ``C``.
#
#         Returns:
#             Dictionary with ``density`` and ``coverage``.
#
#         Raises:
#             ValueError: If fewer than ``nearest_k + 1`` samples are available.
#         """
#         from sklearn.neighbors import NearestNeighbors
#
#         real_arr, fake_arr = as_pair(
#             real, fake, max_samples=self.max_samples, seed=self.seed
#         )
#         x = flatten_samples(real_arr)
#         y = flatten_samples(fake_arr)
#         if min(len(x), len(y)) <= self.nearest_k:
#             raise ValueError(
#                 f"DensityCoverage needs more than nearest_k={self.nearest_k} samples"
#             )
#         real_nn = NearestNeighbors(n_neighbors=self.nearest_k + 1).fit(x)
#         real_radius = real_nn.kneighbors(x, return_distance=True)[0][:, -1]
#         dist_fake_real = NearestNeighbors(n_neighbors=1).fit(x).kneighbors(
#             y, return_distance=True
#         )[0][:, 0]
#         inside = dist_fake_real[:, np.newaxis] < real_radius[np.newaxis, :]
#         density = float((1.0 / self.nearest_k) * inside.sum(axis=1).mean())
#         coverage = float((dist_fake_real < real_radius).mean())
#         return {"density": density, "coverage": coverage}
