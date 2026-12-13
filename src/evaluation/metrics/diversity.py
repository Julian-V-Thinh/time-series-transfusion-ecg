"""Diversity: does the generator cover the variety of real beats (no collapse / memorisation)?

References: Kynkaanniemi et al. 2019 https://arxiv.org/abs/1904.06991 ;
Naeem et al. 2020 https://arxiv.org/abs/2002.09797 ;
Inouye et al. 1991 (spectral entropy) https://doi.org/10.1016/0013-4694(91)90138-T ;
Shannon 1948.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import register_metric
from .arrays import as_pair, flatten_samples, sample_beats_pair
from .base import BaseMetric
from .distances import prdc_stats
from .spectral import shannon_entropy, spectral_entropy_per_sample, welch_band_psd

__all__ = ["SpectralEntropyDelta", "PRDCKnn", "ShannonLabelEntropy"]


@register_metric("diversity_entropy_spectral")
class SpectralEntropyDelta(BaseMetric):
    """|mean normalised spectral entropy(fake) - (real)| over the 0.5-40 Hz Welch band."""

    def __init__(self, name=None, *, fs=360.0, channel=0, fmin=0.5, fmax=40.0,
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.fs, self.channel, self.fmin, self.fmax = float(fs), int(channel), float(fmin), float(fmax)

    def _entropy(self, beats) -> float:
        _, psd = welch_band_psd(beats, self.fs, self.channel, self.fmin, self.fmax)
        return float(spectral_entropy_per_sample(psd).mean())

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        rb, fb, _, _ = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        hr, hf = self._entropy(rb), self._entropy(fb)
        return {"abs_delta_entropy": abs(hf - hr), "real_entropy": hr, "fake_entropy": hf}


@register_metric("diversity_prdc_knn")
class PRDCKnn(BaseMetric):
    """Precision, recall, density, coverage in waveform space (k-NN manifolds).
    precision/density ~ fidelity; recall/coverage ~ diversity."""

    def __init__(self, name=None, *, k=5, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = int(k)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        r, f = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed, length=self.length)
        return prdc_stats(flatten_samples(r), flatten_samples(f), self.k)


@register_metric("diversity_entropy_label")
class ShannonLabelEntropy(BaseMetric):
    """Shannon entropy of a label vector (class balance), optionally normalised to [0, 1]."""

    def __init__(self, name=None, *, normalize=True):
        super().__init__(name, max_samples=None)
        self.normalize = bool(normalize)

    def compute(self, labels: Any) -> float:
        return shannon_entropy(labels, self.normalize)
