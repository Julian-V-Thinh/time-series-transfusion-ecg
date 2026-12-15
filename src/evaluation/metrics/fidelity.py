
"""Fidelity: how close are synthetic beats to real beats (shape, spectrum, distribution).

Vector-space metrics receive beats resampled to one length (``arrays.unify``);
spectral metrics use the raw variable-length beats (``spectral``).

References: Gretton et al. 2012 (MMD) https://jmlr.org/papers/v13/gretton12a.html ;
Heusel et al. 2017 (FID) https://arxiv.org/abs/1706.08500 ;
Yuan & Qiao 2024 (Diffusion-TS, Context-FID) ; Li et al. 2024 (ECGFounder, FED)
https://arxiv.org/abs/2410.04133 ; Thambawita 2024 (ECGEN-Eval)
https://github.com/vlbthambawita/ECGEN-Eval ; Massey 1951 (KS).
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import register_metric
from .arrays import as_3d, as_pair, flatten_samples, sample_beats_pair
from .base import BaseMetric
from .distances import (EPS, frechet_distance, jsd_1d, multi_scale_mmd2, nearest_index,
                        pairwise_sq_dists, sakoe_chiba_dtw_distance, wasserstein_1d)
from .spectral import autocorrelation, mean_fft_magnitude, power_spectral_density, welch_band_psd

__all__ = ["MMDSquared", "WelchPSDBand", "PSD", "FFTMAE", "ACF", "RMSE", "DTW", "PearsonBestMatch",
           "KSCoordinatewise", "CentroidRadiusPrecision", "DiscriminatorLogReg", "ContextFID", "FED",
           "DEFAULT_FED_CHECKPOINT"]

DEFAULT_FED_CHECKPOINT = Path("artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth")


def _vec_pair(m: BaseMetric, real: Any, fake: Any) -> tuple[np.ndarray, np.ndarray]:
    return as_pair(real, fake, max_samples=m.max_samples, seed=m.seed, length=m.length)


@register_metric("fidelity_mmd_multiscale")
class MMDSquared(BaseMetric):
    """Multi-scale RBF MMD^2 (bandwidths = scales x median heuristic). Lower is better."""

    def __init__(self, name=None, *, scales: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.scales = tuple(float(s) for s in scales)

    def compute(self, real: Any, fake: Any) -> float:
        r, f = _vec_pair(self, real, fake)
        return multi_scale_mmd2(flatten_samples(r), flatten_samples(f), self.scales)


@register_metric("fidelity_psd_welchband")
class WelchPSDBand(BaseMetric):
    """Welch PSD in [fmin, fmax] Hz: JSD and MAE between mean PSDs. Lower is better."""

    def __init__(self, name=None, *, fs=360.0, fmin=0.5, fmax=40.0, channel=0,
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.fs, self.fmin, self.fmax, self.channel = float(fs), float(fmin), float(fmax), int(channel)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        rb, fb, _, _ = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        n = max(b.shape[0] for b in rb + fb)              # common frequency grid
        _, pr = welch_band_psd(rb, self.fs, self.channel, self.fmin, self.fmax, nfft=n)
        _, pf = welch_band_psd(fb, self.fs, self.channel, self.fmin, self.fmax, nfft=n)
        mr, mf = pr.mean(0), pf.mean(0)
        return {"jsd": jsd_1d(mr, mf), "mae": float(np.mean(np.abs(mr - mf)))}


@register_metric("fidelity_psd_periodogram")
class PSD(BaseMetric):
    """Mean absolute difference between mean periodogram PSDs (optionally shape-normalised)."""

    def __init__(self, name=None, *, fs=360.0, channel=0, normalize=True,
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.fs, self.channel, self.normalize = float(fs), int(channel), bool(normalize)

    def compute_curves(self, real: Any, fake: Any):
        rb, fb, _, _ = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        n = max(b.shape[0] for b in rb + fb)               # common frequency grid
        freqs, pr = power_spectral_density(rb, self.fs, self.channel, nfft=n)
        _, pf = power_spectral_density(fb, self.fs, self.channel, nfft=n)
        if self.normalize:
            pr = pr / np.maximum(pr.sum(1, keepdims=True), EPS)
            pf = pf / np.maximum(pf.sum(1, keepdims=True), EPS)
        return freqs, pr.mean(0), pf.mean(0)

    def compute(self, real: Any, fake: Any) -> float:
        _, a, b = self.compute_curves(real, fake)
        return float(np.mean(np.abs(a - b)))


@register_metric("fidelity_fft_meanmagnitude")
class FFTMAE(BaseMetric):
    """MAE between mean FFT magnitude spectra (length-normalised, common Hz grid)."""

    def __init__(self, name=None, *, fs=360.0, channel=0, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.fs, self.channel = float(fs), int(channel)

    def compute(self, real: Any, fake: Any) -> float:
        rb, fb, _, _ = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        n = max(b.shape[0] for b in rb + fb)
        _, a = mean_fft_magnitude(rb, self.fs, self.channel, nfft=n)
        _, b = mean_fft_magnitude(fb, self.fs, self.channel, nfft=n)
        return float(np.mean(np.abs(a - b)))


@register_metric("fidelity_acf_meancurve")
class ACF(BaseMetric):
    """Distance between mean autocorrelation curves (lag in samples, max_lag = min T // 4)."""

    def __init__(self, name=None, *, max_lag: Optional[int] = None, distance="mae", channel=0,
                 max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if distance not in {"mae", "mse"}:
            raise ValueError("distance must be 'mae' or 'mse'")
        self.max_lag, self.distance, self.channel = max_lag, distance, int(channel)

    def compute_curves(self, real: Any, fake: Any):
        rb, fb, _, _ = sample_beats_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        lag = self.max_lag if self.max_lag is not None else min(b.shape[0] for b in rb + fb) // 4
        return (autocorrelation(rb, lag, self.channel).mean(0),
                autocorrelation(fb, lag, self.channel).mean(0))

    def compute(self, real: Any, fake: Any) -> float:
        a, b = self.compute_curves(real, fake)
        d = a - b
        return float(np.mean(d ** 2) if self.distance == "mse" else np.mean(np.abs(d)))


@register_metric("fidelity_rmse_nearest")
class RMSE(BaseMetric):
    """RMSE after matching. ``nearest`` (default): each fake to its nearest real.
    ``pair`` (index pairing) is only meaningful for paired data; ``mean`` compares mean waveforms."""

    def __init__(self, name=None, *, mode="nearest", max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if mode not in {"nearest", "pair", "mean"}:
            raise ValueError("mode must be 'nearest', 'pair' or 'mean'")
        self.mode = mode

    def compute(self, real: Any, fake: Any) -> float:
        r, f = _vec_pair(self, real, fake)
        if self.mode == "mean":
            return float(np.sqrt(np.mean((r.mean(0) - f.mean(0)) ** 2)))
        if self.mode == "pair":
            n = min(len(r), len(f))
            return float(np.sqrt(np.mean((r[:n] - f[:n]) ** 2)))
        nn = nearest_index(flatten_samples(f), flatten_samples(r))
        return float(np.sqrt(np.mean((f - r[nn]) ** 2)))


@register_metric("fidelity_dtw_nearest")
class DTW(BaseMetric):
    """Mean normalised Sakoe-Chiba banded DTW between each fake and its nearest real."""

    def __init__(self, name=None, *, channel=0, band_ratio: float = 0.10, max_samples=64, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.channel = int(channel)
        self.band_ratio = float(band_ratio)

    def compute(self, real: Any, fake: Any) -> float:
        r, f = _vec_pair(self, real, fake)
        nn = nearest_index(flatten_samples(f), flatten_samples(r))
        vals = [
            sakoe_chiba_dtw_distance(
                f[i, :, self.channel],
                r[j, :, self.channel],
                band_ratio=self.band_ratio,
                normalize=True,
            )
            for i, j in enumerate(nn)
        ]
        return float(np.mean(vals))


@register_metric("fidelity_pearson_bestmatch")
class PearsonBestMatch(BaseMetric):
    """Mean over fakes of the highest Pearson correlation with any real beat. Higher is better.
    (Index-paired correlation is meaningless for unconditional generation.)"""

    def compute(self, real: Any, fake: Any) -> float:
        r, f = _vec_pair(self, real, fake)

        def z(a):
            a = flatten_samples(a)
            a = a - a.mean(1, keepdims=True)
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), EPS)

        return float(np.mean((z(f) @ z(r).T).max(axis=1)))


@register_metric("fidelity_ks_coordinatewise")
class KSCoordinatewise(BaseMetric):
    """Two-sample KS test per (time, channel) coordinate, aggregated."""

    def __init__(self, name=None, *, significance=0.05, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if not 0.0 < significance < 1.0:
            raise ValueError("significance must be in (0, 1)")
        self.significance = float(significance)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        from scipy.stats import ks_2samp

        r, f = _vec_pair(self, real, fake)
        x, y = flatten_samples(r), flatten_samples(f)
        res = [ks_2samp(x[:, j], y[:, j]) for j in range(x.shape[1])]
        stat = np.array([q.statistic for q in res])
        p = np.array([q.pvalue for q in res])
        return {"mean_statistic": float(stat.mean()), "max_statistic": float(stat.max()),
                "mean_p_value": float(p.mean()), "fraction_significant": float(np.mean(p < self.significance))}


@register_metric("fidelity_radius_centroid")
class CentroidRadiusPrecision(BaseMetric):
    """Fraction of fakes inside the alpha-quantile radius of real beats around the real centroid.
    A coarse centroid-ball approximation, NOT the alpha-precision of Alaa et al. (2022)."""

    def __init__(self, name=None, *, alpha=0.95, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)

    def compute(self, real: Any, fake: Any) -> float:
        r, f = _vec_pair(self, real, fake)
        x, y = flatten_samples(r), flatten_samples(f)
        c = x.mean(0, keepdims=True)
        thr = float(np.quantile(np.linalg.norm(x - c, axis=1), self.alpha))
        return float(np.mean(np.linalg.norm(y - c, axis=1) <= thr))


@register_metric("fidelity_discriminator_logreg")
class DiscriminatorLogReg(BaseMetric):
    """Held-out accuracy of a real-vs-fake classifier (0.5 is ideal). ``score`` = min(1, 2|acc-0.5|)."""

    def __init__(self, name=None, *, test_size=0.3, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be in (0, 1)")
        self.test_size = float(test_size)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        r, f = _vec_pair(self, real, fake)
        n = min(len(r), len(f))
        if n < 4:
            raise ValueError("needs at least 4 samples per set")
        x = np.concatenate([flatten_samples(r[:n]), flatten_samples(f[:n])])
        y = np.concatenate([np.ones(n), np.zeros(n)])
        # Collapse exact duplicates (real copy == fake) with a random tie-break, otherwise
        # memorisation drives accuracy to ~0 for sets that are identical by construction.
        ux, inv = np.unique(x, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if len(ux) < len(x):
            mean_label = np.bincount(inv, weights=y, minlength=len(ux)) / np.bincount(inv, minlength=len(ux))
            lab = (mean_label > 0.5).astype(np.int64)
            ties = np.isclose(mean_label, 0.5)
            lab[ties] = np.random.default_rng(self.seed).integers(0, 2, int(ties.sum()))
            x, y = ux, lab
        if len(np.unique(y)) < 2:
            return {"accuracy": 0.5, "score": 0.0}
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=self.test_size,
                                              random_state=self.seed, stratify=y)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=self.seed))
        acc = float(accuracy_score(yte, clf.fit(xtr, ytr).predict(xte)))
        return {"accuracy": acc, "score": float(min(1.0, 2.0 * abs(acc - 0.5)))}


@register_metric("fidelity_frechet_ts2vec")
class ContextFID(BaseMetric):
    """Frechet distance between TS2Vec embeddings (Context-FID). Encoder fitted on real if absent."""

    def __init__(self, name=None, *, output_dims=64, hidden_dims=32, depth=4, device=None,
                 batch_size=64, fit_iters=50, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.output_dims, self.hidden_dims, self.depth = int(output_dims), int(hidden_dims), int(depth)
        self.device, self.batch_size, self.fit_iters = device, int(batch_size), int(fit_iters)
        self.encoder: Any = None

    def _build_encoder(self, input_dims: int) -> Any:
        try:
            from src.models.ts2vec import TS2Vec
        except ImportError as exc:
            raise ImportError("ContextFID requires PyTorch and src.models.ts2vec") from exc
        return TS2Vec(input_dims=int(input_dims), output_dims=self.output_dims,
                      hidden_dims=self.hidden_dims, depth=self.depth, device=self.device,
                      batch_size=self.batch_size)

    def fit(self, real: Any, *, n_epochs=None, n_iters=None, verbose=False) -> "ContextFID":
        arr = as_3d(real, "real") if not isinstance(real, np.ndarray) or real.ndim != 3 else real
        if len(arr) < 2:
            raise ValueError("ContextFID needs at least two real windows to fit")
        self.encoder = self._build_encoder(arr.shape[2])
        if n_epochs is None and n_iters is None:
            n_iters = self.fit_iters
        self.encoder.fit(arr, n_epochs=n_epochs, n_iters=n_iters, verbose=verbose)
        return self

    def save(self, path) -> Path:
        import torch
        if self.encoder is None:
            raise RuntimeError("ContextFID has no encoder; call fit() first")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": 1, "output_dims": self.output_dims, "hidden_dims": self.hidden_dims,
                    "depth": self.depth, "net_state_dict": self.encoder.net.state_dict()}, out)
        return out

    def load(self, path, input_dims: int) -> "ContextFID":
        import torch
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"ContextFID checkpoint not found: {p}")
        payload = torch.load(p, map_location="cpu", weights_only=True)
        self.encoder = self._build_encoder(int(input_dims))
        self.encoder.net.load_state_dict(payload.get("net_state_dict", payload))
        return self

    def compute(self, real: Any, fake: Any, *, encoder: Any = None, fit: bool = True,
                checkpoint=None, n_iters=None) -> float:
        r, f = _vec_pair(self, real, fake)
        active = encoder if encoder is not None else self.encoder
        if active is None and checkpoint is not None:
            active = self.load(checkpoint, r.shape[2]).encoder
        if active is None:
            if not fit:
                raise RuntimeError("ContextFID has no encoder; pass encoder, checkpoint or fit=True")
            active = self.fit(r, n_iters=n_iters).encoder
        er = np.asarray(active.encode(r, encoding_window="full_series"), dtype=np.float64)
        ef = np.asarray(active.encode(f, encoding_window="full_series"), dtype=np.float64)
        return frechet_distance(er, ef)


@register_metric("fidelity_frechet_ecgfounder")
class FED(BaseMetric):
    """Frechet ECG Distance on ECGFounder deep features (pretrained, frozen)."""

    def __init__(self, name=None, *, checkpoint=None, in_channels=1, n_classes=150, device=None,
                 batch_size=64, input_length: Optional[int] = None, max_samples=256, seed=42, length=None):
        super().__init__(name, max_samples=max_samples, seed=seed, length=length)
        self.checkpoint = Path(checkpoint) if checkpoint is not None else DEFAULT_FED_CHECKPOINT
        self.in_channels, self.n_classes = int(in_channels), int(n_classes)
        self.device, self.batch_size = device, int(batch_size)
        self.input_length = None if input_length is None else int(input_length)
        self.encoder: Any = None

    def _device(self):
        import torch
        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def load(self, checkpoint=None) -> "FED":
        import torch
        from src.models.ecgfounder import build_ecgfounder

        path = Path(checkpoint) if checkpoint is not None else self.checkpoint
        if not path.exists():
            raise FileNotFoundError(f"FED checkpoint not found: {path}")
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            warnings.warn(f"{path}: not loadable with weights_only=True; loading a trusted pickle")
            obj = torch.load(path, map_location="cpu", weights_only=False)
        state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
        model = build_ecgfounder(in_channels=self.in_channels, n_classes=self.n_classes)
        res = model.load_state_dict(state, strict=False)
        bad = len(res.missing_keys) + len(res.unexpected_keys)
        if bad:
            warnings.warn(f"FED: {len(res.missing_keys)} missing / {len(res.unexpected_keys)} unexpected keys")
        if len(res.missing_keys) > 0.5 * max(len(model.state_dict()), 1):
            raise RuntimeError("FED checkpoint does not match the ECGFounder architecture")
        self.encoder = model.to(self._device()).eval()
        self.checkpoint = path
        return self

    def _encode(self, data: np.ndarray) -> np.ndarray:
        import torch
        if self.encoder is None:
            self.load()
        dev, feats = self._device(), []
        with torch.no_grad():
            for s in range(0, len(data), self.batch_size):
                x = torch.from_numpy(np.asarray(data[s:s + self.batch_size], np.float32).transpose(0, 2, 1)).to(dev)
                out = self.encoder(x)
                out = out[1] if isinstance(out, (tuple, list)) else out
                feats.append(out.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(feats)

    def compute(self, real: Any, fake: Any, *, checkpoint=None) -> float:
        if checkpoint is not None or self.encoder is None:
            self.load(checkpoint)
        r, f = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed,
                       length=self.input_length or self.length)
        return frechet_distance(self._encode(r), self._encode(f))
