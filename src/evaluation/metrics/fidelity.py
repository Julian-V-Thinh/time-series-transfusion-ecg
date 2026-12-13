"""Fidelity metrics for synthetic ECG signals.

Fidelity measures how closely synthetic waveforms match real waveforms in
amplitude, morphology, spectrum and distribution.  The implementations in
this module follow the metric definitions used by ECGEN-Eval and the
Diffusion-TS Context-FID evaluation, with deterministic sampling and explicit
subsampling controls so the metrics are practical during training.

References
----------
Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A.
    (2012). A kernel two-sample test. *Journal of Machine Learning Research*,
    13, 723-773. https://jmlr.org/papers/v13/gretton12a.html
Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S.
    (2017). GANs trained by a two time-scale update rule converge to a local
    Nash equilibrium. *NeurIPS 2017*. https://arxiv.org/abs/1706.08500
Sikder, F., Ramachandranpillai, R., & Heintz, F. (2025). TransFusion:
    Generating long, high fidelity time series using diffusion models with
    transformers. https://arxiv.org/abs/2502.08671
Thambawita, V. (2024). *ECGEN-Eval*.
    https://github.com/vlbthambawita/ECGEN-Eval
Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable diffusion for
    general time series generation. *ICLR 2024*.
    https://openreview.net/forum?id=4h1apFjO99
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .base import (
    BaseMetric,
    as_pair,
    flatten_samples,
    frechet_distance,
    jsd_1d,
    pairwise_sq_dists,
    welch_band_psd,
)

class MMDSquared(BaseMetric):
    """
    Maximum mean discrepancy with a multi-scale RBF kernel.

    MMD compares the empirical distributions of real and synthetic windows.
    A multi-scale kernel captures both coarse shape differences and
    high-frequency morphology.  R-peak alignment can be enabled so the
    comparison is not dominated by phase shifts.

    Args:
        name: Metric key used in reports.
        scales: Multipliers applied to the median-heuristic bandwidth.
        align_r_peaks: Shift each window so its dominant R peak is aligned
            before comparison.
        fs: Sampling frequency used for R-peak detection.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Gretton, A., et al. (2012). A kernel two-sample test.
        https://jmlr.org/papers/v13/gretton12a.html
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval/blob/main/ecgen_eval/metrics/mmd.py
    """
    def __init__(
        self,
        name: str = "mmd2",
        scales: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.scales = tuple(float(s) for s in scales)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def _single_scale_mmd2(self, x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
        gamma = 1.0 / (2.0 * (bandwidth ** 2))
        k_xx = np.exp(-gamma * pairwise_sq_dists(x, x)).mean()
        k_yy = np.exp(-gamma * pairwise_sq_dists(y, y)).mean()
        k_xy = np.exp(-gamma * pairwise_sq_dists(x, y)).mean()
        return float(max(k_xx + k_yy - 2.0 * k_xy, 0.0))

    def compute(self, real: Any, fake: Any) -> float:
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        x = flatten_samples(real_arr)
        y = flatten_samples(fake_arr)
        combined = np.concatenate([x, y], axis=0)
        dists = np.sqrt(pairwise_sq_dists(combined, combined))
        pos = dists[dists > 1e-12]
        base_bw = float(np.median(pos)) if pos.size > 0 else 1.0
        vals = [self._single_scale_mmd2(x, y, max(base_bw * s, 1e-6)) for s in self.scales]
        return float(np.mean(vals))

class WelchPSDBandMetric(BaseMetric):
    """Welch PSD comparison over [0.5, 40] Hz returning both JSD and MAE."""

    def __init__(
        self,
        name: str = "welch_psd_0_40hz",
        fs: float = 360.0,
        fmin: float = 0.5,
        fmax: float = 40.0,
        channel: int = 0,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.fs = float(fs)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.channel = int(channel)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        _, p_real = welch_band_psd(real_arr, fs=self.fs, channel=self.channel, fmin=self.fmin, fmax=self.fmax)
        _, p_fake = welch_band_psd(fake_arr, fs=self.fs, channel=self.channel, fmin=self.fmin, fmax=self.fmax)
        mean_real = p_real.mean(axis=0)
        mean_fake = p_fake.mean(axis=0)
        mae = float(np.mean(np.abs(mean_real - mean_fake)))
        jsd = jsd_1d(mean_real, mean_fake)
        return {"jsd": jsd, "mae": mae}


class AlphaPrecision(BaseMetric):
    """Approximation of alpha-Precision in feature/waveform space."""

    def __init__(
        self,
        name: str = "alpha_precision",
        alpha: float = 0.95,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> float:
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        x = flatten_samples(real_arr)
        y = flatten_samples(fake_arr)
        center = x.mean(axis=0, keepdims=True)
        real_radii = np.linalg.norm(x - center, axis=1)
        fake_radii = np.linalg.norm(y - center, axis=1)
        threshold = float(np.quantile(real_radii, self.alpha))
        return float(np.mean(fake_radii <= threshold))


class LDSMetric(BaseMetric):
    """Label-free Discriminative Score (LDS) between real and synthetic beats."""

    def __init__(
        self,
        name: str = "lds",
        test_size: float = 0.3,
        max_samples: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(name)
        self.test_size = float(test_size)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples, seed=self.seed)
        n = min(len(real_arr), len(fake_arr))
        if n < 4:
            raise ValueError("LDSMetric requires at least 4 samples per domain")

        x = np.concatenate([flatten_samples(real_arr[:n]), flatten_samples(fake_arr[:n])], axis=0)
        y = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)], axis=0)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=self.test_size, random_state=self.seed, stratify=y
        )
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=self.seed))
        clf.fit(x_tr, y_tr)
        acc = float(accuracy_score(y_te, clf.predict(x_te)))
        # Deviation from random guess (0.5), scaled to [0, 1]
        lds = float(min(1.0, 2.0 * abs(acc - 0.5)))
        return {"lds": lds, "discriminative_acc": acc}


def compute_embedding_frechet(
    real_emb: np.ndarray,
    fake_emb: np.ndarray,
    *,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> float:
    """Compute Frechet distance given pre-extracted real and fake embeddings."""
    r = np.asarray(real_emb, dtype=np.float64)
    f = np.asarray(fake_emb, dtype=np.float64)
    if r.ndim != 2 or f.ndim != 2 or r.shape[1] != f.shape[1]:
        raise ValueError("Embeddings must be 2D arrays with matching feature dimension")
    if max_samples is not None:
        limit = int(max_samples)
        rng = np.random.default_rng(seed)
        if len(r) > limit:
            r = r[rng.permutation(len(r))[:limit]]
        if len(f) > limit:
            f = f[rng.permutation(len(f))[:limit]]
    return frechet_distance(r, f)




class ContextFID(BaseMetric):
    """Fréchet distance between TS2Vec embeddings (Context-FID).

    A TS2Vec encoder is fitted on the real windows with the hierarchical
    contrastive objective from TS2Vec.  Both real and synthetic windows are
    then encoded into a single representation vector (temporal max-pooling)
    and compared with the squared Fréchet distance.

    Args:
        name: Metric key used in reports.
        output_dims: Dimensionality of the TS2Vec representation.
        hidden_dims: Width of the dilated convolution blocks.
        depth: Number of dilated residual blocks.
        device: Torch device string; ``None`` selects CUDA when available.
        batch_size: Batch size used for fitting and encoding.
        fit_iters: Optimiser steps used when fitting on the real validation
            set inside a training run.
        max_samples: Maximum number of windows used for fitting/encoding.
        seed: Seed used for subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable diffusion
        for general time series generation. *ICLR 2024*.
        https://openreview.net/forum?id=4h1apFjO99
        Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B.
        (2022). TS2Vec: Towards universal representation of time series.
        *AAAI 2022*. https://doi.org/10.1609/aaai.v36i8.20881
        Heusel, M., et al. (2017). GANs trained by a two time-scale update
        rule. https://arxiv.org/abs/1706.08500
    """

    def __init__(
        self,
        name: str = "context_fid",
        output_dims: int = 64,
        hidden_dims: int = 32,
        depth: int = 4,
        device: Optional[str] = None,
        batch_size: int = 64,
        fit_iters: int = 50,
        max_samples: int = 256,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the Context-FID metric.

        Args:
            name: Metric key used in reports.
            output_dims: Dimensionality of the learned TS2Vec representation.
            hidden_dims: Width of the dilated convolution blocks.
            depth: Number of dilated residual blocks.
            device: Torch device string; ``None`` selects CUDA when available.
            batch_size: Batch size used for fitting and encoding.
            fit_iters: Optimiser steps used when fitting on the real data.
            max_samples: Maximum number of windows used for fitting/encoding.
            seed: Seed used for subsampling.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, **kwargs)
        self.output_dims = int(output_dims)
        self.hidden_dims = int(hidden_dims)
        self.depth = int(depth)
        self.device = device
        self.batch_size = int(batch_size)
        self.fit_iters = int(fit_iters)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.encoder: Any = None

    def _build_encoder(self, input_dims: int) -> Any:
        """Create a TS2Vec encoder for the given channel count.

        Args:
            input_dims: Number of channels in the input windows.

        Returns:
            An unfitted :class:`src.models.ts2vec.TS2Vec` instance.

        Raises:
            ImportError: If PyTorch or the TS2Vec implementation is missing.
        """
        try:
            from src.models.ts2vec import TS2Vec
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "ContextFID requires PyTorch and src.models.ts2vec"
            ) from exc
        return TS2Vec(
            input_dims=int(input_dims),
            output_dims=self.output_dims,
            hidden_dims=self.hidden_dims,
            depth=self.depth,
            device=self.device,
            batch_size=self.batch_size,
        )

    def fit(
        self,
        real: Any,
        *,
        n_epochs: Optional[int] = None,
        n_iters: Optional[int] = None,
        verbose: bool = False,
    ) -> "ContextFID":
        """Fit the internal TS2Vec encoder on real windows.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            n_epochs: Optional epoch limit forwarded to TS2Vec.
            n_iters: Optional optimiser-step limit forwarded to TS2Vec.
                Defaults to ``fit_iters`` when both limits are omitted.
            verbose: Whether TS2Vec logs the epoch loss.

        Returns:
            This metric instance, enabling chained calls.

        Raises:
            ValueError: If fewer than two windows are supplied.
        """
        arr = as_3d(real, "real")
        if len(arr) < 2:
            raise ValueError("ContextFID needs at least two real windows to fit")
        if len(arr) > self.max_samples:
            rng = np.random.default_rng(self.seed)
            indices = rng.permutation(len(arr))[: self.max_samples]
            arr = arr[indices]
        self.encoder = self._build_encoder(arr.shape[2])
        if n_epochs is None and n_iters is None:
            n_iters = self.fit_iters
        self.encoder.fit(arr, n_epochs=n_epochs, n_iters=n_iters, verbose=verbose)
        return self

    def save(self, path: str | Path) -> Path:
        """Save the fitted encoder state to disk.

        Args:
            path: Destination checkpoint path.

        Returns:
            The destination path.

        Raises:
            RuntimeError: If the metric has not been fitted yet.
        """
        import torch

        if self.encoder is None:
            raise RuntimeError("ContextFID has no encoder; call fit() first")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": 1,
                "output_dims": self.output_dims,
                "hidden_dims": self.hidden_dims,
                "depth": self.depth,
                "net_state_dict": self.encoder.net.state_dict(),
            },
            out,
        )
        return out

    def load(self, path: str | Path, input_dims: int) -> "ContextFID":
        """Load a previously saved encoder state.

        Args:
            path: Checkpoint produced by :meth:`save`.
            input_dims: Number of channels expected by the encoder.

        Returns:
            This metric instance.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
        """
        import torch

        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"ContextFID checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.encoder = self._build_encoder(int(input_dims))
        state = payload.get("net_state_dict", payload)
        self.encoder.net.load_state_dict(state)
        return self

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        encoder: Any = None,
        fit: bool = True,
        checkpoint: Optional[str | Path] = None,
        max_samples: Optional[int] = None,
        n_iters: Optional[int] = None,
    ) -> float:
        """Compute the Fréchet distance between TS2Vec embeddings.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            encoder: Optional pre-fitted TS2Vec-compatible encoder.
            fit: Whether to fit an encoder when none is supplied or cached.
            checkpoint: Optional checkpoint path passed to :meth:`load`.
            max_samples: Optional override for the subsampling limit.
            n_iters: Optional optimiser-step limit when fitting.

        Returns:
            Squared Fréchet distance between the pooled embeddings.  Lower is
            better.

        Raises:
            ValueError: If inputs are too small or shapes do not match.
            RuntimeError: If no encoder is available and ``fit`` is false.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=limit, seed=self.seed
        )
        active = encoder if encoder is not None else self.encoder
        if active is None and checkpoint is not None:
            self.load(checkpoint, input_dims=real_arr.shape[2])
            active = self.encoder
        if active is None:
            if not fit:
                raise RuntimeError(
                    "ContextFID has no encoder; pass encoder, checkpoint or fit=True"
                )
            self.fit(real_arr, n_iters=n_iters)
            active = self.encoder

        real_features = np.asarray(
            active.encode(real_arr, encoding_window="full_series"),
            dtype=np.float64,
        )
        fake_features = np.asarray(
            active.encode(fake_arr, encoding_window="full_series"),
            dtype=np.float64,
        )
        return frechet_distance(real_features, fake_features)


class FED(BaseMetric):
    """Fréchet ECG Distance using a pretrained ECGFounder encoder.

    FED compares real and synthetic windows in the embedding space of a
    pretrained ECG foundation model (ECGFounder/Net1D). Embeddings are the
    global-average-pooled deep features (before the classification head), and
    the score is the squared Fréchet distance between the two embedding
    distributions.

    Args:
        name: Metric key used in reports.
        checkpoint: Path to an ECGFounder checkpoint (``.pth``). Defaults to
            ``artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth``.
        in_channels: Number of ECG leads expected by the encoder.
        n_classes: Number of classes in the pretrained head (needed to load
            the checkpoint); ignored for embedding extraction.
        device: Torch device string; ``None`` selects CUDA when available.
        batch_size: Batch size used for encoding.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed used for subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Li, J., et al. (2024). An Electrocardiogram Foundation Model Built on
            over 10 Million Recordings with External Evaluation across
            Multiple Domains. arXiv:2410.04133.
        Thambawita, V. (2024). *ECGEN-Eval*.
            https://github.com/vlbthambawita/ECGEN-Eval
        Heusel, M., et al. (2017). GANs trained by a two time-scale update
            rule converge to a local Nash equilibrium. NeurIPS 2017.
    """

    def __init__(
        self,
        name: str = "fed",
        checkpoint: Optional[str | Path] = None,
        in_channels: int = 1,
        n_classes: int = 150,
        device: Optional[str] = None,
        batch_size: int = 64,
        max_samples: int = 256,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, **kwargs)
        self.checkpoint = (
            Path(checkpoint)
            if checkpoint is not None
            else Path("src/evaluation/metrics/encoders/fed/1_lead_ECGFounder.pth")
        )
        self.in_channels = int(in_channels)
        self.n_classes = int(n_classes)
        self.device = device
        self.batch_size = int(batch_size)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.encoder: Any = None

    def _resolve_device(self) -> "Any":
        import torch

        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_encoder(self) -> Any:
        from src.models.ecgfounder import build_ecgfounder

        return build_ecgfounder(
            in_channels=self.in_channels, n_classes=self.n_classes
        )

    def load(self, checkpoint: Optional[str | Path] = None) -> "FED":
        """Load a pretrained ECGFounder encoder checkpoint.

        Args:
            checkpoint: Optional checkpoint path override.

        Returns:
            This metric instance.

        Raises:
            FileNotFoundError: If the checkpoint does not exist.
        """
        import torch

        path = Path(checkpoint) if checkpoint is not None else self.checkpoint
        if not path.exists():
            # also try singular 'checkpoint' for convenience
            alt = Path(str(path).replace("src/evalation/metrics/encoders/", "src/evalation/metrics/encoder/"))
            if alt.exists():
                path = alt
            else:
                raise FileNotFoundError(f"FED checkpoint not found: {path}")
        obj = torch.load(path, map_location="cpu", weights_only=False)
        state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
        model = self._build_encoder()
        model.load_state_dict(state, strict=False)
        model.to(self._resolve_device())
        model.eval()
        self.encoder = model
        self.checkpoint = path
        return self

    def _encode(self, data: np.ndarray) -> np.ndarray:
        """Encode windows into ECGFounder deep features.

        Args:
            data: Windows with shape ``(N, T, C)``.

        Returns:
            Feature matrix with shape ``(N, D)``.
        """
        import torch

        if self.encoder is None:
            self.load()
        device = self._resolve_device()
        self.encoder.eval()
        feats: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(data), self.batch_size):
                chunk = np.asarray(
                    data[start : start + self.batch_size], dtype=np.float32
                )
                # (N, T, C) -> (N, C, T)
                x = torch.from_numpy(chunk.transpose(0, 2, 1)).to(device)
                out = self.encoder(x)
                if isinstance(out, (tuple, list)):
                    out = out[1]
                feats.append(out.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(feats, axis=0)

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        checkpoint: Optional[str | Path] = None,
        max_samples: Optional[int] = None,
    ) -> float:
        """Compute FED (Fréchet distance on ECGFounder embeddings).

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            checkpoint: Optional checkpoint path override.
            max_samples: Optional override for subsampling limit.

        Returns:
            Squared Fréchet distance. Lower is better.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(real, fake, max_samples=limit, seed=self.seed)
        if checkpoint is not None or self.encoder is None:
            self.load(checkpoint)
        real_features = self._encode(real_arr)
        fake_features = self._encode(fake_arr)
        return frechet_distance(real_features, fake_features)


class ACF(BaseMetric):
    """Autocorrelation-function distance.

    The metric compares the normalized autocorrelation curves of real and
    synthetic windows.  Autocorrelation captures periodicity and beat-to-beat
    regularity without requiring R-peak annotations.

    Args:
        name: Metric key used in reports.
        max_lag: Maximum lag in samples; defaults to ``T // 4``.
        distance: ``"mae"`` or ``"mse"`` distance between mean ACF curves.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).
        *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval
    """

    def __init__(
        self,
        name: str = "acf",
        max_lag: Optional[int] = None,
        distance: str = "mae",
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the ACF metric.

        Args:
            name: Metric key used in reports.
            max_lag: Maximum lag in samples; defaults to ``T // 4``.
            distance: ``"mae"`` or ``"mse"``.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling.
            **kwargs: Extra configuration stored on the instance.

        Raises:
            ValueError: If ``distance`` is not supported.
        """
        super().__init__(name, max_lag=max_lag, distance=distance, **kwargs)
        if distance not in {"mae", "mse"}:
            raise ValueError("distance must be 'mae' or 'mse'")
        self.max_lag = max_lag
        self.distance = distance
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute_curves(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return mean ACF curves for real and synthetic windows.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            Tuple of mean ACF curves, each with shape ``(max_lag + 1,)``.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=limit, seed=self.seed
        )
        real_acf = autocorrelation(real_arr, max_lag=self.max_lag).mean(axis=0)
        fake_acf = autocorrelation(fake_arr, max_lag=self.max_lag).mean(axis=0)
        return real_acf, fake_acf

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> float:
        """Compute the distance between mean autocorrelation curves.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            Mean absolute or squared error between the curves.  Lower is
            better.
        """
        real_acf, fake_acf = self.compute_curves(
            real, fake, max_samples=max_samples
        )
        diff = real_acf - fake_acf
        if self.distance == "mse":
            return float(np.mean(diff**2))
        return float(np.mean(np.abs(diff)))


class PSD(BaseMetric):
    """Power-spectral-density distance.

    Args:
        name: Metric key used in reports.
        fs: Sampling frequency in Hz.
        channel: Channel used for the spectrum.
        normalize: Whether to normalize each PSD to a probability
            distribution before comparison.  This isolates spectral shape
            from overall amplitude.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Welch, P. D. (1967). The use of fast Fourier transform for the
        estimation of power spectra. *IEEE Transactions on Audio and
        Electroacoustics*, 15(2), 70-73.
        https://doi.org/10.1109/TAU.1967.1161901
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval/blob/main/ecgen_eval/metrics/psd.py
    """

    def __init__(
        self,
        name: str = "psd",
        fs: float = 360.0,
        channel: int = 0,
        normalize: bool = True,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the PSD metric.

        Args:
            name: Metric key used in reports.
            fs: Sampling frequency in Hz.
            channel: Channel used for the spectrum.
            normalize: Whether to normalize each PSD to a probability
                distribution before comparison.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, fs=fs, channel=channel, normalize=normalize, **kwargs)
        self.fs = float(fs)
        self.channel = int(channel)
        self.normalize = bool(normalize)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute_curves(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return frequency axis and mean PSD curves.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            Tuple ``(freqs, real_psd, fake_psd)``.  PSD curves are averaged
            over samples after optional per-sample normalization.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=limit, seed=self.seed
        )
        freqs, real_psd = power_spectral_density(
            real_arr, fs=self.fs, channel=self.channel
        )
        _, fake_psd = power_spectral_density(
            fake_arr, fs=self.fs, channel=self.channel
        )
        if self.normalize:
            real_psd = real_psd / np.maximum(
                real_psd.sum(axis=1, keepdims=True), 1e-12
            )
            fake_psd = fake_psd / np.maximum(
                fake_psd.sum(axis=1, keepdims=True), 1e-12
            )
        return freqs, real_psd.mean(axis=0), fake_psd.mean(axis=0)

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> float:
        """Compute the mean absolute PSD difference.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            Mean absolute difference between the PSD curves.  Lower is
            better.
        """
        _, real_psd, fake_psd = self.compute_curves(
            real, fake, max_samples=max_samples
        )
        return float(np.mean(np.abs(real_psd - fake_psd)))


class FFTMAE(BaseMetric):
    """Mean absolute error between mean FFT magnitude spectra.

    This is the metric used by ECGEN-Eval to compare the average spectral
    envelope of real and synthetic ECG.  It is cheap enough to run at every
    validation step.

    Args:
        name: Metric key used in reports.
        channel: Channel used for the spectrum.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval
    """

    def __init__(
        self,
        name: str = "fft_mae",
        channel: int = 0,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the FFT-MAE metric.

        Args:
            name: Metric key used in reports.
            channel: Channel used for the spectrum.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, channel=channel, **kwargs)
        self.channel = int(channel)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> float:
        """Compute the mean absolute spectral-magnitude error.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            Mean absolute difference between the two mean magnitude spectra.
            Lower is better.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=limit, seed=self.seed
        )
        _, real_mag = mean_fft_magnitude(real_arr, channel=self.channel)
        _, fake_mag = mean_fft_magnitude(fake_arr, channel=self.channel)
        return float(np.mean(np.abs(real_mag - fake_mag)))


class RMSE(BaseMetric):
    """Root-mean-square error between real and synthetic windows.

    Pair-level RMSE is not meaningful when synthetic windows are not matched
    one-to-one with real windows.  The default ``"nearest"`` mode therefore
    matches every synthetic window with its nearest real window in waveform
    space before computing RMSE, following the nearest-neighbour convention
    used in synthetic-signal evaluation.

    Args:
        name: Metric key used in reports.
        mode: ``"nearest"``, ``"pair"`` or ``"mean"``.  ``"mean"`` compares
            the average real and synthetic waveforms.
        max_samples: Maximum number of windows sampled from each side.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval
    """

    def __init__(
        self,
        name: str = "rmse",
        mode: str = "nearest",
        max_samples: int = 256,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the RMSE metric.

        Args:
            name: Metric key used in reports.
            mode: ``"nearest"``, ``"pair"`` or ``"mean"``.
            max_samples: Maximum number of windows sampled from each side.
            seed: Seed controlling subsampling.
            **kwargs: Extra configuration stored on the instance.

        Raises:
            ValueError: If ``mode`` is not supported.
        """
        super().__init__(name, mode=mode, **kwargs)
        if mode not in {"nearest", "pair", "mean"}:
            raise ValueError("mode must be 'nearest', 'pair' or 'mean'")
        self.mode = mode
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(
        self,
        real: Any,
        fake: Any,
        *,
        max_samples: Optional[int] = None,
    ) -> float:
        """Compute RMSE under the configured matching strategy.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.
            max_samples: Optional override for the subsampling limit.

        Returns:
            RMSE value.  Identical inputs return ``0.0``.

        Raises:
            ValueError: If the shapes are incompatible.
        """
        limit = self.max_samples if max_samples is None else int(max_samples)
        real_arr, fake_arr = as_pair(
            real, fake, max_samples=limit, seed=self.seed
        )
        if self.mode == "mean":
            return float(np.sqrt(np.mean((real_arr.mean(0) - fake_arr.mean(0)) ** 2)))

        if self.mode == "pair":
            n = min(len(real_arr), len(fake_arr))
            return float(
                np.sqrt(np.mean((real_arr[:n] - fake_arr[:n]) ** 2))
            )

        # Nearest-neighbour pairing in flattened waveform space.
        x = flatten_samples(real_arr)
        y = flatten_samples(fake_arr)
        dists = pairwise_sq_dists(y, x)
        nearest = np.argmin(dists, axis=1)
        errors = (fake_arr - real_arr[nearest]) ** 2
        return float(np.sqrt(np.mean(errors)))


class DTW(BaseMetric):
    """Dynamic time warping distance between matched windows.

    Args:
        name: Metric key used in reports.
        max_samples: Maximum number of windows compared.
        **kwargs: Extra configuration stored on the instance.

    References:
        Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm
        optimization for spoken word recognition. *IEEE Transactions on
        Acoustics, Speech, and Signal Processing*, 26(1), 43-49.
        https://doi.org/10.1109/TASSP.1978.1163055
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval/blob/main/ecgen_eval/metrics/dtw.py
    """

    def __init__(
        self,
        name: str = "dtw",
        max_samples: int = 64,
        **kwargs: Any,
    ) -> None:
        """Configure the DTW metric.

        Args:
            name: Metric key used in reports.
            max_samples: Maximum number of windows compared.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, max_samples=max_samples, **kwargs)
        self.max_samples = int(max_samples)

    def compute(self, real: Any, fake: Any) -> float:
        """Compute the mean normalized DTW distance.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.

        Returns:
            Mean normalized DTW distance over matched pairs.  Lower is
            better.

        Raises:
            ImportError: If the optional ``dtw-python`` package is missing.
        """
        try:
            from dtw import dtw
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("DTW requires the 'dtw-python' package") from exc
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples)
        n = min(len(real_arr), len(fake_arr))
        values = [
            float(
                dtw(
                    real_arr[i, :, 0],
                    fake_arr[i, :, 0],
                    distance_only=True,
                ).normalizedDistance
            )
            for i in range(n)
        ]
        return float(np.mean(values))


class PearsonCorrelation(BaseMetric):
    """Pearson correlation between matched real and synthetic windows.

    Args:
        name: Metric key used in reports.
        max_samples: Maximum number of windows compared.
        **kwargs: Extra configuration stored on the instance.

    References:
        Pearson, K. (1895). Notes on regression and inheritance in the case
        of two parents. *Proceedings of the Royal Society of London*, 58,
        240-242.
        Thambawita, V. (2024). *ECGEN-Eval*.
        https://github.com/vlbthambawita/ECGEN-Eval/blob/main/ecgen_eval/metrics/pearson.py
    """

    def __init__(
        self,
        name: str = "pearson",
        max_samples: int = 256,
        **kwargs: Any,
    ) -> None:
        """Configure the Pearson correlation metric.

        Args:
            name: Metric key used in reports.
            max_samples: Maximum number of windows compared.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, max_samples=max_samples, **kwargs)
        self.max_samples = int(max_samples)

    def compute(self, real: Any, fake: Any) -> float:
        """Compute mean Pearson correlation over matched windows.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.

        Returns:
            Mean correlation in ``[-1, 1]``.  Higher is better.
        """
        real_arr, fake_arr = as_pair(real, fake, max_samples=self.max_samples)
        n = min(len(real_arr), len(fake_arr))
        x = real_arr[:n].reshape(n, -1)
        y = fake_arr[:n].reshape(n, -1)
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        denom = np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
        valid = denom > 1e-12
        if not valid.any():
            return 0.0
        corr = (x * y).sum(axis=1)[valid] / denom[valid]
        return float(np.mean(corr))


class PrecisionRecall(BaseMetric):
    """Precision, recall, density and coverage for synthetic ECG.

    Args:
        name: Metric key used in reports.
        nearest_k: Number of nearest neighbours used by PRDC.
        max_samples: Maximum number of windows compared.
        seed: Seed controlling subsampling.
        **kwargs: Extra configuration stored on the instance.

    References:
        Kynkäänniemi, T., Karras, T., Laine, S., Lehtinen, J., & Aila, T.
        (2019). Improved precision and recall metric for assessing generative
        models. *NeurIPS 2019*. https://arxiv.org/abs/1904.06991
        Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., & Yoo, J. (2020).
        Reliable fidelity and diversity metrics for generative models.
        *ICML 2020*. https://arxiv.org/abs/2002.09797
        https://github.com/clovaai/generative-evaluation-prdc
    """

    def __init__(
        self,
        name: str = "precision_recall",
        nearest_k: int = 5,
        max_samples: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Configure the PRDC metric.

        Args:
            name: Metric key used in reports.
            nearest_k: Number of nearest neighbours used by PRDC.
            max_samples: Maximum number of windows compared.
            seed: Seed controlling subsampling.
            **kwargs: Extra configuration stored on the instance.
        """
        super().__init__(name, nearest_k=nearest_k, **kwargs)
        self.nearest_k = int(nearest_k)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

    def compute(self, real: Any, fake: Any) -> dict[str, float]:
        """Compute the four PRDC manifold statistics.

        Args:
            real: Real windows with shape ``(N, T, C)``.
            fake: Synthetic windows with the same ``T`` and ``C``.

        Returns:
            Dictionary with ``precision``, ``recall``, ``density`` and
            ``coverage``.

        Raises:
            ValueError: If fewer than ``nearest_k + 1`` samples are available.
        """
        from sklearn.neighbors import NearestNeighbors

        real_arr, fake_arr = as_pair(
            real, fake, max_samples=self.max_samples, seed=self.seed
        )
        x = flatten_samples(real_arr)
        y = flatten_samples(fake_arr)
        if min(len(x), len(y)) <= self.nearest_k:
            raise ValueError(
                f"PRDC needs more than nearest_k={self.nearest_k} samples"
            )

        real_nn = NearestNeighbors(n_neighbors=self.nearest_k + 1).fit(x)
        fake_nn = NearestNeighbors(n_neighbors=self.nearest_k + 1).fit(y)
        real_dist = real_nn.kneighbors(x, return_distance=True)[0][:, -1]
        fake_dist = fake_nn.kneighbors(y, return_distance=True)[0][:, -1]
        dist_real_fake = NearestNeighbors(n_neighbors=1).fit(x).kneighbors(
            y, return_distance=True
        )[0][:, 0]

        # ``dist_real_fake`` has shape (N_fake, N_real).
        inside_real_ball = dist_real_fake < real_dist[np.newaxis, :]
        inside_fake_ball = dist_real_fake < fake_dist[:, np.newaxis]
        precision = float(inside_real_ball.any(axis=1).mean())
        recall = float(inside_fake_ball.any(axis=0).mean())
        density = float((1.0 / self.nearest_k) * inside_real_ball.sum(axis=1).mean())
        coverage = float((dist_real_fake.min(axis=0) < real_dist).mean())
        return {
            "precision": precision,
            "recall": recall,
            "density": density,
            "coverage": coverage,
        }
