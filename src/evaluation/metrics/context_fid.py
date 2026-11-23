"""Pretrained Context-FID metric for ECG evaluation.

The original Context-FID implementation fitted a fresh TS2Vec encoder on the
real series at every call, which made per-epoch / per-checkpoint evaluation
expensive and non-reproducible. This module separates the expensive ``fit``
step from the cheap ``score`` step:

1. :meth:`ContextFID.fit` learns a TS2Vec encoder on real ECG windows once and
   stores the reference Gaussian statistics (mean and covariance) of the
   resulting embeddings.
2. :meth:`ContextFID.save` writes the encoder state and those statistics to a
   single checkpoint on disk.
3. :meth:`ContextFID.load` restores them, and :meth:`ContextFID.score` only
   encodes the incoming (synthetic) ECG windows and evaluates the Frechet
   distance against the cached reference -- no re-fitting on every run.

Following standard FID practice, the reference statistics are fixed at fit
time so that scores stay comparable across evaluation runs. Callers that need
statistics for a different real split can pass ``real`` with
``recompute_reference=True``; the pretrained encoder is reused, only the
statistics are refreshed (still no training).

Note (Vietnamese): Huan luyen TS2Vec mot lan tren ECG that, luu encoder va
thong ke tham chieu; cac lan danh gia sau chi load checkpoint va tinh FID.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from scipy.linalg import sqrtm

from src.models.ts2vec import TS2Vec
from src.utils.evaluation import _as_3d
from src.utils.logging_utils import log

DEFAULT_CONTEXT_FID_PATH = Path("artifacts/context_fid/ts2vec_ecg.pt")
"""Default location of the pretrained Context-FID checkpoint."""

_CHECKPOINT_FORMAT = 1


def _feature_statistics(
    features: np.ndarray, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the mean and regularised covariance of embedding features.

    Args:
        features: Feature matrix with shape ``(N, D)``.
        eps: Diagonal stabiliser added to the covariance.

    Returns:
        Tuple ``(mu, sigma)`` with shapes ``(D,)`` and ``(D, D)``.

    Raises:
        ValueError: If ``features`` is empty.
    """
    values = np.asarray(features, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("Context-FID features must be a non-empty 2-D array.")

    n_features = values.shape[1]
    mu = values.mean(axis=0)
    if len(values) > 1:
        sigma = np.atleast_2d(np.cov(values, rowvar=False))
    else:
        sigma = np.zeros((n_features, n_features), dtype=np.float64)
    sigma = sigma + np.eye(n_features, dtype=np.float64) * eps
    return mu, sigma


def _frechet_from_statistics(
    mu_real: np.ndarray,
    sigma_real: np.ndarray,
    mu_fake: np.ndarray,
    sigma_fake: np.ndarray,
) -> float:
    """Squared Frechet distance between two cached Gaussian distributions.

    Args:
        mu_real: Reference mean with shape ``(D,)``.
        sigma_real: Reference covariance with shape ``(D, D)``.
        mu_fake: Candidate mean with shape ``(D,)``.
        sigma_fake: Candidate covariance with shape ``(D, D)``.

    Returns:
        Non-negative squared Frechet distance.

    Raises:
        ValueError: If the feature dimensions disagree.
    """
    mu_real = np.asarray(mu_real, dtype=np.float64).reshape(-1)
    mu_fake = np.asarray(mu_fake, dtype=np.float64).reshape(-1)
    sigma_real = np.atleast_2d(np.asarray(sigma_real, dtype=np.float64))
    sigma_fake = np.atleast_2d(np.asarray(sigma_fake, dtype=np.float64))
    if mu_real.shape != mu_fake.shape:
        raise ValueError(
            "Real and synthetic embedding dimensions differ: "
            f"{mu_real.shape[0]} vs {mu_fake.shape[0]}."
        )

    diff = mu_real - mu_fake
    cov_mean, _ = sqrtm(sigma_real @ sigma_fake, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    value = float(
        diff @ diff + np.trace(sigma_real + sigma_fake - 2.0 * cov_mean)
    )
    return float(max(0.0, value))


@dataclass
class ContextFID:
    """Reusable Context-FID scorer backed by a pretrained TS2Vec encoder.

    Attributes:
        encoder: Fitted :class:`~src.models.ts2vec.TS2Vec` instance.
        mu_real: Cached mean of reference embeddings.
        sigma_real: Cached covariance of reference embeddings.
        config: Hyperparameters needed to rebuild the encoder.
        metadata: Fit details (sample count, seed, sequence shape, ...).
        checkpoint_path: File the scorer was loaded from, when applicable.
    """

    encoder: Any
    mu_real: np.ndarray
    sigma_real: np.ndarray
    config: Dict[str, Any]
    metadata: Dict[str, Any]
    checkpoint_path: Optional[Path] = None

    @classmethod
    def fit(
        cls,
        real: np.ndarray,
        *,
        output_dims: int = 320,
        hidden_dims: int = 64,
        depth: int = 10,
        n_epochs: Optional[int] = None,
        n_iters: Optional[int] = None,
        batch_size: int = 16,
        lr: float = 1e-3,
        temporal_unit: int = 0,
        device: Optional[str] = None,
        eps: float = 1e-6,
        seed: int = 42,
    ) -> "ContextFID":
        """Fit the context encoder once and cache real-data statistics.

        Args:
            real: Real ECG windows with shape ``(N, T, C)``.
            output_dims: TS2Vec embedding dimension.
            hidden_dims: TS2Vec hidden dimension.
            depth: Number of TS2Vec residual blocks.
            n_epochs: Number of training epochs.
            n_iters: Alternative optimiser-step cap.
            batch_size: Batch size for fitting and encoding.
            lr: TS2Vec learning rate.
            temporal_unit: Smallest temporal unit used by TS2Vec.
            device: Torch device; defaults to CUDA when available.
            eps: Covariance diagonal stabiliser.
            seed: Random seed for NumPy and torch.

        Returns:
            A scorer holding the fitted encoder and reference statistics.

        Raises:
            ValueError: If ``real`` is empty.
        """
        real = _as_3d(real, "real")
        if len(real) == 0:
            raise ValueError("Context-FID requires at least one real ECG window.")

        np.random.seed(int(seed))
        torch.manual_seed(int(seed))

        encoder = TS2Vec(
            input_dims=int(real.shape[-1]),
            output_dims=int(output_dims),
            hidden_dims=int(hidden_dims),
            depth=int(depth),
            device=device,
            lr=float(lr),
            batch_size=int(batch_size),
            temporal_unit=int(temporal_unit),
        )
        losses = encoder.fit(
            real, n_epochs=n_epochs, n_iters=n_iters, verbose=False
        )
        embeddings = cls._encode(encoder, real, batch_size=batch_size)
        mu_real, sigma_real = _feature_statistics(embeddings, eps=eps)

        config: Dict[str, Any] = {
            "input_dims": int(real.shape[-1]),
            "output_dims": int(output_dims),
            "hidden_dims": int(hidden_dims),
            "depth": int(depth),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "temporal_unit": int(temporal_unit),
            "eps": float(eps),
            "seed": int(seed),
        }
        metadata: Dict[str, Any] = {
            "n_real": int(len(real)),
            "seq_len": int(real.shape[1]),
            "feature_dim": int(mu_real.shape[0]),
            "ts2vec_epochs": int(len(losses)),
            "ts2vec_final_loss": float(losses[-1]) if losses else None,
        }
        log(
            "context_fid",
            f"Fitted TS2Vec on {len(real)} ECG windows "
            f"(dim={config['output_dims']}, epochs={len(losses)}).",
        )
        return cls(
            encoder=encoder,
            mu_real=mu_real,
            sigma_real=sigma_real,
            config=config,
            metadata=metadata,
        )

    @staticmethod
    def _encode(encoder: Any, data: np.ndarray, batch_size: int) -> np.ndarray:
        """Encode whole series into fixed-length context embeddings."""
        data = _as_3d(data, "data")
        encoded = encoder.encode(
            data, encoding_window="full_series", batch_size=int(batch_size)
        )
        return np.asarray(encoded, dtype=np.float64)

    def encode(self, data: np.ndarray) -> np.ndarray:
        """Encode ECG windows with the pretrained context encoder.

        Args:
            data: ECG windows with shape ``(N, T, C)`` or ``(N, T)``.

        Returns:
            Embeddings with shape ``(N, D)``.
        """
        return self._encode(
            self.encoder, data, batch_size=int(self.config["batch_size"])
        )

    def save(self, path: Union[str, Path] = DEFAULT_CONTEXT_FID_PATH) -> Path:
        """Persist the encoder state and reference statistics in one file.

        Args:
            path: Destination ``.pt`` checkpoint. Parent directories are
                created when missing.

        Returns:
            Resolved checkpoint path.
        """
        checkpoint = Path(path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

        state = {
            key: value.detach().cpu()
            for key, value in self.encoder.net.module.state_dict().items()
        }
        payload: Dict[str, Any] = {
            "format_version": _CHECKPOINT_FORMAT,
            "config": dict(self.config),
            "encoder_state": state,
            "mu_real": torch.from_numpy(np.asarray(self.mu_real, dtype=np.float64)),
            "sigma_real": torch.from_numpy(
                np.asarray(self.sigma_real, dtype=np.float64)
            ),
            "metadata": dict(self.metadata),
        }
        torch.save(payload, checkpoint)
        log("context_fid", f"Saved pretrained Context-FID to {checkpoint}")
        return checkpoint.resolve()

    @classmethod
    def load(
        cls,
        path: Union[str, Path] = DEFAULT_CONTEXT_FID_PATH,
        *,
        device: Optional[str] = None,
    ) -> "ContextFID":
        """Restore a scorer from a checkpoint written by :meth:`save`.

        Args:
            path: Checkpoint path.
            device: Torch device override; the checkpoint never stores one.

        Returns:
            Restored scorer with no re-fitting required.

        Raises:
            FileNotFoundError: If the checkpoint does not exist.
            ValueError: If the checkpoint format is unsupported.
        """
        checkpoint = Path(path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Context-FID checkpoint not found: {checkpoint}")

        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - torch < 2.0 fallback
            payload = torch.load(checkpoint, map_location="cpu")

        version = int(payload.get("format_version", 0))
        if version != _CHECKPOINT_FORMAT:
            raise ValueError(
                f"Unsupported Context-FID checkpoint format {version}, "
                f"expected {_CHECKPOINT_FORMAT}: {checkpoint}"
            )

        config = dict(payload["config"])
        encoder = TS2Vec(
            input_dims=int(config["input_dims"]),
            output_dims=int(config["output_dims"]),
            hidden_dims=int(config["hidden_dims"]),
            depth=int(config["depth"]),
            device=device,
            lr=float(config["lr"]),
            batch_size=int(config["batch_size"]),
            temporal_unit=int(config["temporal_unit"]),
        )
        state = payload["encoder_state"]
        encoder.net.module.load_state_dict(state)
        encoder._net.load_state_dict(state)
        encoder.net.update_parameters(encoder._net)

        scorer = cls(
            encoder=encoder,
            mu_real=np.asarray(payload["mu_real"], dtype=np.float64),
            sigma_real=np.asarray(payload["sigma_real"], dtype=np.float64),
            config=config,
            metadata=dict(payload.get("metadata", {})),
            checkpoint_path=checkpoint.resolve(),
        )
        log("context_fid", f"Loaded pretrained Context-FID from {checkpoint}")
        return scorer

    def score(
        self,
        fake: np.ndarray,
        *,
        real: Optional[np.ndarray] = None,
        recompute_reference: bool = False,
        eps: Optional[float] = None,
        return_details: bool = False,
    ) -> Union[float, Dict[str, Any]]:
        """Compute Context-FID against the cached reference distribution.

        Args:
            fake: Synthetic ECG windows with shape ``(M, T, C)``.
            real: Optional real windows, used only when
                ``recompute_reference=True``.
            recompute_reference: Refresh reference statistics from ``real``
                using the pretrained encoder (no training involved).
            eps: Optional override of the covariance stabiliser stored at fit
                time.
            return_details: Return metadata alongside the score.

        Returns:
            Squared Frechet distance, or a dictionary with ``context_fid``,
            ``embedding_dim``, ``n_real``, ``n_synthetic``, ``reference`` and
            ``checkpoint`` when ``return_details`` is true.

        Raises:
            ValueError: If ``real`` is missing when requested, or if the input
                channel count differs from the fitted encoder.
        """
        fake = _as_3d(fake, "fake")
        expected_channels = int(self.config["input_dims"])
        if fake.shape[-1] != expected_channels:
            raise ValueError(
                "Synthetic ECG has "
                f"{fake.shape[-1]} channel(s) but the pretrained Context-FID "
                f"encoder expects {expected_channels}. Refit or load a matching "
                "checkpoint."
            )
        if len(fake) == 0:
            return float("nan")

        eps_val = float(self.config.get("eps", 1e-6) if eps is None else eps)
        if recompute_reference:
            if real is None:
                raise ValueError(
                    "real is required when recompute_reference=True."
                )
            real_embeddings = self.encode(real)
            mu_real, sigma_real = _feature_statistics(real_embeddings, eps=eps_val)
            reference = "recomputed"
            n_real = int(len(real_embeddings))
        else:
            mu_real = self.mu_real
            sigma_real = self.sigma_real
            reference = "cached"
            n_real = int(self.metadata.get("n_real", 0))

        fake_embeddings = self.encode(fake)
        mu_fake, sigma_fake = _feature_statistics(fake_embeddings, eps=eps_val)
        score = _frechet_from_statistics(mu_real, sigma_real, mu_fake, sigma_fake)

        if return_details:
            return {
                "context_fid": float(score),
                "embedding_dim": int(mu_fake.shape[0]),
                "n_real": n_real,
                "n_synthetic": int(len(fake_embeddings)),
                "reference": reference,
                "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            }
        return float(score)


__all__ = ["ContextFID", "DEFAULT_CONTEXT_FID_PATH"]
