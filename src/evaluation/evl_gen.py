"""Generation evaluation for training and post-training reports.

The training loop calls :func:`evaluate_training_step` periodically.  It
generates a small batch of synthetic windows, computes the fast fidelity,
diversity and clinical metrics, optionally draws diagnostic figures, and
returns a flat dictionary of finite scalar values that TensorBoard and the
checkpoint selector can consume directly.

The post-training entry point :func:`evaluate_generation` runs the same metric
suite plus optional Context-FID, saves every figure and writes a JSON report.

References
----------
Sikder, F., Ramachandranpillai, R., & Heintz, F. (2025). TransFusion:
    Generating long, high fidelity time series using diffusion models with
    transformers. https://arxiv.org/abs/2502.08671
Thambawita, V. (2024). *ECGEN-Eval*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch

from .metrics.clinical_validity import ClinicalIntervals
from .metrics.diversity import DensityCoverage, DiscriminativeScore, SpectralEntropy
from .metrics.fidelity import (
    ACF,
    DTW,
    FED,
    FFTMAE,
    MMD,
    PSD,
    RMSE,
    ContextFID,
    PearsonCorrelation,
    PrecisionRecall,
)
from .metrics.mathematical_primitives import KSTest
from .metrics.utils import flatten_metrics


def _extract_batch_tensor(batch: Any, channel_first: bool = True) -> torch.Tensor:
    """Extract a signal tensor from a loader batch.

    Args:
        batch: A tensor, a tuple/list whose first item is the signal, or a
            mapping containing ``x``, ``signal`` or ``data``.
        channel_first: Whether the temporal axis is the last dimension after
            extraction.  When true, ``(B, C, L)`` batches are transposed to
            ``(B, L, C)``.

    Returns:
        A floating-point tensor with shape ``(B, L, C)``.

    Raises:
        ValueError: If the batch does not contain a tensor-like signal.
    """
    if isinstance(batch, (tuple, list)):
        value = batch[0]
    elif isinstance(batch, dict):
        value = batch.get("x", batch.get("signal", batch.get("data")))
    else:
        value = batch
    if value is None:
        raise ValueError("Could not find a signal tensor in the batch")
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.detach().float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(1)
    if tensor.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D signal batch, got {tuple(tensor.shape)}")
    if channel_first:
        tensor = tensor.transpose(1, 2)
    return tensor.contiguous()


@torch.no_grad()
def collect_real_windows(
    loader: Iterable[Any],
    device: str | torch.device = "cpu",
    max_samples: int = 250,
    channel_first: bool = True,
) -> np.ndarray:
    """Collect real windows from a data loader.

    Args:
        loader: Iterable yielding batches accepted by
            :func:`_extract_batch_tensor`.
        device: Device used while reading batches; tensors are moved back to
            CPU before conversion.
        max_samples: Maximum number of windows returned.
        channel_first: Whether loader batches are channel-first.

    Returns:
        Array with shape ``(N, T, C)`` and ``N <= max_samples``.

    Raises:
        ValueError: If the loader yields no windows or ``max_samples`` is not
            positive.
    """
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    collected: list[np.ndarray] = []
    total = 0
    for batch in loader:
        signal = _extract_batch_tensor(batch, channel_first=channel_first)
        if total >= max_samples:
            break
        take = min(len(signal), max_samples - total)
        collected.append(signal[:take].detach().cpu().numpy())
        total += take
    if not collected:
        raise ValueError("The loader yielded no windows")
    return np.concatenate(collected, axis=0).astype(np.float64)


def _to_numpy_windows(tensor: Any) -> np.ndarray:
    """Convert a channel-first tensor to an ``(N, T, C)`` NumPy array.

    Args:
        tensor: Tensor or array with shape ``(N, C, T)``.

    Returns:
        Array with shape ``(N, T, C)``.

    Raises:
        ValueError: If the input is not three-dimensional.
    """
    arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {arr.shape}")
    return np.transpose(arr, (0, 2, 1)).astype(np.float64)


@torch.no_grad()
def _diffusion_loss(
    diffusion: Any,
    real: np.ndarray,
    device: str | torch.device,
    batch_size: int = 64,
) -> float:
    """Compute the mean diffusion loss on real windows.

    Args:
        diffusion: Callable diffusion module returning a scalar loss.
        real: Real windows with shape ``(N, T, C)``.
        device: Torch device used for the forward pass.
        batch_size: Number of windows per forward pass.

    Returns:
        Sample-weighted mean loss.  Returns ``nan`` when ``real`` is empty.
    """
    if len(real) == 0:
        return float("nan")
    total_loss = 0.0
    total = 0
    for start in range(0, len(real), batch_size):
        chunk = torch.from_numpy(real[start : start + batch_size]).float()
        chunk = chunk.permute(0, 2, 1).to(device)
        loss = diffusion(chunk)
        total_loss += float(loss.detach().item()) * len(chunk)
        total += len(chunk)
    return total_loss / max(total, 1)


def compute_generation_metrics(
    real: Any,
    fake: Any,
    *,
    fs: float = 360.0,
    context_fid_checkpoint: Optional[str | Path] = None,
    context_fid_metric: Optional[ContextFID] = None,
    fit_context_fid: bool = False,
    context_fid_iters: int = 30,
    fed_checkpoint: Optional[str | Path] = None,
    fed_metric: Optional[FED] = None,
    clinical_max_samples: int = 50,
    max_samples: int = 250,
    seed: int = 42,
    include_pearson: bool = True,
    include_prdc: bool = True,
    include_density_coverage: bool = True,
    include_discriminative: bool = True,
    include_dtw: bool = False,
) -> dict[str, float]:
    """Compute the generation metric suite.

    Args:
        real: Real windows with shape ``(N, T, C)``.
        fake: Synthetic windows with the same ``T`` and ``C``.
        fs: Sampling frequency in Hz.
        context_fid_checkpoint: Optional pretrained Context-FID checkpoint.
        context_fid_metric: Optional fitted :class:`ContextFID` instance that
            is reused across calls.
        fit_context_fid: Fit a lightweight TS2Vec encoder when no checkpoint
            or fitted metric is supplied.
        context_fid_iters: Optimiser steps used when fitting Context-FID on
            the fly.
        fed_checkpoint: Optional pretrained ECGFounder checkpoint for FED.
            Defaults to ``artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth``
            when present.
        fed_metric: Optional pre-loaded :class:`FED` instance.
        clinical_max_samples: Number of windows used for clinical statistics.
        max_samples: Maximum number of windows used by the fidelity metrics.
        seed: Seed forwarded to subsampling and Context-FID.
        include_pearson: Whether to compute Pearson correlation (cheap).
        include_prdc: Whether to compute PRDC precision/recall/density/coverage.
        include_density_coverage: Whether to compute density and coverage.
        include_discriminative: Whether to compute the discriminative score.
        include_dtw: Whether to compute DTW (slow; requires ``dtw-python``).

    Returns:
        Flat dictionary mapping metric names to finite floats.  Nested metrics
        use ``"/"`` in their keys.  Context-FID is only included when it can
        be computed. Optional metrics are skipped when unavailable.

    Raises:
        ValueError: If the input arrays are empty or have incompatible shapes.
    """
    real_arr = np.asarray(real, dtype=np.float64)
    fake_arr = np.asarray(fake, dtype=np.float64)
    if real_arr.ndim != 3 or fake_arr.ndim != 3:
        raise ValueError("real and fake must both have shape (N, T, C)")
    if real_arr.shape[1:] != fake_arr.shape[1:]:
        raise ValueError("real and fake must share the same T and C")

    metrics: dict[str, Any] = {
        "mmd": MMD(max_samples=max_samples, seed=seed).compute(real_arr, fake_arr),
        "acf": ACF(max_samples=max_samples, seed=seed).compute(real_arr, fake_arr),
        "psd": PSD(fs=fs, max_samples=max_samples, seed=seed).compute(
            real_arr, fake_arr
        ),
        "fft_mae": FFTMAE(max_samples=max_samples, seed=seed).compute(
            real_arr, fake_arr
        ),
        "rmse": RMSE(max_samples=max_samples, seed=seed).compute(real_arr, fake_arr),
        "ks_test": KSTest(max_samples=max_samples, seed=seed).compute(
            real_arr, fake_arr
        ),
        "spectral_entropy": SpectralEntropy(
            fs=fs, max_samples=max_samples, seed=seed
        ).compute(fake_arr),
        "clinical_intervals": ClinicalIntervals(
            fs=fs, max_samples=clinical_max_samples
        ).compute(real_arr, fake_arr),
    }

    if include_pearson:
        metrics["pearson"] = PearsonCorrelation(max_samples=max_samples).compute(
            real_arr, fake_arr
        )

    if include_prdc:
        try:
            metrics["prdc"] = PrecisionRecall(
                max_samples=max_samples, seed=seed
            ).compute(real_arr, fake_arr)
        except Exception:
            # PRDC depends on sklearn and enough samples; skip if unavailable.
            pass

    if include_density_coverage:
        try:
            metrics["density_coverage"] = DensityCoverage(
                max_samples=max_samples, seed=seed
            ).compute(real_arr, fake_arr)
        except Exception:
            pass

    if include_discriminative:
        try:
            metrics["discriminative_score"] = DiscriminativeScore(
                max_samples=max_samples, seed=seed
            ).compute(real_arr, fake_arr)
        except Exception:
            pass

    if include_dtw:
        try:
            metrics["dtw"] = DTW(max_samples=min(max_samples, 64)).compute(
                real_arr, fake_arr
            )
        except Exception:
            # dtw-python is optional.
            pass

    if context_fid_metric is not None:
        metrics["context_fid"] = context_fid_metric.compute(real_arr, fake_arr)
    elif context_fid_checkpoint is not None:
        encoder = ContextFID(seed=seed)
        encoder.load(
            context_fid_checkpoint, input_dims=int(real_arr.shape[2])
        )
        metrics["context_fid"] = encoder.compute(
            real_arr, fake_arr, encoder=encoder.encoder
        )
    elif fit_context_fid:
        encoder = ContextFID(
            seed=seed, fit_iters=context_fid_iters, max_samples=max_samples
        )
        metrics["context_fid"] = encoder.compute(real_arr, fake_arr, fit=True)

    # FED uses pretrained ECGFounder encoder (default: artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth)
    if fed_metric is not None:
        try:
            metrics["fed"] = fed_metric.compute(real_arr, fake_arr)
        except Exception:
            pass
    else:
        fed_ckpt = fed_checkpoint
        if fed_ckpt is None:
            default_fed = Path("artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth")
            if default_fed.exists():
                fed_ckpt = default_fed
        if fed_ckpt is not None:
            try:
                metrics["fed"] = FED(
                    checkpoint=fed_ckpt,
                    in_channels=int(real_arr.shape[2]),
                    max_samples=max_samples,
                    seed=seed,
                ).compute(real_arr, fake_arr)
            except Exception:
                pass

    return flatten_metrics(metrics)


def _save_generation_figures(
    real: np.ndarray,
    fake: np.ndarray,
    fs: float,
    output_dir: Path,
    *,
    include_projection: bool = True,
    seed: int = 42,
) -> list[str]:
    """Save the standard generation diagnostic figures.

    Args:
        real: Real windows with shape ``(N, T, C)``.
        fake: Synthetic windows with the same ``T`` and ``C``.
        fs: Sampling frequency in Hz.
        output_dir: Directory where PNG files are written.
        include_projection: Whether to draw the PCA/t-SNE projection; it is
            disabled automatically for very small sets.
        seed: Random seed for the projection plot.

    Returns:
        List of absolute paths of the written figures.
    """
    from .visualization.visualization import (
        plot_acf_comparison,
        plot_fft_spectrum,
        plot_pca_tsne,
        plot_psd_comparison,
        plot_sample_traces,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    def save(fig: Any, name: str) -> None:
        path = output_dir / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        import matplotlib.pyplot as plt

        plt.close(fig)
        paths.append(str(path))

    save(
        plot_sample_traces(real, fake, output_dir / "sample_traces.png"),
        "sample_traces.png",
    )
    save(
        plot_fft_spectrum(real, fake, fs, output_dir / "fft_spectrum.png"),
        "fft_spectrum.png",
    )
    save(
        plot_psd_comparison(real, fake, fs, output_dir / "psd_comparison.png"),
        "psd_comparison.png",
    )
    save(
        plot_acf_comparison(real, fake, output_dir / "acf_comparison.png"),
        "acf_comparison.png",
    )
    if include_projection and len(real) + len(fake) >= 10:
        save(
            plot_pca_tsne(
                real, fake, output_dir / "pca_tsne.png", seed=seed
            ),
            "pca_tsne.png",
        )
    return paths


def evaluate_training_step(
    diffusion: Any,
    val_loader: Iterable[Any],
    device: str | torch.device,
    max_samples: int = 250,
    context_fid_checkpoint: Optional[str | Path] = None,
    *,
    fs: float = 360.0,
    save_dir: Optional[str | Path] = None,
    step: Optional[int] = None,
    context_fid_metric: Optional[ContextFID] = None,
    fit_context_fid: bool = False,
    context_fid_iters: int = 30,
    clinical_max_samples: int = 33,
    seed: int = 42,
    include_projection: bool = True,
) -> dict[str, float]:
    """Evaluate a diffusion model during training.

    The function collects real validation windows, computes the validation
    diffusion loss, samples new windows, and evaluates the fast generation
    metrics.  It is designed to be cheap enough for periodic validation: the
    expensive Context-FID encoder is only used when a checkpoint or a fitted
    metric is supplied.

    Args:
        diffusion: Diffusion module implementing ``forward(x)`` and
            ``sample(batch_size)``.
        val_loader: Validation data loader.
        device: Torch device used for loss and sampling.
        max_samples: Maximum number of real and synthetic windows.
        context_fid_checkpoint: Optional pretrained Context-FID checkpoint.
        fs: Sampling frequency in Hz.
        save_dir: Optional root directory for diagnostic figures.  When
            omitted no figures are written.
        step: Optional training step used in figure filenames.
        context_fid_metric: Optional pre-fitted Context-FID metric.
        fit_context_fid: Fit Context-FID on the validation windows when no
            checkpoint or metric is supplied.
        context_fid_iters: Optimiser steps used when fitting Context-FID.
        clinical_max_samples: Number of windows used for clinical statistics.
        seed: Seed used for sampling and subsampling.
        include_projection: Whether to save the PCA/t-SNE projection.

    Returns:
        Flat dictionary of finite scalar metrics.  Always contains
        ``val_loss``; ``context_fid`` is present when it could be computed.

    Raises:
        ValueError: If the loader is empty or ``max_samples`` is not positive.
    """
    real = collect_real_windows(
        val_loader, device=device, max_samples=max_samples
    )
    val_loss = _diffusion_loss(diffusion, real, device=device)
    n_fake = min(int(max_samples), len(real))
    sampled = diffusion.sample(n_fake)
    fake = _to_numpy_windows(sampled)

    metrics = compute_generation_metrics(
        real,
        fake,
        fs=fs,
        context_fid_checkpoint=context_fid_checkpoint,
        context_fid_metric=context_fid_metric,
        fit_context_fid=fit_context_fid,
        context_fid_iters=context_fid_iters,
        clinical_max_samples=clinical_max_samples,
        max_samples=max_samples,
        seed=seed,
    )
    metrics["val_loss"] = float(val_loss)
    metrics["n_real"] = float(len(real))
    metrics["n_fake"] = float(len(fake))

    if save_dir is not None:
        step_value = 0 if step is None else int(step)
        figure_dir = Path(save_dir) / "visualizations" / f"step_{step_value:06d}"
        _save_generation_figures(
            real,
            fake,
            fs,
            figure_dir,
            include_projection=include_projection,
            seed=seed,
        )
    return metrics


def evaluate_generation(
    real: Any,
    fake: Any,
    *,
    fs: float = 360.0,
    output_dir: Optional[str | Path] = None,
    context_fid_checkpoint: Optional[str | Path] = None,
    context_fid_metric: Optional[ContextFID] = None,
    fit_context_fid: bool = True,
    context_fid_iters: int = 50,
    fed_checkpoint: Optional[str | Path] = None,
    fed_metric: Optional[FED] = None,
    max_samples: int = 250,
    save_visuals: bool = True,
    include_projection: bool = True,
    seed: int = 42,
    include_dtw: bool = False,
    include_prdc: bool = True,
    include_density_coverage: bool = True,
    include_discriminative: bool = True,
    include_pearson: bool = True,
) -> dict[str, Any]:
    """Run the full post-training generation evaluation.

    Args:
        real: Real windows with shape ``(N, T, C)``.
        fake: Synthetic windows with the same ``T`` and ``C``.
        fs: Sampling frequency in Hz.
        output_dir: Optional directory for ``evaluation_report.json`` and the
            diagnostic figures.
        context_fid_checkpoint: Optional pretrained Context-FID checkpoint.
        context_fid_metric: Optional pre-fitted Context-FID metric.
        fit_context_fid: Fit Context-FID when no checkpoint or metric is
            supplied.
        context_fid_iters: Optimiser steps used for on-the-fly fitting.
        max_samples: Maximum number of windows used by fidelity metrics.
        save_visuals: Whether to write figures when ``output_dir`` is set.
        include_projection: Whether to include the PCA/t-SNE projection.
        seed: Seed used for subsampling and visualizations.
        include_dtw: Whether to compute DTW (slow; requires ``dtw-python``).
        include_prdc: Whether to compute PRDC precision/recall/density/coverage.
        include_density_coverage: Whether to compute density and coverage.
        include_discriminative: Whether to compute the discriminative score.
        include_pearson: Whether to compute Pearson correlation.

    Returns:
        Dictionary with ``metrics`` (flat scalar values), ``artifacts``
        (written figure paths) and ``shapes``.  When ``output_dir`` is set,
        the same payload is written to ``evaluation_report.json``.

    Raises:
        ValueError: If inputs are empty or have incompatible shapes.
    """
    real_arr = np.asarray(real, dtype=np.float64)
    fake_arr = np.asarray(fake, dtype=np.float64)
    metrics = compute_generation_metrics(
        real_arr,
        fake_arr,
        fs=fs,
        context_fid_checkpoint=context_fid_checkpoint,
        context_fid_metric=context_fid_metric,
        fit_context_fid=fit_context_fid,
        context_fid_iters=context_fid_iters,
        fed_checkpoint=fed_checkpoint,
        fed_metric=fed_metric,
        max_samples=max_samples,
        seed=seed,
        include_dtw=include_dtw,
        include_prdc=include_prdc,
        include_density_coverage=include_density_coverage,
        include_discriminative=include_discriminative,
        include_pearson=include_pearson,
    )

    artifacts: list[str] = []
    if output_dir is not None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if save_visuals:
            artifacts = _save_generation_figures(
                real_arr,
                fake_arr,
                fs,
                output_path / "visualizations",
                include_projection=include_projection,
                seed=seed,
            )
        payload: dict[str, Any] = {
            "metrics": metrics,
            "artifacts": artifacts,
            "shapes": {
                "real": list(real_arr.shape),
                "fake": list(fake_arr.shape),
            },
        }
        with open(output_path / "evaluation_report.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        return payload

    return {
        "metrics": metrics,
        "artifacts": artifacts,
        "shapes": {
            "real": list(real_arr.shape),
            "fake": list(fake_arr.shape),
        },
    }


def evaluate_generation_in_training(
    real: Any,
    fake: Any,
    *,
    fs: float = 360.0,
    save_dir: Optional[str | Path] = None,
    step: Optional[int] = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Backward-compatible wrapper around :func:`evaluate_training_step`.

    Args:
        real: Real windows with shape ``(N, T, C)``.
        fake: Synthetic windows with the same ``T`` and ``C``.
        fs: Sampling frequency in Hz.
        save_dir: Optional root directory for figures.
        step: Optional training step used in figure filenames.
        **kwargs: Extra keyword arguments forwarded to
            :func:`compute_generation_metrics`.

    Returns:
        Flat dictionary of finite scalar metrics.
    """
    metrics = compute_generation_metrics(real, fake, fs=fs, **kwargs)
    if save_dir is not None:
        _save_generation_figures(
            np.asarray(real, dtype=np.float64),
            np.asarray(fake, dtype=np.float64),
            fs,
            Path(save_dir) / "visualizations" / f"step_{0 if step is None else int(step):06d}",
        )
    return metrics


