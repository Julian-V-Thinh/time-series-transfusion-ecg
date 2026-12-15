
"""Generation evaluation for training-time monitoring and post-training reports."""
from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .metrics import METRIC_REGISTRY, flatten_metrics
from .metrics.arrays import as_beats, num_items, sample_indices, take, unify

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SUITE",
    "OPTIONAL_SUITE",
    "LEGACY_KEYS",
    "build_suite",
    "compute_generation_report",
    "compute_generation_metrics",
    "collect_real_windows",
    "evaluate_training_step",
    "evaluate_generation",
    "evaluate_generation_in_training",
]

DEFAULT_FED_CHECKPOINT = Path("artifacts/checkpoints/encoders/fed/1_lead_ECGFounder.pth")

DEFAULT_SUITE: tuple = (
    ("fidelity_mmd_multiscale", {}),
    ("fidelity_acf_meancurve", {}),
    ("fidelity_psd_periodogram", {}),
    ("fidelity_psd_welchband", {}),
    ("fidelity_fft_meanmagnitude", {}),
    ("fidelity_rmse_nearest", {}),
    ("fidelity_ks_coordinatewise", {}),
    ("diversity_entropy_spectral", {}),
    ("clinical_morphology_singlebeat", {}),
)
OPTIONAL_SUITE: dict = {
    "fidelity_pearson_bestmatch": "include_pearson",
    "diversity_prdc_knn": "include_prdc",
    "fidelity_discriminator_logreg": "include_discriminative",
    "fidelity_dtw_nearest": "include_dtw",
}
LEGACY_KEYS = {
    "fidelity_mmd_multiscale": "mmd",
    "fidelity_acf_meancurve": "acf",
    "fidelity_psd_periodogram": "psd",
    "fidelity_psd_welchband": "psd_welch",
    "fidelity_fft_meanmagnitude": "fft_mae",
    "fidelity_rmse_nearest": "rmse",
    "fidelity_ks_coordinatewise": "ks_test",
    "diversity_entropy_spectral": "spectral_entropy",
    "clinical_morphology_singlebeat": "clinical_intervals",
    "fidelity_pearson_bestmatch": "pearson",
    "diversity_prdc_knn": "prdc",
    "fidelity_discriminator_logreg": "discriminative_score",
    "fidelity_dtw_nearest": "dtw",
    "fidelity_frechet_ts2vec": "context_fid",
    "fidelity_frechet_ecgfounder": "fed",
}


def _torch():
    import torch

    return torch


def _extract_batch_tensor(batch: Any, channel_first: bool = True):
    """Signal tensor ``(B, L, C)`` from a tensor / tuple / mapping batch.

    Supports ``"x0"`` (from ``collate_variable_ecg``), ``"x"``, ``"signal"``, and ``"data"``.
    """
    torch = _torch()
    if isinstance(batch, (tuple, list)):
        value = batch[0]
    elif isinstance(batch, dict):
        value = None
        for key in ("x0", "x", "signal", "data"):
            if key in batch and batch[key] is not None:
                value = batch[key]
                # collate_variable_ecg produces x0 as (B, L, C) already
                if key == "x0":
                    channel_first = False
                break
    else:
        value = batch
    if value is None:
        raise ValueError("Could not find a signal tensor in the batch")
    t = (value if isinstance(value, torch.Tensor) else torch.as_tensor(value)).detach().float()
    if t.ndim == 2:
        t = t.unsqueeze(1) if channel_first else t.unsqueeze(-1)
    if t.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D signal batch, got {tuple(t.shape)}")
    return (t.transpose(1, 2) if channel_first else t).contiguous()


def collect_real_windows(
    loader: Iterable[Any],
    device: Any = "cpu",
    max_samples: int = 250,
    channel_first: bool = True,
) -> np.ndarray | list[np.ndarray]:
    """Collect up to ``max_samples`` real windows from a loader.

    Handles both fixed-length tensors (returned as ``(N, T, C)``) and variable-length
    bucketed batches with ``lengths`` (returned as a list of unpadded ``(L_i, C)`` arrays).
    """
    torch = _torch()
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    got_arrays: list[np.ndarray] = []
    got_beats: list[np.ndarray] = []
    ragged = False
    total = 0
    with torch.no_grad():
        for batch in loader:
            if total >= max_samples:
                break
            sig = _extract_batch_tensor(batch, channel_first)
            take_n = min(len(sig), max_samples - total)
            if isinstance(batch, dict) and "lengths" in batch:
                ragged = True
                lens = batch["lengths"][:take_n].cpu().numpy()
                arr = sig[:take_n].cpu().numpy()
                for i in range(take_n):
                    got_beats.append(arr[i, : int(lens[i]), :].astype(np.float64))
            else:
                got_arrays.append(sig[:take_n].cpu().numpy().astype(np.float64))
            total += take_n
    if total == 0:
        raise ValueError("The loader yielded no windows")
    if ragged:
        return got_beats
    return np.concatenate(got_arrays, axis=0).astype(np.float64)


def _to_numpy_windows(tensor: Any) -> np.ndarray:
    torch = _torch()
    arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {arr.shape}")
    return np.transpose(arr, (0, 2, 1)).astype(np.float64)


def _diffusion_loss(diffusion: Any, real: Any, device: Any, batch_size: int = 64) -> float:
    torch = _torch()
    beats = as_beats(real, "real")
    if not beats:
        return float("nan")
    total, n = 0.0, 0
    has_compute_loss = hasattr(diffusion, "compute_loss")
    with torch.no_grad():
        for s in range(0, len(beats), batch_size):
            chunk_beats = beats[s : s + batch_size]
            if has_compute_loss:
                lens = torch.tensor([b.shape[0] for b in chunk_beats], dtype=torch.long, device=device)
                max_l = int(lens.max().item())
                c = chunk_beats[0].shape[1]
                x0 = torch.zeros((len(chunk_beats), max_l, c), dtype=torch.float32, device=device)
                for i, b in enumerate(chunk_beats):
                    x0[i, : b.shape[0], :] = torch.from_numpy(b.astype(np.float32))
                pos = torch.arange(max_l, device=device).unsqueeze(0)
                pmask = pos >= lens.unsqueeze(1)
                loss, _ = diffusion.compute_loss(x0=x0, lengths=lens, padding_mask=pmask)
                total += float(loss.detach().item()) * len(chunk_beats)
            else:
                arr = np.stack(chunk_beats)
                chunk = torch.from_numpy(arr).float().permute(0, 2, 1).to(device)
                total += float(diffusion(chunk).detach().item()) * len(chunk)
            n += len(chunk_beats)
    return total / max(n, 1)


def _validate_pair(real: Any, fake: Any) -> None:
    rb, fb = as_beats(real, "real"), as_beats(fake, "fake")
    if rb[0].shape[1] != fb[0].shape[1]:
        raise ValueError(f"real/fake channel mismatch: {rb[0].shape[1]} vs {fb[0].shape[1]}")


def _instantiate(name: str, common: dict, params: dict):
    cls = METRIC_REGISTRY[name]
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in {**common, **params}.items() if k in accepted})


def build_suite(
    *,
    fs: float = 360.0,
    max_samples: int = 250,
    seed: int = 42,
    clinical_max_samples: int = 50,
    expected_peak_ratio: Optional[float] = None,
    length: Optional[int] = None,
    include_pearson: bool = True,
    include_prdc: bool = True,
    include_discriminative: bool = True,
    include_dtw: bool = False,
    context_fid_metric: Any = None,
    context_fid_checkpoint: Any = None,
    fit_context_fid: bool = False,
    context_fid_iters: int = 30,
    fed_metric: Any = None,
    fed_checkpoint: Any = None,
    in_channels: int = 1,
    extra: Iterable[tuple] = (),
) -> dict[str, Any]:
    common = dict(fs=fs, max_samples=max_samples, seed=seed, length=length)
    flags = dict(
        include_pearson=include_pearson,
        include_prdc=include_prdc,
        include_discriminative=include_discriminative,
        include_dtw=include_dtw,
    )
    entries = list(DEFAULT_SUITE) + [(n, {}) for n, f in OPTIONAL_SUITE.items() if flags[f]] + list(extra)
    suite: dict[str, Any] = {}
    for name, params in entries:
        p = dict(params)
        if name == "clinical_morphology_singlebeat":
            p.setdefault("max_samples", clinical_max_samples)
            if expected_peak_ratio is not None:
                p.setdefault("expected_peak_ratio", float(expected_peak_ratio))
        suite[name] = _instantiate(name, common, p)

    if context_fid_metric is not None:
        suite["fidelity_frechet_ts2vec"] = context_fid_metric
    elif context_fid_checkpoint is not None or fit_context_fid:
        suite["fidelity_frechet_ts2vec"] = _instantiate(
            "fidelity_frechet_ts2vec", common, {"fit_iters": context_fid_iters}
        )
    if fed_metric is not None:
        suite["fidelity_frechet_ecgfounder"] = fed_metric
    else:
        ckpt = (
            fed_checkpoint
            if fed_checkpoint is not None
            else (DEFAULT_FED_CHECKPOINT if DEFAULT_FED_CHECKPOINT.exists() else None)
        )
        if ckpt is not None:
            suite["fidelity_frechet_ecgfounder"] = _instantiate(
                "fidelity_frechet_ecgfounder",
                common,
                {"checkpoint": ckpt, "in_channels": in_channels},
            )
    suite["__context_fid_checkpoint__"] = context_fid_checkpoint
    return suite


def compute_generation_report(
    real: Any,
    fake: Any,
    *,
    strict: bool = False,
    key_style: str = "registry",
    labels_real: Optional[Any] = None,
    labels_fake: Optional[Any] = None,
    **suite_kwargs: Any,
) -> tuple[dict[str, float], dict[str, str]]:
    if key_style not in {"registry", "legacy"}:
        raise ValueError("key_style must be 'registry' or 'legacy'")
    _validate_pair(real, fake)
    suite = build_suite(in_channels=as_beats(real, "real")[0].shape[1], **suite_kwargs)
    cfid_ckpt = suite.pop("__context_fid_checkpoint__")
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, metric in suite.items():
        key = LEGACY_KEYS.get(name, name) if key_style == "legacy" else name
        try:
            kwargs = {}
            if name == "fidelity_frechet_ts2vec":
                kwargs = {"checkpoint": cfid_ckpt} if cfid_ckpt is not None else {"fit": True}
            elif name == "clinical_morphology_singlebeat" and labels_real is not None and labels_fake is not None:
                kwargs = {"labels_real": labels_real, "labels_fake": labels_fake}
            results[key] = metric.compute(real, fake, **kwargs)
        except Exception as exc:
            if strict:
                raise
            errors[name] = f"{type(exc).__name__}: {exc}"
            log.warning("metric %s skipped: %s", name, errors[name])
    return flatten_metrics(results), errors


def compute_generation_metrics(real: Any, fake: Any, **kwargs: Any) -> dict[str, float]:
    return compute_generation_report(real, fake, **kwargs)[0]


def _save_generation_figures(
    real: Any,
    fake: Any,
    fs: float,
    output_dir: Path,
    *,
    include_projection: bool = True,
    seed: int = 42,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from .visualization import (
        plot_acf_comparison,
        plot_fft_spectrum,
        plot_pca_tsne,
        plot_psd_comparison,
        plot_sample_traces,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    max_plot = 32
    real_idx = sample_indices(num_items(real), max_plot, seed)
    fake_idx = sample_indices(num_items(fake), max_plot, seed)
    real_u, fake_u = unify(take(real, real_idx), take(fake, fake_idx), name="plot")

    jobs = [
        ("sample_traces.png", lambda p: plot_sample_traces(real_u, fake_u, p)),
        ("fft_spectrum.png", lambda p: plot_fft_spectrum(real_u, fake_u, fs, p)),
        ("psd_comparison.png", lambda p: plot_psd_comparison(real_u, fake_u, fs, p)),
        ("acf_comparison.png", lambda p: plot_acf_comparison(real_u, fake_u, p)),
    ]
    if include_projection and len(real_u) + len(fake_u) >= 10:
        jobs.append(("pca_tsne.png", lambda p: plot_pca_tsne(real_u, fake_u, p, seed=seed)))
    paths = []
    for fname, draw in jobs:
        path = output_dir / fname
        plt.close(draw(path))
        paths.append(str(path))
    return paths


def evaluate_training_step(
    diffusion: Any,
    val_loader: Iterable[Any],
    device: Any,
    max_samples: int = 250,
    context_fid_checkpoint: Optional[str | Path] = None,
    *,
    fs: float = 360.0,
    save_dir: Optional[str | Path] = None,
    step: Optional[int] = None,
    context_fid_metric: Any = None,
    fit_context_fid: bool = False,
    context_fid_iters: int = 30,
    clinical_max_samples: int = 33,
    seed: int = 42,
    include_projection: bool = True,
    key_style: str = "registry",
) -> dict[str, float]:
    """Periodic validation: val loss + fast metric suite (+ figures when ``save_dir`` is set)."""
    torch = _torch()
    real = collect_real_windows(val_loader, device=device, max_samples=max_samples)
    val_loss = _diffusion_loss(diffusion, real, device=device)

    n_gen = min(int(max_samples), num_items(real))
    if hasattr(diffusion, "sample_ddim"):
        real_beats = as_beats(real, "real")[:n_gen]
        lens = torch.tensor([b.shape[0] for b in real_beats], dtype=torch.long, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        fake_list = diffusion.sample_ddim(lengths=lens, num_steps=50, generator=gen)
        fake: Any = [b.numpy().astype(np.float64)[:, None] for b in fake_list]
    else:
        fake = _to_numpy_windows(diffusion.sample(n_gen))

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
        key_style=key_style,
    )
    metrics.update(val_loss=float(val_loss), n_real=float(num_items(real)), n_fake=float(num_items(fake)))
    if save_dir is not None:
        _save_generation_figures(
            real,
            fake,
            fs,
            Path(save_dir) / "visualizations" / f"step_{int(step or 0):06d}",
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
    context_fid_metric: Any = None,
    fit_context_fid: bool = False,
    context_fid_iters: int = 50,
    fed_checkpoint: Optional[str | Path] = None,
    fed_metric: Any = None,
    max_samples: int = 250,
    clinical_max_samples: int = 50,
    expected_peak_ratio: Optional[float] = None,
    labels_real: Optional[Any] = None,
    labels_fake: Optional[Any] = None,
    save_visuals: bool = True,
    include_projection: bool = True,
    seed: int = 42,
    include_dtw: bool = False,
    include_prdc: bool = True,
    include_discriminative: bool = True,
    include_pearson: bool = True,
    length: Optional[int] = None,
    key_style: str = "registry",
    strict: bool = False,
) -> dict[str, Any]:
    """Full post-training evaluation. ``real``/``fake`` may hold variable-length beats."""
    metrics, errors = compute_generation_report(
        real,
        fake,
        strict=strict,
        key_style=key_style,
        labels_real=labels_real,
        labels_fake=labels_fake,
        fs=fs,
        context_fid_checkpoint=context_fid_checkpoint,
        context_fid_metric=context_fid_metric,
        fit_context_fid=fit_context_fid,
        context_fid_iters=context_fid_iters,
        fed_checkpoint=fed_checkpoint,
        fed_metric=fed_metric,
        max_samples=max_samples,
        clinical_max_samples=clinical_max_samples,
        expected_peak_ratio=expected_peak_ratio,
        seed=seed,
        include_dtw=include_dtw,
        include_prdc=include_prdc,
        include_discriminative=include_discriminative,
        include_pearson=include_pearson,
        length=length,
    )

    def lengths(x):
        return sorted({b.shape[0] for b in as_beats(x)})

    payload: dict[str, Any] = {
        "metrics": metrics,
        "errors": errors,
        "artifacts": [],
        "shapes": {
            "real": {"n": num_items(real), "lengths": lengths(real)},
            "fake": {"n": num_items(fake), "lengths": lengths(fake)},
        },
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if save_visuals:
            payload["artifacts"] = _save_generation_figures(
                real,
                fake,
                fs,
                out / "visualizations",
                include_projection=include_projection,
                seed=seed,
            )
        (out / "evaluation_report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return payload


def evaluate_generation_in_training(
    real: Any,
    fake: Any,
    *,
    fs: float = 360.0,
    save_dir: Optional[str | Path] = None,
    step: Optional[int] = None,
    **kwargs: Any,
) -> dict[str, float]:
    metrics = compute_generation_metrics(real, fake, fs=fs, **kwargs)
    if save_dir is not None:
        _save_generation_figures(
            real, fake, fs, Path(save_dir) / "visualizations" / f"step_{int(step or 0):06d}"
        )
    return metrics
