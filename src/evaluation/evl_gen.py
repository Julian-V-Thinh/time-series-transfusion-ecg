from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.utils.evaluation import prepare_and_subsample
from src.utils.logging_utils import log

from .metrics import (
    ContextFID,
    compute_context_fid,
    compute_hrv_metrics,
    compute_mmd,
    compute_morphology_metrics,
    compute_spectral_entropy_diff,
    plot_fft_spectrum,
    plot_pca_tsne,
    plot_sample_traces,
)
from .metrics.fidelity import (
    compute_alpha_precision,
    compute_autocorr_mae,
    compute_fft_mae,
)
try:
    from .metrics.downstream_effectiveness import evaluate_downstream_effectiveness
except Exception:
    evaluate_downstream_effectiveness = None

try:
    import neurokit2  # noqa: F401

    AVAILABLE_NK = True
except Exception:
    AVAILABLE_NK = False


def evaluate_training_step(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    output_dir: str | Path,
    epoch: int,
    fs: int = 500,
    max_samples: int = 250,
    writer: Any = None,
    context_fid_checkpoint: Optional[ContextFID | str] = None,
) -> Dict[str, float]:
    """Run a fast evaluation after a training stage and save diagnostic plots.

    A subsample of real and synthetic series is scored with MMD and
    Context-FID. PCA/t-SNE embeddings, sample traces and FFT spectra are
    written to ``<output_dir>/epoch_<epoch:04d>`` and, when a writer is
    supplied, also logged as TensorBoard scalars and figures.

    Args:
        real_data: Real ECG series with shape ``(N, T, C)``.
        synthetic_data: Synthetic ECG series with shape ``(M, T, C)``.
        output_dir: Root directory for per-epoch artifacts.
        epoch: Epoch index used in artifact names and writer steps.
        fs: Sampling rate in Hz for the FFT frequency axis.
        max_samples: Maximum number of series kept from each set.
        writer: Optional TensorBoard-like writer exposing ``add_scalar`` and
            ``add_figure``.
        context_fid_checkpoint: Path to a pretrained Context-FID checkpoint or
            a ready :class:`ContextFID` scorer. Reused across calls so TS2Vec
            is fitted only once.

    Returns:
        Dictionary with the ``mmd`` and ``context_fid`` scores.

    Note (Vietnamese): Lưu biểu đồ kiểm tra sau mỗi N epoch.
    """
    out_path = Path(output_dir) / f"epoch_{epoch:04d}"
    out_path.mkdir(parents=True, exist_ok=True)

    real, fake, _, _ = prepare_and_subsample(
        real_data, synthetic_data, max_samples=max_samples
    )
    
    alpha_details = compute_alpha_precision(real, fake, return_details=True)
    metrics = {
        "mmd": compute_mmd(real, fake),
        "context_fid": compute_context_fid(
            real, fake, checkpoint=context_fid_checkpoint
        ),
        "spectral_entropy_diff": compute_spectral_entropy_diff(real, fake),
        "fft_mae": compute_fft_mae(real, fake),
        "alpha_prediction": float(alpha_details["alpha_precision"]),
        "beta_recall": float(alpha_details["beta_recall"]),
        "autocorrelation": compute_autocorr_mae(real, fake),
    }


    fig_emb = plot_pca_tsne(real, fake, out_path / "pca_tsne.png")
    fig_wav = plot_sample_traces(real, fake, out_path / "traces.png", n_traces=3)
    fig_fft = plot_fft_spectrum(real, fake, fs=fs, save_path=out_path / "fft.png")

    if writer is not None:
        for key, value in metrics.items():
            writer.add_scalar(f"eval/{key}", value, epoch)
        writer.add_figure("eval_plots/pca_tsne", fig_emb, epoch)
        writer.add_figure("eval_plots/traces", fig_wav, epoch)
        writer.add_figure("eval_plots/fft", fig_fft, epoch)

    plt.close("all")

    with open(out_path / "metrics_step.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return metrics


def evaluate_final_checkpoint(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    output_dir: str | Path,
    labels_real: Optional[np.ndarray] = None,
    labels_fake: Optional[np.ndarray] = None,
    fs: int = 500,
    max_samples: int = 1000,
    *,
    real_train_data: Optional[np.ndarray] = None,
    labels_train: Optional[np.ndarray] = None,
    label_model: Any = None,
    label_cfg: Any = None,
    classifier_types: Sequence[str] = ("knn", "rf"),
    downstream_metric: str = "accuracy",
    n_splits: int = 5,
    seed: int = 42,
    context_fid_checkpoint: Optional[ContextFID | str] = None,
) -> Dict[str, Any]:
    """Evaluate a final checkpoint across fidelity, diversity and utility.

    The report combines the fast training-step metrics with HRV and morphology
    statistics (when NeuroKit2 is available) and, if real labels are supplied,
    downstream TRTR/TSTR/augmentation results. All values are written to
    ``final_evaluation_report.json`` in ``output_dir``.

    Args:
        real_data: Real ECG series with shape ``(N, T, C)``.
        synthetic_data: Synthetic ECG series with shape ``(M, T, C)``.
        output_dir: Directory for evaluation artifacts.
        labels_real: Optional labels for ``real_data``.
        labels_fake: Optional labels for ``synthetic_data``.
        fs: Sampling rate in Hz used by clinical and spectral metrics.
        max_samples: Maximum number of series kept from each set.
        real_train_data: Optional dedicated real training split for downstream
            evaluation; otherwise a split is derived from ``real_data``.
        labels_train: Labels paired with ``real_train_data``.
        label_model: Model or checkpoint used to label synthetic series when
            ``labels_fake`` is missing.
        label_cfg: Configuration for ``label_model``.
        classifier_types: Downstream classifier names (for example ``"knn"``
            and ``"rf"``).
        downstream_metric: Metric name used for downstream scoring.
        n_splits: Number of cross-validation folds.
        seed: Random seed for subsampling and downstream splits.
        context_fid_checkpoint: Pretrained Context-FID checkpoint path or
            scorer; forwarded to :func:`evaluate_training_step`.

    Returns:
        Flat metric dictionary; nested downstream details are stored under
        ``downstream_details`` and failures under ``downstream_error``.

    Example:
        >>> report = evaluate_final_checkpoint(real, fake, "runs/final", fs=250)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    real, fake, l_real, l_fake = prepare_and_subsample(
        real_data, synthetic_data, labels_real, labels_fake, max_samples=max_samples
    )

    metrics: Dict[str, Any] = evaluate_training_step(
        real,
        fake,
        out_path,
        epoch=0,
        fs=fs,
        max_samples=max_samples,
        context_fid_checkpoint=context_fid_checkpoint,
    )

    if AVAILABLE_NK:
        hrv_r = compute_hrv_metrics(real, fs=fs)
        hrv_f = compute_hrv_metrics(fake, fs=fs)
        for key in hrv_r:
            metrics[f"hrv_{key}_real"] = hrv_r[key]
            metrics[f"hrv_{key}_fake"] = hrv_f[key]
            metrics[f"hrv_{key}_abs_diff"] = abs(hrv_r[key] - hrv_f[key])

        morph_r = compute_morphology_metrics(real, fs=fs)
        morph_f = compute_morphology_metrics(fake, fs=fs)
        for key in morph_r:
            metrics[f"morph_{key}_real"] = morph_r[key]
            metrics[f"morph_{key}_fake"] = morph_f[key]
            metrics[f"morph_{key}_abs_diff"] = abs(morph_r[key] - morph_f[key])

    if l_real is not None:
        try:
            X_train, y_train, X_test, y_test = _split_real_if_needed(
                real,
                l_real,
                real_train_data,
                labels_train,
                n_splits=n_splits,
                seed=seed,
            )
            downstream = evaluate_downstream_effectiveness(
                X_train,
                y_train,
                X_test,
                y_test,
                fake,
                l_fake,
                label_model=label_model,
                label_cfg=label_cfg,
                classifier_types=classifier_types,
                metric=downstream_metric,
                n_splits=n_splits,
                seed=seed,
            )
            for classifier_type, block in downstream["classifiers"].items():
                metrics[f"downstream_trtr_{classifier_type}"] = block["trtr"]
                metrics[f"downstream_tstr_{classifier_type}"] = block["tstr"]
                metrics[f"downstream_aug_{classifier_type}"] = block[
                    "real_plus_synthetic"
                ]
                metrics[f"downstream_gain_{classifier_type}"] = block["tsgm_gain"]
                metrics[f"downstream_tstr_gain_{classifier_type}"] = block[
                    "tstr_gain_vs_trtr"
                ]
            metrics["downstream_details"] = downstream
        except Exception as exc:
            metrics["downstream_error"] = f"{type(exc).__name__}: {exc}"
            log(
                "eval",
                f"Skipping downstream effectiveness: {metrics['downstream_error']}",
                logging.WARNING,
            )

    with open(
        out_path / "final_evaluation_report.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(metrics, handle, indent=2, default=float)

    return metrics
