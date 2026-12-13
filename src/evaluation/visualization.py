from __future__ import annotations

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fftfreq, rfft
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def plot_pca_tsne(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    perplexity: int = 30,
    seed: int = 42,
):
    """Plot PCA and t-SNE projections of real and synthetic series side by side.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        save_path: Destination image path.
        perplexity: Requested t-SNE perplexity, clipped to a feasible value.
        seed: Random seed shared by PCA and t-SNE.

    Returns:
        The Matplotlib figure with both projections, saved at 150 dpi.
    """
    X_real = real.reshape(len(real), -1)
    X_fake = fake.reshape(len(fake), -1)

    pca = PCA(n_components=2, random_state=seed).fit(X_real)
    pca_r = pca.transform(X_real)
    pca_f = pca.transform(X_fake)

    X_all = np.concatenate([X_real, X_fake], axis=0)
    eff_perp = min(perplexity, max(5, len(X_all) // 4))
    tsne = TSNE(n_components=2, perplexity=eff_perp, random_state=seed)
    emb_all = tsne.fit_transform(X_all)
    tsne_r, tsne_f = emb_all[: len(X_real)], emb_all[len(X_real) :]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(pca_r[:, 0], pca_r[:, 1], alpha=0.5, label="Real", s=15)
    axes[0].scatter(pca_f[:, 0], pca_f[:, 1], alpha=0.5, label="Synthetic", s=15)
    axes[0].set_title("PCA Projection")
    axes[0].legend()

    axes[1].scatter(tsne_r[:, 0], tsne_r[:, 1], alpha=0.5, label="Real", s=15)
    axes[1].scatter(tsne_f[:, 0], tsne_f[:, 1], alpha=0.5, label="Synthetic", s=15)
    axes[1].set_title(f"t-SNE Projection (perplexity={eff_perp})")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_sample_traces(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    n_traces: int = 3,
    channel: int = 0,
):
    """ Plot aligned historical/synthetic trace samples for visual waveform inspection

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        save_path: Destination image path.
        n_traces: Number of rows to draw, capped by both sample counts.
        channel: Channel index to display.

    Returns:
        The Matplotlib figure with real and synthetic columns, saved at 150 dpi.
    """
    n_traces = min(n_traces, len(real), len(fake))
    fig, axes = plt.subplots(n_traces, 2, figsize=(12, 2.5 * n_traces), sharex=True)
    if n_traces == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_traces):
        axes[i, 0].plot(real[i, :, channel], color="#1f77b4", lw=1.0)
        axes[i, 0].set_title(f"Real #{i + 1}")
        axes[i, 1].plot(fake[i, :, channel], color="#ff7f0e", lw=1.0)
        axes[i, 1].set_title(f"Generated #{i + 1}")

    fig.suptitle("Real vs Unconditionally Generated ECG", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_psd_comparison(
    real: np.ndarray,
    fake: np.ndarray,
    fs: float,
    save_path: Path,
    channel: int = 0,
):
    """Compare mean power-spectral densities of real and synthetic series.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        fs: Sampling rate in Hz.
        save_path: Destination image path.
        channel: Channel index to display.

    Returns:
        The Matplotlib figure with both PSD curves, saved at 150 dpi.

    References:
        Welch, P. D. (1967). The use of fast Fourier transform for the
        estimation of power spectra. *IEEE Transactions on Audio and
        Electroacoustics*, 15(2), 70-73.
        https://doi.org/10.1109/TAU.1967.1161901
    """
    from scipy.signal import periodogram

    real = _as_ntc(real)
    fake = _as_ntc(fake)
    freqs, psd_r = periodogram(real[:, :, channel], fs=fs, axis=1, scaling="density")
    _, psd_f = periodogram(fake[:, :, channel], fs=fs, axis=1, scaling="density")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(freqs, psd_r.mean(axis=0), label="Real", lw=1.5)
    ax.semilogy(freqs, psd_f.mean(axis=0), label="Synthetic", ls="--", lw=1.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density")
    ax.set_title("PSD — Real vs Synthetic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_acf_comparison(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    max_lag: int | None = None,
    channel: int = 0,
):
    """Plot mean autocorrelation functions of real and synthetic series.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        save_path: Destination image path.
        max_lag: Maximum lag in samples; defaults to ``T // 4``.
        channel: Channel index to display.

    Returns:
        The Matplotlib figure with both ACF curves, saved at 150 dpi.

    References:
        Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).
        *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley.
    """
    from .metrics.spectral import autocorrelation

    real = _as_ntc(real)
    fake = _as_ntc(fake)
    acf_r = autocorrelation(real, max_lag=max_lag, channel=channel).mean(axis=0)
    acf_f = autocorrelation(fake, max_lag=max_lag, channel=channel).mean(axis=0)
    lags = np.arange(len(acf_r))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(lags, acf_r, label="Real", lw=1.5)
    ax.plot(lags, acf_f, label="Synthetic", ls="--", lw=1.5)
    ax.axhline(0.0, color="black", lw=0.6, alpha=0.5)
    ax.set_xlabel("Lag (samples)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Autocorrelation — Real vs Synthetic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_rr_histogram(
    real_rr_ms: np.ndarray,
    fake_rr_ms: np.ndarray,
    save_path: Path,
    bins: int = 20,
):
    """Plot overlaid RR-interval histograms.

    Args:
        real_rr_ms: Real RR intervals in milliseconds.
        fake_rr_ms: Synthetic RR intervals in milliseconds.
        save_path: Destination image path.
        bins: Number of histogram bins.

    Returns:
        The Matplotlib figure, saved at 150 dpi.

    References:
        Task Force of the ESC and NASPE (1996). Heart rate variability:
        Standards of measurement, physiological interpretation, and clinical
        use. https://doi.org/10.1161/01.CIR.93.5.1043
    """
    real_rr_ms = np.asarray(real_rr_ms, dtype=np.float64)
    fake_rr_ms = np.asarray(fake_rr_ms, dtype=np.float64)
    real_rr_ms = real_rr_ms[np.isfinite(real_rr_ms)]
    fake_rr_ms = fake_rr_ms[np.isfinite(fake_rr_ms)]

    fig, ax = plt.subplots(figsize=(8, 4))
    if real_rr_ms.size:
        ax.hist(real_rr_ms, bins=bins, alpha=0.55, label="Real", density=True)
    if fake_rr_ms.size:
        ax.hist(fake_rr_ms, bins=bins, alpha=0.55, label="Synthetic", density=True)
    ax.set_xlabel("RR interval (ms)")
    ax.set_ylabel("Density")
    ax.set_title("RR-interval distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_metric_dashboard(
    metrics: dict[str, float],
    save_path: Path,
    title: str = "Generation metrics",
):
    """Draw a horizontal bar chart of scalar metric values.

    Args:
        metrics: Mapping from metric name to finite numeric value.
        save_path: Destination image path.
        title: Figure title.

    Returns:
        The Matplotlib figure, saved at 150 dpi.
    """
    finite = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(float(value))
    }
    if not finite:
        raise ValueError("metrics must contain at least one finite numeric value")
    names = list(finite)
    values = [finite[name] for name in names]
    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.4 * len(names))))
    ax.barh(positions, values, color="#4c72b0")
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Value")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_metric_history(
    history: dict[str, list[float]],
    save_path: Path,
    title: str = "Training metrics",
):
    """Plot one or more metric curves over training steps.

    Args:
        history: Mapping from metric name to a sequence of values.
        save_path: Destination image path.
        title: Figure title.

    Returns:
        The Matplotlib figure, saved at 150 dpi.

    Raises:
        ValueError: If ``history`` is empty.
    """
    if not history:
        raise ValueError("history must contain at least one metric")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, values in history.items():
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            continue
        ax.plot(np.arange(values.size), values, label=str(name), lw=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
    labels: list[str] | None = None,
    normalize: bool = False,
    title: str = "Confusion matrix",
):
    """Plot a confusion matrix and save it as an image.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        save_path: Destination image path.
        labels: Optional display names for the classes.
        normalize: Whether to normalize rows to sum to one.
        title: Figure title.

    Returns:
        The Matplotlib figure, saved at 150 dpi.

    References:
        Sokolova, M., & Lapalme, G. (2009). A systematic analysis of
        performance measures for classification tasks. *Information
        Processing & Management*, 45(4), 427-437.
        https://doi.org/10.1016/j.ipm.2009.03.002
    """
    from sklearn.metrics import confusion_matrix

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    if normalize:
        matrix = matrix.astype(np.float64)
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    tick_labels = (
        labels
        if labels is not None and len(labels) == len(classes)
        else [str(int(cls)) for cls in classes]
    )
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(tick_labels)
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: Path,
    title: str = "ROC curve",
):
    """Plot a receiver-operating-characteristic curve.

    Args:
        y_true: Binary ground-truth labels.
        y_score: Positive-class scores or probabilities.
        save_path: Destination image path.
        title: Figure title.

    Returns:
        The Matplotlib figure, saved at 150 dpi.

    References:
        Fawcett, T. (2006). An introduction to ROC analysis. *Pattern
        Recognition Letters*, 27(8), 861-874.
        https://doi.org/10.1016/j.patrec.2005.10.010
    """
    from sklearn.metrics import auc, roc_curve

    y_true = np.asarray(y_true).reshape(-1)
    y_score = np.asarray(y_score).reshape(-1)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    score = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, lw=1.8, label=f"AUC = {score:.3f}")
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _as_ntc(data: np.ndarray) -> np.ndarray:
    """Coerce an array to ``(N, T, C)`` for plotting helpers.

    Args:
        data: Array with shape ``(N, T)`` or ``(N, T, C)``.

    Returns:
        A three-dimensional float array.

    Raises:
        ValueError: If the input cannot be represented as ``(N, T, C)``.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected (N, T) or (N, T, C), got {arr.shape}")
    return arr


def plot_fft_spectrum(
    real: np.ndarray,
    fake: np.ndarray,
    fs: int,
    save_path: Path,
    channel: int = 0,
):
    """Compare mean FFT amplitude spectra of real and synthetic series.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        fs: Sampling rate in Hz used to build the frequency axis.
        save_path: Destination image path.
        channel: Channel index to display.

    Returns:
        The Matplotlib figure with both spectra, saved at 150 dpi.
    """
    seq_len = real.shape[1]
    half_len = seq_len // 2 + 1
    freqs = fftfreq(seq_len, d=1.0 / fs)[:half_len]

    fft_r = cast(np.ndarray, rfft(real[:, :, channel], axis=1))
    fft_f = cast(np.ndarray, rfft(fake[:, :, channel], axis=1))

    amp_r = np.mean(np.abs(fft_r)[:, :half_len], axis=0)
    amp_f = np.mean(np.abs(fft_f)[:, :half_len], axis=0)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(freqs, amp_r, label="Real", alpha=0.85, lw=1.5)
    ax.plot(freqs, amp_f, label="Synthetic", alpha=0.85, linestyle="--", lw=1.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Amplitude")
    ax.set_title("FFT Amplitude Spectrum — Real vs Synthetic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig

