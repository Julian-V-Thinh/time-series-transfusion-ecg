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

