"""Spectral / autocorrelation primitives that accept VARIABLE-length beats.

Every beat gets its own transform; all beats share one ``nfft`` (zero-padding in
the DFT = spectral interpolation), so the frequency axis stays in physical Hz
and no padded samples are ever seen by the estimator.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.signal import periodogram, welch

from .arrays import as_beats, as_labels
from .distances import EPS

__all__ = ["channel_series", "power_spectral_density", "welch_band_psd", "mean_fft_magnitude",
           "autocorrelation", "spectral_entropy_per_sample", "shannon_entropy"]


def channel_series(data: Any, channel: int = 0) -> list[np.ndarray]:
    beats = as_beats(data)
    c = beats[0].shape[1]
    if not -c <= channel < c:
        raise ValueError(f"channel {channel} out of range for {c} channels")
    return [b[:, channel] for b in beats]


def power_spectral_density(data: Any, fs: float = 360.0, channel: int = 0,
                           nfft: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-beat periodogram density -> ``(freqs[F], psd[N, F])``."""
    if fs <= 0:
        raise ValueError("fs must be positive")
    s = channel_series(data, channel)
    n = int(nfft or max(len(x) for x in s))
    rows = []
    for x in s:
        freqs, p = periodogram(x, fs=fs, nfft=n, detrend="constant", scaling="density")
        rows.append(p)
    return np.asarray(freqs), np.stack(rows)


def welch_band_psd(data: Any, fs: float = 360.0, channel: int = 0, fmin: float = 0.5,
                   fmax: float = 40.0, nfft: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-beat Welch PSD restricted to ``[fmin, fmax]`` Hz.

    ``nfft`` fixes the FFT length (and therefore the frequency grid shared by
    all beats).  When omitted it defaults to the longest beat in ``data`` so a
    single call is internally consistent; callers comparing two datasets must
    pass the same ``nfft`` to both calls.
    """
    if fs <= 0:
        raise ValueError("fs must be positive")
    s = channel_series(data, channel)
    n = int(nfft or max(len(x) for x in s))
    rows = []
    for x in s:
        nper = min(len(x), max(16, int(round(fs))))
        freqs, p = welch(x, fs=fs, nperseg=nper, nfft=n, scaling="density")
        rows.append(p)
    freqs, psd = np.asarray(freqs), np.stack(rows)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not mask.any():
        raise ValueError(f"No frequency bins in [{fmin}, {fmax}] Hz for fs={fs}")
    return freqs[mask], psd[:, mask]


def mean_fft_magnitude(data: Any, fs: float = 360.0, channel: int = 0, remove_dc: bool = True,
                       nfft: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean one-sided FFT magnitude (divided by beat length) -> ``(freqs_Hz, mag)``."""
    s = channel_series(data, channel)
    n = int(nfft or max(len(x) for x in s))
    mags = []
    for x in s:
        y = x - x.mean() if remove_dc else x
        mags.append(np.abs(np.fft.rfft(y, n=n)) / len(x))
    return np.fft.rfftfreq(n, d=1.0 / fs), np.mean(mags, axis=0)


def autocorrelation(data: Any, max_lag: Optional[int] = None, channel: int = 0) -> np.ndarray:
    """Normalised ACF per beat -> ``(N, max_lag + 1)``; default ``max_lag = min(T_i)//4``."""
    s = channel_series(data, channel)
    min_len = min(len(x) for x in s)
    lag = int(min_len // 4 if max_lag is None else max_lag)
    if not 0 <= lag < min_len:
        raise ValueError(f"max_lag must be in [0, {min_len - 1}], got {lag}")
    out = np.zeros((len(s), lag + 1))
    for i, x in enumerate(s):
        x = x - x.mean()
        n = len(x)
        spec = np.fft.rfft(x, n=2 * n)
        acov = np.fft.irfft(spec * np.conj(spec), n=2 * n)[: lag + 1]
        if acov[0] > EPS:
            out[i] = acov / acov[0]
    return np.clip(out, -1.0, 1.0)


def spectral_entropy_per_sample(psd: np.ndarray, normalize: bool = True) -> np.ndarray:
    psd = np.maximum(np.asarray(psd, dtype=np.float64), 0.0)
    tot = psd.sum(axis=1, keepdims=True)
    valid = tot[:, 0] > EPS
    ent = np.zeros(len(psd))
    if valid.any():
        p = psd[valid] / tot[valid]
        h = -np.sum(np.where(p > 0, p * np.log(p + EPS), 0.0), axis=1)
        if normalize and psd.shape[1] > 1:
            h = h / np.log(psd.shape[1])
        ent[valid] = np.maximum(h, 0.0)
    return ent


def shannon_entropy(labels: Any, normalize: bool = True) -> float:
    _, counts = np.unique(as_labels(labels), return_counts=True)
    p = counts / counts.sum()
    h = float(max(-np.sum(p * np.log(p + EPS)), 0.0))
    return h / float(np.log(len(counts))) if normalize and len(counts) > 1 else h
