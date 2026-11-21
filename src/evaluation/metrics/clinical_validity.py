from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

try:
    import neurokit2 as nk

    AVAILABLE_NK = True
except ImportError:
    AVAILABLE_NK = False


def compute_morphology_metrics(

    data: np.ndarray, fs: int = 500, channel: int = 0
) -> Dict[str, float]:
    """Measure mean PR, QRS, QT and Bazett-corrected QTc intervals per beat.

    Each series is delineated with NeuroKit2. Sample-based intervals are
    converted to milliseconds and averaged over beats with valid waveform
    onsets/offsets and a positive RR interval. An empty dictionary is returned
    when NeuroKit2 is unavailable.

    Args:
        data: ECG series with shape ``(N, T, C)``.
        fs: Sampling rate in Hz.
        channel: Channel index to analyse.

    Returns:
        Dictionary with mean ``pr_interval_ms``, ``qrs_duration_ms``,
        ``qt_interval_ms`` and ``qtc_interval_ms`` in milliseconds. A value is
        ``NaN`` when no valid beat was found.

    Note (Vietnamese): Chỉ lấy các nhịp có đỉnh và khoảng RR hợp lệ.
    """
    if not AVAILABLE_NK:
        return {}

    pr_list, qrs_list, qt_list, qtc_list = [], [], [], []

    for sample in data:
        sig = sample[:, channel]
        try:
            _, rpeaks = nk.ecg_peaks(sig, sampling_rate=fs)
            _, waves = nk.ecg_delineate(sig, rpeaks, sampling_rate=fs, method="dwt")

            p_onsets = np.asarray(waves.get("ECG_P_Onsets", []), dtype=float)
            q_peaks = np.asarray(waves.get("ECG_Q_Peaks", []), dtype=float)
            s_offsets = np.asarray(waves.get("ECG_S_Offsets", []), dtype=float)
            t_offsets = np.asarray(waves.get("ECG_T_Offsets", []), dtype=float)
            r_peaks_arr = np.asarray(rpeaks["ECG_R_Peaks"], dtype=float)

            n_beats = min(
                len(p_onsets),
                len(q_peaks),
                len(s_offsets),
                len(t_offsets),
                len(r_peaks_arr),
            )
            for b in range(n_beats):
                p_on, q_pk, s_off, t_off, r_pk = (
                    p_onsets[b],
                    q_peaks[b],
                    s_offsets[b],
                    t_offsets[b],
                    r_peaks_arr[b],
                )
                if any(np.isnan([p_on, q_pk, s_off, t_off, r_pk])):
                    continue

                pr = (q_pk - p_on) / fs * 1000.0
                qrs = (s_off - q_pk) / fs * 1000.0
                qt = (t_off - q_pk) / fs * 1000.0

                if b > 0:
                    rr_ms = (r_pk - r_peaks_arr[b - 1]) / fs * 1000.0
                elif b < n_beats - 1:
                    rr_ms = (r_peaks_arr[b + 1] - r_pk) / fs * 1000.0
                else:
                    rr_ms = float("nan")

                if pr > 0 and qrs > 0 and qt > 0 and not np.isnan(rr_ms) and rr_ms > 0:
                    qtc = qt / np.sqrt(rr_ms / 1000.0)
                    pr_list.append(pr)
                    qrs_list.append(qrs)
                    qt_list.append(qt)
                    qtc_list.append(qtc)
        except Exception:
            pass

    def _safe_mean(values: List[float]) -> float:
        """Return the arithmetic mean, or NaN for an empty list."""
        return float(np.mean(values)) if values else float("nan")

    return {
        "pr_interval_ms": _safe_mean(pr_list),
        "qrs_duration_ms": _safe_mean(qrs_list),
        "qt_interval_ms": _safe_mean(qt_list),
        "qtc_interval_ms": _safe_mean(qtc_list),
    }


def compute_hrv_metrics(
    data: np.ndarray, fs: int = 500, channel: int = 0
) -> Dict[str, float]:
    """Compute mean SDNN, RMSSD, mean RR and pNN50 from detected R-peaks.

    Args:
        data: ECG series with shape ``(N, T, C)``.
        fs: Sampling rate in Hz.
        channel: Channel index to analyse.

    Returns:
        Dictionary with ``sdnn_ms``, ``rmssd_ms`` and ``mean_rr_ms`` in
        milliseconds plus ``pnn50_pct`` in percent. Each value is ``NaN`` when
        no series has at least three R-peaks; an empty dictionary is returned
        when NeuroKit2 is unavailable.

    Note (Vietnamese): Cần ít nhất ba đỉnh R để tính khoảng RR.
    """
    if not AVAILABLE_NK:
        return {}

    sdnn_list, rmssd_list, mrr_list, pnn50_list = [], [], [], []

    for sample in data:
        sig = sample[:, channel]
        try:
            _, info = nk.ecg_peaks(sig, sampling_rate=fs)
            r_peaks = info["ECG_R_Peaks"]
            if len(r_peaks) < 3:
                continue
            rri = np.diff(r_peaks) / fs * 1000.0

            sdnn_list.append(float(np.std(rri, ddof=1)))
            rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
            mrr_list.append(float(np.mean(rri)))
            pnn50_list.append(float(np.mean(np.abs(np.diff(rri)) > 50.0) * 100.0))
        except Exception:
            pass

    def _safe_mean(values: List[float]) -> float:
        """Return the arithmetic mean, or NaN for an empty list."""
        return float(np.mean(values)) if values else float("nan")

    return {
        "sdnn_ms": _safe_mean(sdnn_list),
        "rmssd_ms": _safe_mean(rmssd_list),
        "mean_rr_ms": _safe_mean(mrr_list),
        "pnn50_pct": _safe_mean(pnn50_list),
    }


def hrv_comparison(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    fs: int = 500,
    channel: int = 0,
) -> None:
    """Save box plots comparing SDNN and RMSSD for real and synthetic series.

    Args:
        real: Real ECG series with shape ``(N, T, C)``.
        fake: Synthetic ECG series with shape ``(M, T, C)``.
        save_path: Destination image path.
        fs: Sampling rate in Hz.
        channel: Channel index to analyse.

    Returns:
        None. The figure is saved to ``save_path`` and closed; nothing is
        drawn when NeuroKit2 is unavailable.

    Note (Vietnamese): Không vẽ gì nếu NeuroKit2 không khả dụng.
    """
    if not AVAILABLE_NK:
        return

    def collect_hrv(data: np.ndarray) -> Dict[str, List[float]]:
        """Collect SDNN and RMSSD values from every sample on one channel."""
        sdnn_list, rmssd_list = [], []
        for sample in data:
            sig = sample[:, channel]
            try:
                _, info = nk.ecg_peaks(sig, sampling_rate=fs)
                rri = np.diff(info["ECG_R_Peaks"]) / fs * 1000
                if len(rri) >= 2:
                    sdnn_list.append(float(np.std(rri, ddof=1)))
                    rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
            except Exception:
                pass
        return {"SDNN": sdnn_list, "RMSSD": rmssd_list}

    hrv_r = collect_hrv(real)
    hrv_f = collect_hrv(fake)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, key in zip(axes, ["SDNN", "RMSSD"]):
        ax.boxplot([hrv_r[key], hrv_f[key]], labels=["Real", "Synthetic"])
        ax.set_title(f"HRV — {key} (ms)")

    fig.suptitle("HRV Distribution — Real vs Synthetic", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

