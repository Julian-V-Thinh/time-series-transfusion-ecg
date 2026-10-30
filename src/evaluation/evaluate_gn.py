from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.fft import fft, fftfreq
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

try:
    import neurokit2 as nk 
    AVALIBLE_NK =  True 
except ImportError:
    AVALIBLE_NK = False

try:

    import os
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    import tsgm.metrics as tsgm_m
    AVALIBLE_TSGM = True
except ImportError:
    AVALIBLE_TSGM = False
    
"""
Metrics:
    - Fidelity: n-th epochs
        * distance/similarity: 
        MMD                      — distribution distance  (via tsgm)
        Fréchet Time-Series Dist — FID-style distance in feature space | 
        Fréchet Time-Series Distance (FTD)
        #TODO: xem xets lai metric nay xem cai nao thich hop
        DTW 
        Autocorrelation Sim.     — temporal structure diff
        * visualization 
        PCA                      — visualization
        t-SNE                    — visualization
        sample traces            - visualization   
        * statistical validity     
    - Diversity: n-th epoch
        Coverage
        Discriminative Score     — real vs fake classifier (via tsgm)
        FFT Reconstruction Error — spectral amplitude difference
        Reference: TimeGAN: Time-series Generative Adversarial Networks - GS. Jinsung Yoon, GS. Mihaela van der Schaar 
                   FreGAN: Frequency-consistent GAN for Time-series Generation - Viện Khoa học và Công nghệ Tiên tiến Hàn Quốc (KAIST)
                   BeatGAN: Anomalous Time-Series Detection and Generation - 
        Sig-W1 Metric            — path signature Wasserstein-1 distance
        Reference: https://arxiv.org/abs/2206.05064 ???
                   https://gdr-trag.math.cnrs.fr/cirm2021/slides/ni.pdf
            
    - Utility: final check  
        Downstream Effectiveness — train-on-fake/test-on-real accuracy (via tsgm)
    NOTE: trained model to make label for d_syn 
    - Clincal Metric: final check  
        HRV Metrics              — SDNN, RMSSD (via NeuroKit2 / scipy)
        Morphological Intervals  — PR interval, QRS duration, QT/QTc
    - Expert Examinate: surrvey form

"""

# HELP FUNCTION 

def prepare_and_subsample(
    real: np.ndarray,
    fake: np.ndarray,
    labels_real: Optional[np.ndarray] = None,
    labels_fake: Optional[np.ndarray] = None,
    max_samples: int = 500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Transform to Shape(N, seq_len, channels)
    Balancing the samples 
    """
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)

    if real.ndim == 2:
        real = real[..., np.newaxis]
    if fake.ndim == 2:
        fake = fake[..., np.newaxis]

    n = min(len(real), len(fake), max_samples)
    rng = np.random.default_rng(seed)

    idx_r = rng.permutation(len(real))[:n]
    idx_f = rng.permutation(len(fake))[:n]

    sub_r = real[idx_r]
    sub_f = fake[idx_f]
    sub_lr = np.asarray(labels_real)[idx_r] if labels_real is not None else None
    sub_lf = np.asarray(labels_fake)[idx_f] if labels_fake is not None else None

    return sub_r, sub_f, sub_lr, sub_lf

def compute_tsgm_statistics(real: np.ndarray, fake: np.ndarray) -> Dict[str, float]:
    """Gom nhóm các phép đo thống kê từ thư viện tsgm (nếu đã cài đặt)."""
    results = {}
    if not AVALIBLE_TSGM:
        return results

    try:
        results["mmd"] = float(tsgm_m.MMDMetric()(real, fake))
    except Exception as e:
        print(f"[ evaluator ] Lỗi khi tính MMD: {e}")

    try:
        results["entropy_diff"] = abs(
            float(tsgm_m.EntropyMetric()(real)) - float(tsgm_m.EntropyMetric()(fake))
        )
    except Exception:
        pass

    return results  

#%%%%%%%%%%%%%%%%%
# FIDELITY        
#%%%%%%%%%%%%%%%%%
    
    # visualization: PCA & t-SNE, sample traces, FFT comparison
    #%%%%%%%%%%%%%%%%%%%
def plot_pca_tsne(
    real: np.ndarray,
    fake: np.ndarray,
    save_path: Path,
    perplexity: int = 30,
    seed: int = 42,
) -> plt.Figure:
    """Vẽ song song PCA và t-SNE trên một khung hình để dễ đối chiếu."""
    X_real = real.reshape(len(real), -1)
    X_fake = fake.reshape(len(fake), -1)

    # 1. PCA: Fit trên dữ liệu thực, chiếu cả hai lên cùng không gian
    pca = PCA(n_components=2, random_state=seed).fit(X_real)
    pca_r = pca.transform(X_real)
    pca_f = pca.transform(X_fake)

    # 2. t-SNE: Fit chung trên tập hợp nhất
    X_all = np.concatenate([X_real, X_fake], axis=0)
    eff_perp = min(perplexity, max(5, len(X_all) // 4))
    tsne = TSNE(n_components=2, perplexity=eff_perp, random_state=seed)
    emb_all = tsne.fit_transform(X_all)
    tsne_r, tsne_f = emb_all[:len(X_real)], emb_all[len(X_real):]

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
) -> plt.Figure:
    """Vẽ các cặp chuỗi thời gian ngẫu nhiên để kiểm tra hình thái sóng."""
    n_traces = min(n_traces, len(real), len(fake))
    fig, axes = plt.subplots(n_traces, 2, figsize=(12, 2.5 * n_traces), sharex=True)
    if n_traces == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_traces):
        axes[i, 0].plot(real[i, :, channel], color="#1f77b4", lw=1.0)
        axes[i, 0].set_title(f"Real Sample #{i+1}")
        axes[i, 1].plot(fake[i, :, channel], color="#ff7f0e", lw=1.0)
        axes[i, 1].set_title(f"Synthetic Sample #{i+1}")

    fig.suptitle("Waveform Comparison — Real vs Synthetic", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def plot_fft_spectrum(
    real: np.ndarray,
    fake: np.ndarray,
    fs: int,
    save_path: Path,
    channel: int = 0,
) -> plt.Figure:
    """So sánh phổ biên độ tần số trung bình (Mean Amplitude Spectrum)."""
    seq_len = real.shape[1]
    half_len = seq_len // 2
    freqs = fftfreq(seq_len, d=1.0 / fs)[:half_len]

    amp_r = np.mean(np.abs(fft(real[:, :, channel], axis=1))[:, :half_len], axis=0)
    amp_f = np.mean(np.abs(fft(fake[:, :, channel], axis=1))[:, :half_len], axis=0)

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
    # distance/similarity: MMD, FTD, autocorrelation similarity 
    #%%%%%%%%%%%%%%%%%%%%

def compute_frechet_distance(real: np.ndarray, fake: np.ndarray, eps: float = 1e-6) -> float:
    """
    Khoảng cách Fréchet (FTD) trên không gian phẳng với điều chuẩn ma trận (regularization)
    để tránh suy biến số học khi số mẫu nhỏ hơn số chiều.
    """
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)

    mu_r, mu_f = np.mean(X_r, axis=0), np.mean(X_f, axis=0)
    sigma_r = np.cov(X_r, rowvar=False) + np.eye(X_r.shape[1]) * eps
    sigma_f = np.cov(X_f, rowvar=False) + np.eye(X_f.shape[1]) * eps

    diff = mu_r - mu_f
    cov_mean, _ = sqrtm(sigma_r @ sigma_f, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    ftd = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))

    return max(0.0, ftd)


def compute_fft_mae(real: np.ndarray, fake: np.ndarray) -> float:
    """Sai số tuyệt đối trung bình (MAE) giữa hai phổ biên độ FFT."""
    half = real.shape[1] // 2
    amp_r = np.mean(np.abs(fft(real, axis=1))[:, :half, :], axis=0)
    amp_f = np.mean(np.abs(fft(fake, axis=1))[:, :half, :], axis=0)
    return float(np.mean(np.abs(amp_r - amp_f)))


def compute_autocorr_mae(real: np.ndarray, fake: np.ndarray, max_lag: int = 50) -> float:
    """
    Sai số tuyệt đối trung bình của hệ số tự tương quan (ACF) qua các độ trễ (lags).
    Đã được vector hóa để chạy nhanh trên tập mẫu lớn.
    """
    max_lag = min(max_lag, real.shape[1] // 2)

    def _mean_acf(data: np.ndarray) -> np.ndarray:
        x = data[:, :, 0]  # (N, L)
        x_centered = x - np.mean(x, axis=1, keepdims=True)
        var = np.var(x, axis=1) + 1e-12
        acf_lags = []
        for lag in range(1, max_lag):
            cov = np.mean(x_centered[:, :-lag] * x_centered[:, lag:], axis=1)
            acf_lags.append(np.mean(cov / var))
        return np.array(acf_lags)

    acf_r = _mean_acf(real)
    acf_f = _mean_acf(fake)
    return float(np.mean(np.abs(acf_r - acf_f)))


def compute_correlation_mae(real: np.ndarray, fake: np.ndarray) -> float:
    """Sai số tuyệt đối trung bình giữa hai ma trận tương quan chéo theo thời gian/đặc trưng."""
    X_r = real.reshape(len(real), -1)
    X_f = fake.reshape(len(fake), -1)
    corr_r = np.nan_to_num(np.corrcoef(X_r, rowvar=False), nan=0.0)
    corr_f = np.nan_to_num(np.corrcoef(X_f, rowvar=False), nan=0.0)
    return float(np.mean(np.abs(corr_r - corr_f)))


# # via tsgm.metrics
# def mmd(
#     real: np.ndarray, 
#     fake: np.ndarray,
# )-> float:
#     """
#     Maximum Mean Discrepancy (MMD) metric for time-series data.
#     Lower = better distributional match.
#     """ 
#     return float(MMDMetric()(real, fake))
#
#
# def discriminative(
#         real: np.ndarray, 
#         fake: np.ndarray
# ) -> float:
#     """
#
#     """
#     return float(DiscriminativeMetric()(real, fake))
#
# def _predictive(self, real: np.ndarray, fake: np.ndarray) -> float:
#     return float(PredictiveMetric()(real, fake))
#
# def DTW():
#
#
# def fid(q,q):
#     """
#     Reference: https://github.com/spiros/discrete_frechet/blob/master/frechetdist.py
#     or using API from tslear.metrics 
#     """
#
#         output_dir = Path(output_dir)
#         output_dir.mkdir(parents=True, exist_ok=True)
#
#         real_data      = np.asarray(real_data)
#         synthetic_data = np.asarray(synthetic_data)
#
#         # căn bằng số lượng mẫu
#         n = min(len(real_data), len(synthetic_data), self.ecfg.sample_size)
#         idx_real = np.random.permutation(len(real_data))[:n]
#         idx_fake = np.random.permutation(len(synthetic_data))[:n]
#         real = real_data[idx_real]
#         fake = synthetic_data[idx_fake]
#         labels_real_sub = labels_real[idx_real] if labels_real is not None else None
#         labels_fake_sub = labels_fake[idx_fake] if labels_fake is not None else None
#     def _frechet_ts_distance(self, real: np.ndarray, fake: np.ndarray) -> float:
#         """
#         FID-style Fréchet distance computed in the flattened feature space.
#
#         FTD = ||μ_r − μ_f||² + Tr(Σ_r + Σ_f − 2(Σ_r Σ_f)^{1/2})
#
#         Lower = better distributional match.
#
#         Note: đây là approximate FTD không qua neural feature extractor.
#         Để có FTD chính xác hơn, thay X_* bằng activation từ một encoder
#         đã huấn luyện trên ECG.
#         """
#         from scipy.linalg import sqrtm
#
#         X_real = real.reshape(len(real), -1).astype(np.float64)
#         X_fake = fake.reshape(len(fake), -1).astype(np.float64)
#
#         mu_r, mu_f = X_real.mean(axis=0), X_fake.mean(axis=0)
#         sigma_r    = np.cov(X_real, rowvar=False)
#         sigma_f    = np.cov(X_fake, rowvar=False)
#
#         diff       = mu_r - mu_f
#         cov_mean   = sqrtm(sigma_r @ sigma_f)
#
#         # sqrtm có thể trả về complex do floating-point noise nhỏ
#         if np.iscomplexobj(cov_mean):
#             cov_mean = cov_mean.real
#
#         ftd = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * cov_mean))
#         return ftd
#
#
# def correlation_similarity:
#     """
#     Reference: https://github.com/yuta-hi/pytorch_similarity
#
#     """
#
#
#

#%%%%%%%%%%%%%%%%
# DIVERSITY 
#%%%%%%%%%%%%%%%%
    
# # via tsgm.metrics
# def entropy(
#
# ): 
#
# #via tsgm.metrics
# def shannon_entropy():
#
# # via tsgm.metrics
# def pairwawise_distance():
#
# def coverage(): 
#

# #%%%%%%%%%%%%%%%%
# # CLINCAL  
# #%%%%%%%%%%%%%%%%
#  def compute_hrv_metrics(data: np.ndarray, fs: int = 500, channel: int = 0) -> Dict[str, float]:
#     """Trích xuất SDNN, RMSSD, Mean RR và pNN50 trên toàn tập dữ liệu."""
#     if not AVALIABLE_NK:
#         return {}
#
#     sdnn_l, rmssd_l, mrr_l, pnn50_l = [], [], [], []
#     for sample in data:
#         sig = sample[:, channel]
#         try:
#             _, info = nk.ecg_peaks(sig, sampling_rate=fs)
#             r_peaks = info["ECG_R_Peaks"]
#             if len(r_peaks) < 3:
#                 continue
#             rri = np.diff(r_peaks) / fs * 1000.0  # Đổi sang ms
#             diff_rri = np.diff(rri)
#
#             sdnn_l.append(float(np.std(rri, ddof=1)))
#             rmssd_l.append(float(np.sqrt(np.mean(diff_rri ** 2))))
#             mrr_l.append(float(np.mean(rri)))
#             pnn50_l.append(float(np.mean(np.abs(diff_rri) > 50.0) * 100.0))
#         except Exception:
#             continue
#
#     def _mean(lst):
#         return float(np.mean(lst)) if lst else float("nan")
#
#     return {
#         "sdnn_ms": _mean(sdnn_l),
#         "rmssd_ms": _mean(rmssd_l),
#         "mean_rr_ms": _mean(mrr_l),
#         "pnn50_pct": _mean(pnn50_l),
#         "valid_hrv_ratio": len(sdnn_l) / max(1, len(data)),  # Tỉ lệ mẫu tìm được đỉnh R hợp lệ
#     }
#
#
# def compute_morphology_metrics(data: np.ndarray, fs: int = 500, channel: int = 0) -> Dict[str, float]:
#     """
#     Trích xuất khoảng PR, QRS, QT và QTc (Bazett).
#     Sử dụng kiểm tra đồng bộ chỉ số (index-aligned) theo từng nhịp R để tránh lệch pha.
#     """
#     if not AVALIABLE_NK:
#         return {}
#
#     pr_l, qrs_l, qt_l, qtc_l = [], [], [], []
#     for sample in data:
#         sig = sample[:, channel]
#         try:
#             _, rpeaks_info = nk.ecg_peaks(sig, sampling_rate=fs)
#             r_peaks = rpeaks_info["ECG_R_Peaks"]
#             if len(r_peaks) < 2:
#                 continue
#
#             _, waves = nk.ecg_delineate(sig, rpeaks_info, sampling_rate=fs, method="dwt")
#             p_onsets = waves.get("ECG_P_Onsets", [])
#             q_peaks = waves.get("ECG_Q_Peaks", [])
#             s_offsets = waves.get("ECG_S_Offsets", [])
#             t_offsets = waves.get("ECG_T_Offsets", [])
#
#             # Đảm bảo độ dài danh sách điểm mốc khớp với số lượng đỉnh R
#             n_beats = len(r_peaks)
#             if not all(len(lst) == n_beats for lst in [p_onsets, q_peaks, s_offsets, t_offsets]):
#                 continue
#
#             for b in range(n_beats):
#                 p_on, q_pk, r_pk, s_off, t_off = (
#                     p_onsets[b], q_peaks[b], r_peaks[b], s_offsets[b], t_offsets[b]
#                 )
#                 if any(np.isnan([p_on, q_pk, r_pk, s_off, t_off])):
#                     continue
#
#                 # Kiểm tra thứ tự sinh lý hợp lệ: P_onset < Q_peak < R_peak < S_offset < T_offset
#                 if not (p_on < q_pk <= r_pk <= s_off < t_off):
#                     continue
#
#                 pr = (q_pk - p_on) / fs * 1000.0
#                 qrs = (s_off - q_pk) / fs * 1000.0
#                 qt = (t_off - q_pk) / fs * 1000.0
#
#                 rr_ms = (
#                     (r_pk - r_peaks[b - 1]) / fs * 1000.0 if b > 0
#                     else (r_peaks[b + 1] - r_pk) / fs * 1000.0
#                 )
#                 if rr_ms > 200.0:  # Ngưỡng RR tối thiểu hợp lý (tương ứng < 300 bpm)
#                     qtc = qt / np.sqrt(rr_ms / 1000.0)
#                     pr_l.append(pr)
#                     qrs_l.append(qrs)
#                     qt_l.append(qt)
#                     qtc_l.append(qtc)
#         except Exception:
#             continue
#
#     def _mean(lst):
#         return float(np.mean(lst)) if lst else float("nan")
#
#     return {
#         "pr_ms": _mean(pr_l),
#         "qrs_ms": _mean(qrs_l),
#         "qt_ms": _mean(qt_l),
#         "qtc_ms": _mean(qtc_l),
#     }   
#     # morphological intervals: PR interval, QRS duration, QT/QTc 
#     #%%%%%%%%%%%%%%%%%%%%%%%%
#
# # #
# # #     # ──────────────────────────────────────────────────────
# # #     # Morphological Interval Deviations  (requires NeuroKit2)
# # #     # ──────────────────────────────────────────────────────
# # #
# # #     def extract_morphology(self, data: np.ndarray) -> Dict[str, float]:
# # #         """
# # #         Đo và so sánh độ dài (ms) của các khoảng sinh lý ECG:
# # #             - PR interval   : Từ đầu sóng P đến đầu phức bộ QRS.
# # #             - QRS duration  : Thời gian phức bộ QRS.
# # #             - QT interval   : Từ đầu QRS đến cuối sóng T.
# # #             - QTc interval  : QT hiệu chỉnh theo nhịp tim (công thức Bazett:
# # #                               QTc = QT / √(RR/1000)).
# # #
# # #         Sử dụng nk.ecg_delineate (wavelet method) để xác định vị trí các
# # #         điểm sóng P, Q, R, S, T trên từng beat.
# # #
# # #         Parameters
# # #         ----------
# # #         data : (n, seq_len, features)
# # #
# # #         Returns
# # #         -------
# # #         dict với giá trị trung bình (ms) qua toàn bộ beat hợp lệ.
# # #         """
# # #         pr_list, qrs_list, qt_list, qtc_list = [], [], [], []
# # #
# # #         for sample in data:
# # #             sig = sample[:, 0]
# # #             try:
# # #                 _, rpeaks = nk.ecg_peaks(sig, sampling_rate=self.fs)
# # #                 _, waves  = nk.ecg_delineate(
# # #                     sig,
# # #                     rpeaks,
# # #                     sampling_rate=self.fs,
# # #                     method="dwt",
# # #                 )
# # #
# # #                 p_onsets   = np.asarray(waves.get("ECG_P_Onsets",  []), dtype=float)
# # #                 q_peaks    = np.asarray(waves.get("ECG_Q_Peaks",   []), dtype=float)
# # #                 s_offsets  = np.asarray(waves.get("ECG_S_Offsets", []), dtype=float)
# # #                 t_offsets  = np.asarray(waves.get("ECG_T_Offsets", []), dtype=float)
# # #                 r_peaks_arr= np.asarray(rpeaks["ECG_R_Peaks"],          dtype=float)
# # #
# # #                 n_beats = min(
# # #                     len(p_onsets), len(q_peaks),
# # #                     len(s_offsets), len(t_offsets),
# # #                     len(r_peaks_arr),
# # #                 )
# # #                 for b in range(n_beats):
# # #                     p_on  = p_onsets[b]
# # #                     q_pk  = q_peaks[b]
# # #                     s_off = s_offsets[b]
# # #                     t_off = t_offsets[b]
# # #                     r_pk  = r_peaks_arr[b]
# # #
# # #                     if any(np.isnan([p_on, q_pk, s_off, t_off, r_pk])):
# # #                         continue
# # #
# # #                     fs = self.fs
# # #                     pr  = (q_pk  - p_on)  / fs * 1000.0
# # #                     qrs = (s_off - q_pk)  / fs * 1000.0
# # #                     qt  = (t_off - q_pk)  / fs * 1000.0
# # #
# # #                     # RR в мс для Bazett
# # #                     if b > 0:
# # #                         rr_ms = (r_pk - r_peaks_arr[b - 1]) / fs * 1000.0
# # #                     elif b < n_beats - 1:
# # #                         rr_ms = (r_peaks_arr[b + 1] - r_pk) / fs * 1000.0
# # #                     else:
# # #                         rr_ms = float("nan")
# # #
# # #                     if (
# # #                         pr  > 0 and qrs > 0 and qt > 0
# # #                         and not np.isnan(rr_ms) and rr_ms > 0
# # #                     ):
# # #                         qtc = qt / np.sqrt(rr_ms / 1000.0)   # Bazett correction
# # #                         pr_list.append(pr)
# # #                         qrs_list.append(qrs)
# # #                         qt_list.append(qt)
# # #                         qtc_list.append(qtc)
# # #
# # #             except Exception:
# # #                 pass  # delineation có thể thất bại trên signal quá nhiễu
# # #
# # #         def _safe_mean(lst: list) -> float:
# # #             return float(np.mean(lst)) if lst else float("nan")
# # #
# # #         return {
# # #             "pr_interval_ms":  _safe_mean(pr_list),
# # #             "qrs_duration_ms": _safe_mean(qrs_list),
# # #             "qt_interval_ms":  _safe_mean(qt_list),
# # #             "qtc_interval_ms": _safe_mean(qtc_list),
# # #         }
#     # HRV metrics: SDNN, RMSSD, mean RR, pnn50 
#     #%%%%%%%%%%%%%%%%%%%%%%%
#
# # #     # ──────────────────────────────────────────────────────
# # #     # HRV Metrics  (requires NeuroKit2)
# # #     # ──────────────────────────────────────────────────────
# # #
# # #     def extract_hrv_stats(self, data: np.ndarray) -> Dict[str, float]:
# # #         """
# # #         Trích xuất các chỉ số HRV từ tập dữ liệu ECG.
# # #
# # #         Sử dụng NeuroKit2 để phát hiện đỉnh R (Pan-Tompkins), sau đó tính:
# # #             - SDNN  : Độ lệch chuẩn các khoảng R-R (ms) — đo HRV tổng thể.
# # #             - RMSSD : Căn bậc hai trung bình bình phương các hiệu R-R liên tiếp (ms)
# # #                       — đo biến thiên ngắn hạn / phó giao cảm.
# # #             - mean_rr : Khoảng R-R trung bình (ms) — tương ứng nhịp tim trung bình.
# # #             - pnn50  : Tỉ lệ % cặp R-R liên tiếp có |ΔRR| > 50 ms.
# # #
# # #         Parameters
# # #         ----------
# # #         data : (n, seq_len, features) — kênh đầu tiên được dùng làm ECG lead.
# # #
# # #         Returns
# # #         -------
# # #         dict với giá trị trung bình qua toàn bộ n mẫu.
# # #         """
# # #         sdnn_list, rmssd_list, mrr_list, pnn50_list = [], [], [], []
# # #
# # #         for sample in data:
# # #             sig = sample[:, 0]
# # #             try:
# # #                 _, info = nk.ecg_peaks(sig, sampling_rate=self.fs)
# # #                 r_peaks = info["ECG_R_Peaks"]
# # #                 if len(r_peaks) < 3:
# # #                     continue
# # #                 rri = np.diff(r_peaks) / self.fs * 1000.0  # samples → ms
# # #
# # #                 sdnn_list.append(float(np.std(rri, ddof=1)))
# # #                 rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
# # #                 mrr_list.append(float(np.mean(rri)))
# # #                 pnn50_list.append(float(np.mean(np.abs(np.diff(rri)) > 50.0) * 100.0))
# # #             except Exception:
# # #                 pass  # R-peak detection có thể thất bại trên signal nhiễu nhiều
# # #
# # #         def _safe_mean(lst: list) -> float:
# # #             return float(np.mean(lst)) if lst else float("nan")
# # #
# # #         return {
# # #             "sdnn_ms":   _safe_mean(sdnn_list),
# # #             "rmssd_ms":  _safe_mean(rmssd_list),
# # #             "mean_rr_ms": _safe_mean(mrr_list),
# # #             "pnn50_pct": _safe_mean(pnn50_list),
# # #         }
# # def hrv_comparison(
# #     real: np.ndarray,
# #     fake: np.ndarray,
# #     save_path: Path,
# # ):
# #     """Box-plot so sánh SDNN và RMSSD giữa real và synthetic."""
# #     def collect_hrv(data: np.ndarray) -> Dict[str, List[float]]:
# #         sdnn_list, rmssd_list = [], []
# #         for sample in data:
# #             sig = sample[:, 0]
# #             try:
# #                 _, info = nk.ecg_peaks(sig, sampling_rate=self.fs)
# #                 rri = np.diff(info["ECG_R_Peaks"]) / self.fs * 1000  # ms
# #                 if len(rri) >= 2:
# #                     sdnn_list.append(float(np.std(rri, ddof=1)))
# #                     rmssd_list.append(float(np.sqrt(np.mean(np.diff(rri) ** 2))))
# #             except Exception:
# #                 pass
# #         return {"SDNN": sdnn_list, "RMSSD": rmssd_list}
# #
# #     hrv_r = collect_hrv(real)
# #     hrv_f = collect_hrv(fake)
# #
# #     fig, axes = plt.subplots(1, 2, figsize=(10, 5))
# #     for ax, key in zip(axes, ["SDNN", "RMSSD"]):
# #         ax.boxplot([hrv_r[key], hrv_f[key]], labels=["Real", "Synthetic"])
# #         ax.set_title(f"HRV — {key} (ms)")
# #
# #     fig.suptitle("HRV Distribution — Real vs Synthetic", fontsize=13)
# #     fig.tight_layout()
# #     fig.savefig(save_path, dpi=120)
# #     plt.close(fig)
# #
# #
# #%%%%%%%%%%%%%%%%
# # UTILITY 
# #%%%%%%%%%%%%%%%%
# def compute_downstream_tstr(
#     real: np.ndarray,
#     fake: np.ndarray,
#     labels_real: np.ndarray,
#     labels_fake: np.ndarray,
#     classifier_type: str = "knn",
#     n_splits: int = 5,
# ) -> float:
#     """
#     Đánh giá Train-on-Synthetic, Test-on-Real (TSTR).
#     Hoạt động độc lập qua scikit-learn hoặc tsgm.
#     """
#     X_real = real.reshape(len(real), -1)
#     X_fake = fake.reshape(len(fake), -1)
#
#     clf_name = classifier_type.lower()
#     if clf_name == "svm":
#         clf = SVC(kernel="rbf", C=1.0)
#     elif clf_name == "rf":
#         clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
#     else:
#         clf = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
#
#     if AVALIBLE_TSGM:
#         metric = tsgm_m.DownstreamEffectivenessMetric(clf, n_splits=n_splits)
#         return float(metric(X_real, labels_real, X_fake, labels_fake))
#     else:
#         # Fallback trực tiếp bằng scikit-learn nếu không dùng tsgm
#         from sklearn.model_selection import StratifiedKFold
#         from sklearn.metrics import f1_score
#         clf.fit(X_fake, labels_fake)
#         skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
#         scores = []
#         for _, test_idx in skf.split(X_real, labels_real):
#             preds = clf.predict(X_real[test_idx])
#             scores.append(f1_score(labels_real[test_idx], preds, average="macro"))
#         return float(np.mean(scores))
# # # # primary : Macro-F1, AUROC, AUPRC, accuracy, precision, recall, specificity, sensitivity
# # #
# # # def _downstream(
# # #     self,
# # #     real:        np.ndarray,
# # #     fake:        np.ndarray,
# # #     labels_real: np.ndarray,
# # #     labels_fake: np.ndarray,
# # #     cfg:         DictConfig,
# # # )-> float:
# # #         """
# # #         Downstream Effectiveness (Train-on-Synthetic / Test-on-Real).
# # #
# # #
# # #         ─────────────────────
# # #         DownstreamEffectivenessMetric nhận vào:
# # #             - classifier   : sklearn estimator (KNN / SVM / RF, ...)
# # #             - n_splits     : số fold cho StratifiedKFold CV trên real test set
# # #
# # #         Nó sẽ:
# # #             1. Fit classifier trên (fake, labels_fake).
# # #             2. Evaluate trên (real, labels_real) với n_splits-fold CV.
# # #             3. Trả về accuracy trung bình → cao hơn là synthetic tốt hơn.
# # #
# # #         Parameters
# # #         ----------
# # #         cfg.classifier : "knn" | "svm" | "rf"  (default "knn")
# # #         cfg.n_splits   : int                    (default 5)
# # #
# # #         Returns
# # #         -------
# # #         float — mean downstream accuracy trên real test set.
# # #         """
# # #         from sklearn.neighbors import KNeighborsClassifier
# # #         from sklearn.svm import SVC
# # #         from sklearn.ensemble import RandomForestClassifier
# # #
# # #         classifier_name = cfg.get("classifier", "knn").lower()
# # #         n_splits        = int(cfg.get("n_splits", 5))
# # #
# # #         # Flatten time-series thành vector đặc trưng cho sklearn classifier
# # #         # shape (n, seq_len, features) → (n, seq_len * features)
# # #         real_2d = real.reshape(len(real), -1)
# # #         fake_2d = fake.reshape(len(fake), -1)
# # #
# # #         if classifier_name == "svm":
# # #             clf = SVC(kernel="rbf", C=1.0, probability=False)
# # #         elif classifier_name == "rf":
# # #             clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
# # #         else:  # default: knn
# # #             clf = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
# # #
# # #         metric = DownstreamEffectivenessMetric(
# # #             clf,
# # #             n_splits=n_splits,
# # #         )
# # #         score = metric(
# # #             real_2d,   labels_real,   # test set
# # #             fake_2d,   labels_fake,   # training set (synthetic)
# # #         )
# # #         return float(score)
# # # # Call the model make label for synthetic data 
# # # # Example for CustomEvaluator implements an evaluation strategy 
# # # #         to measure the performance gain of a downstream model when synthetic data are used
# # # # from tsgm.models import zoo
# # # # from tsgm.metrics import DownstreamPerformanceMetric
# # # # define d_real , d_syn , d_test , and CustomEvaluator
# # #
# # #             # ── Downstream Effectiveness ───────────────────
# # #             ds_cfg = getattr(self.ecfg, "downstream", None)
# # #             if ds_cfg and ds_cfg.get("enabled", False):
# # #                 if labels_real_sub is not None and labels_fake_sub is not None:
# # #                     metrics["downstream_effectiveness"] = self._downstream(
# # #                         real, fake,
# # #                         labels_real_sub, labels_fake_sub,
# # #                         ds_cfg,
# # #                     )
# # #                 else:
# # #                     print(
# # #                         "[evaluator] downstream_effectiveness requires labels_real "
# # #                         "and labels_fake — skipping."
# # #                     )
# # #         cfg.evaluation.downstream      — sub-config cho DownstreamEffectiveness (optional)
# # #             .enabled        : bool  (default False)
# # #             .classifier     : str   "knn" | "svm" | "rf"  (default "knn")
# # #             .n_splits       : int   số fold CV  (default 5)
# # #             .labels_real    : list  nhãn tương ứng real_data  (required)
# # #             .labels_fake    : list  nhãn tương ứng synthetic_data (required)
# # # downstream_model = zoo["clf_cl_n"](
# # #         seq_len , feat_dim , n_classes , n_conv_lstm_blocks=1).model
# # #     downstream_model.compile(loss=’binary_crossentropy’, optimizer=’adam’,
# # #     metrics =[ ’ accuracy ’ ])
# # #
# # # # Custom Evaluator is a user ’s class for evaluation
# # #     evaluator = CustomEvaluator(downstream_model)
# # # downstream_perf_metric = DownstreamPerformanceMetric(evaluator)
# # #     print(downstream_perf_metric(d_real,d_syn,d_test))
# # #
#
    

def evaluate_training_step(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    output_dir: str | Path,
    epoch: int,
    fs: int = 500,
    max_samples: int = 250,
    writer: Any = None,
) -> Dict[str, float]:
    """
    Hàm gọn nhẹ dùng để gọi sau mỗi N epochs trong vòng lặp huấn luyện.
    Chỉ tính các chỉ số nhanh và xuất biểu đồ kiểm tra trực quan.
    """
    out_path = Path(output_dir) / f"epoch_{epoch:04d}"
    out_path.mkdir(parents=True, exist_ok=True)

    real, fake, _, _ = prepare_and_subsample(
        real_data, synthetic_data, max_samples=max_samples
    )

    # 1. Tính các độ đo nhanh
    metrics = {
        "ftd": compute_frechet_distance(real, fake),
        "fft_mae": compute_fft_mae(real, fake),
        "autocorr_mae": compute_autocorr_mae(real, fake, max_lag=50),
        "corr_mae": compute_correlation_mae(real, fake),
    }

    # 2. Vẽ và lưu hình ảnh
    fig_emb = plot_pca_tsne(real, fake, out_path / "pca_tsne.png")
    fig_wav = plot_sample_traces(real, fake, out_path / "traces.png", n_traces=3)
    fig_fft = plot_fft_spectrum(real, fake, fs=fs, save_path=out_path / "fft.png")

    # 3. Ghi nhận vào TensorBoard (nếu truyền writer vào)
    if writer is not None:
        for k, v in metrics.items():
            writer.add_scalar(f"eval/{k}", v, epoch)
        writer.add_figure("eval_plots/pca_tsne", fig_emb, epoch)
        writer.add_figure("eval_plots/traces", fig_wav, epoch)
        writer.add_figure("eval_plots/fft", fig_fft, epoch)

    plt.close("all")

    with open(out_path / "metrics_step.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# def main():
#
#     from torch.utils.tensorboard import SummaryWriter
#
#     import numpy as np
#     import functools
#     import sklearn
#     import os
#     os.environ['CUDA_VISIBLE_DEVICES'] = '0'
#     os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
#
#
#
#     # =====================================================
#     # CONFIG
#     # =====================================================
#
#     OUTPUT_DIR = Path("artifacts/evaluation_test")
#     LOG_DIR = OUTPUT_DIR / "tensorboard"
#
#     N_SAMPLES = 250
#     SEQ_LEN = 187
#     CHANNELS = 1
#     FS = 360
#     EPOCH = 10
#
#     np.random.seed(42)
#
#
#     # =====================================================
#     # DUMMY DATA
#     # =====================================================
#
#     # Real data: (N, T, C)
#     real_data = np.random.randn(
#         N_SAMPLES, SEQ_LEN, CHANNELS
#     ).astype(np.float32)
#
#     # Synthetic data: (N, T, C)
#     synthetic_data = (
#         np.random.randn(N_SAMPLES, SEQ_LEN, CHANNELS) * 0.8
#     ).astype(np.float32)
#
#
#     # =====================================================
#     # RUN EVALUATION
#     # =====================================================
#
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#
#     writer = SummaryWriter(log_dir=str(LOG_DIR))
#
#     try:
#         metrics = evaluate_training_step(
#             real_data=real_data,
#             synthetic_data=synthetic_data,
#             output_dir=OUTPUT_DIR,
#             epoch=EPOCH,
#             fs=FS,
#             max_samples=250,
#             writer=writer,
#         )
#
#         writer.flush()
#
#     finally:
#         writer.close()
#
#
#     # =====================================================
#     # CHECK RESULTS
#     # =====================================================
#
#     print("\n========== EVALUATION RESULTS ==========")
#
#     for name, value in metrics.items():
#         print(f"{name}: {value}")
#
#         assert np.isfinite(value), f"Invalid metric: {name}"
#
#     print("\n========== OUTPUT FILES ==========")
#
#     epoch_dir = OUTPUT_DIR / f"epoch_{EPOCH:04d}"
#
#     for file in epoch_dir.iterdir():
#         print(file)
#
#     print("\nEvaluation test completed!")
#
#
# if __name__ == "__main__":
#     main()

# def evaluate_final_checkpoint(
#     real_data: np.ndarray,
#     synthetic_data: np.ndarray,
#     output_dir: str | Path,
#     labels_real: Optional[np.ndarray] = None,
#     labels_fake: Optional[np.ndarray] = None,
#     fs: int = 500,
#     max_samples: int = 1000,
# ) -> Dict[str, Any]:
#     """
#     Hàm đánh giá toàn diện dành cho mô hình tốt nhất (Best Checkpoint).
#     Bao gồm đầy đủ: Phân phối thống kê + Hình thái học lâm sàng (HRV, P-QRS-T) + TSTR.
#     """
#     out_path = Path(output_dir)
#     out_path.mkdir(parents=True, exist_ok=True)
#
#     real, fake, l_real, l_fake = prepare_and_subsample(
#         real_data, synthetic_data, labels_real, labels_fake, max_samples=max_samples
#     )
#
#     # 1. Chạy các chỉ số cơ bản và biểu đồ
#     metrics: Dict[str, Any] = evaluate_training_step(
#         real, fake, out_path, epoch=0, fs=fs, max_samples=max_samples
#     )
#     metrics.update(compute_tsgm_statistics(real, fake))
#
#     # 2. Chạy đánh giá lâm sàng (HRV & Hình thái sóng)
#     if AVALIABLE_NK:
#         hrv_r = compute_hrv_metrics(real, fs=fs)
#         hrv_f = compute_hrv_metrics(fake, fs=fs)
#         for k in hrv_r:
#             metrics[f"hrv_{k}_real"] = hrv_r[k]
#             metrics[f"hrv_{k}_fake"] = hrv_f[k]
#             metrics[f"hrv_{k}_abs_diff"] = abs(hrv_r[k] - hrv_f[k])
#
#         morph_r = compute_morphology_metrics(real, fs=fs)
#         morph_f = compute_morphology_metrics(fake, fs=fs)
#         for k in morph_r:
#             metrics[f"morph_{k}_real"] = morph_r[k]
#             metrics[f"morph_{k}_fake"] = morph_f[k]
#             metrics[f"morph_{k}_abs_diff"] = abs(morph_r[k] - morph_f[k])
#
#     # 3. Chạy đánh giá TSTR (nếu có nhãn)
#     if l_real is not None and l_fake is not None:
#         for clf_type in ["knn", "rf"]:
#             metrics[f"downstream_tstr_{clf_type}"] = compute_downstream_tstr(
#                 real, fake, l_real, l_fake, classifier_type=clf_type
#             )
#
#     # 4. Lưu kết quả tổng hợp
#     with open(out_path / "final_evaluation_report.json", "w", encoding="utf-8") as f:
#         json.dump(metrics, f, indent=2)
#
#     return metrics
#


   
# # class GenerationEvaluator:
# #     """
# #
# #     Parameters
# #     ----------
# #     cfg : DictConfig — evaluation block từ train_config.yaml
# #         cfg.evaluation.sample_size
# #         cfg.evaluation.autocorr_lag
# #         cfg.evaluation.tsne_perplexity
# #         cfg.evaluation.sampling_rate   — Hz (default 500)
# #         cfg.evaluation.sigw1           — sub-config cho SigW1 (optional)
# #     """
# #
# #     def __init__(self, cfg: DictConfig):
# #         self.ecfg = cfg.evaluation
# #         self.fs: int = int(getattr(self.ecfg, "sampling_rate", 500))
# #
# #     def evaluate(
# #         self,
# #         real_data:      np.ndarray,             # (N, seq_len, features)
# #         synthetic_data: np.ndarray,             # (N, seq_len, features)
# #         output_dir:     str | Path,
# #         labels_real:    Optional[np.ndarray] = None,   # (N,) nhãn cho real
# #         labels_fake:    Optional[np.ndarray] = None,   # (N,) nhãn cho synthetic
# #     ) -> Dict[str, Any]:
# #         output_dir = Path(output_dir)
# #         output_dir.mkdir(parents=True, exist_ok=True)
# #
# #         real_data      = np.asarray(real_data)
# #         synthetic_data = np.asarray(synthetic_data)
# #
# #         # căn bằng số lượng mẫu
# #         n = min(len(real_data), len(synthetic_data), self.ecfg.sample_size)
# #         idx_real = np.random.permutation(len(real_data))[:n]
# #         idx_fake = np.random.permutation(len(synthetic_data))[:n]
# #         real = real_data[idx_real]
# #         fake = synthetic_data[idx_fake]
# #         labels_real_sub = labels_real[idx_real] if labels_real is not None else None
# #         labels_fake_sub = labels_fake[idx_fake] if labels_fake is not None else None
# #
# #
# #
# #         # ── correlation metrics ────────────────────────────
# #         metrics["correlation_similarity"]     = self._correlation_sim(real, fake)
# #         metrics["autocorrelation_similarity"] = self._autocorr_sim(real, fake)
# #
# #         # ── Sig-W1 metric (optional) ───────────────────────
# #         sigw1_cfg = getattr(self.ecfg, "sigw1", None)
# #         if sigw1_cfg and sigw1_cfg.get("enabled", False):
# #             if _SIGNATORY_AVAILABLE:
# #                 metrics["sigw1"] = self._sigw1(real, fake, sigw1_cfg)
# #             else:
# #                 print("[evaluator] signatory not installed — cannot compute SigW1 metric.")
# #
# #         # ── FFT Reconstruction Error ───────────────────────
# #         metrics["fft_reconstruction_error"] = self._fft_error(real, fake)
# #
# #         # ── HRV metrics (requires NeuroKit2) ──────────────
# #         if _NEUROKIT_AVAILABLE:
# #             hrv_real = self._extract_hrv_stats(real)
# #             hrv_fake = self._extract_hrv_stats(fake)
# #             for key in hrv_real:
# #                 metrics[f"hrv_{key}_real"] = hrv_real[key]
# #                 metrics[f"hrv_{key}_fake"] = hrv_fake[key]
# #                 metrics[f"hrv_{key}_diff"] = abs(hrv_real[key] - hrv_fake[key])
# #         else:
# #             print("[evaluator] neurokit2 not installed — skipping HRV metrics.")
# #
# #         # ── Morphological interval deviations ─────────────
# #         if _NEUROKIT_AVAILABLE:
# #             morph_real = self._extract_morphology(real)
# #             morph_fake = self._extract_morphology(fake)
# #             for key in morph_real:
# #                 metrics[f"morph_{key}_real"] = morph_real[key]
# #                 metrics[f"morph_{key}_fake"] = morph_fake[key]
# #                 metrics[f"morph_{key}_diff"] = abs(morph_real[key] - morph_fake[key])
# #         else:
# #             print("[evaluator] neurokit2 not installed — skipping morphological metrics.")
# #
# #
# #         # ── persist ────────────────────────────────────────
# #         with open(output_dir / "metrics.json", "w") as f:
# #             json.dump(metrics, f, indent=2)
# #
# #         return metrics
# #
# #     # ──────────────────────────────────────────────────────
# #     # Correlation metrics
# #     # ──────────────────────────────────────────────────────
# #
# #     def _correlation_sim(self, real: np.ndarray, fake: np.ndarray) -> float:
# #         """Mean absolute difference of feature correlation matrices. Lower = better."""
# #         flat_real = real.reshape(len(real), -1)
# #         flat_fake = fake.reshape(len(fake), -1)
# #         corr_real = np.corrcoef(flat_real.T)
# #         corr_fake = np.corrcoef(flat_fake.T)
# #         return float(np.mean(np.abs(corr_real - corr_fake)))
# #
# #     def _autocorr_sim(self, real: np.ndarray, fake: np.ndarray) -> float:
# #         """Mean absolute difference of average ACF. Lower = better temporal structure."""
# #         lag = self.ecfg.autocorr_lag
# #
# #         def acf_series(x: np.ndarray) -> np.ndarray:
# #             x = x.flatten()
# #             return np.array([pearsonr(x[:-l], x[l:])[0] for l in range(1, lag)])
# #
# #         real_acf = np.mean([acf_series(s) for s in real], axis=0)
# #         fake_acf = np.mean([acf_series(s) for s in fake], axis=0)
# #         return float(np.mean(np.abs(real_acf - fake_acf)))
# #
# #     # ──────────────────────────────────────────────────────
# #     # Sig-W1 metric (optional)
# #     # ──────────────────────────────────────────────────────
# #
# #     def _sigw1(self, real: np.ndarray, fake: np.ndarray, cfg: DictConfig) -> float:
# #         """
# #         Tính Sig-W1: RMSE giữa expected signature của real và fake.
# #         real, fake: numpy arrays shape (n, seq_len, features)
# #         """
# #         import torch
# #
# #         real_t = torch.from_numpy(real).float()
# #         fake_t = torch.from_numpy(fake).float()
# #
# #         augmentations = []
# #         aug_names = cfg.get("augmentations", [])
# #         if "add_time" in aug_names:
# #             augmentations.append(AddTime())
# #         if "scale" in aug_names:
# #             scale_val = cfg.get("scale_value", 1.0)
# #             augmentations.append(Scale(scale_val))
# #
# #         depth     = cfg.get("depth", 4)
# #         normalise = cfg.get("normalise", True)
# #
# #         metric = SigW1Metric(
# #             real_data=real_t,
# #             depth=depth,
# #             augmentations=tuple(augmentations),
# #             normalise=normalise,
# #         )
# #         score = metric(fake_t)
# #         return float(score.cpu().numpy())
# #
# #     # ──────────────────────────────────────────────────────
# #     # FFT Reconstruction Error
# #     # ──────────────────────────────────────────────────────
# #
# #     def _fft_error(self, real: np.ndarray, fake: np.ndarray) -> float:
# #         """
# #         Mean absolute difference between average FFT amplitude spectra.
# #
# #         Thực hiện biến đổi Fourier nhanh trên từng đoạn ECG, lấy biên độ phổ
# #         tần số trung bình của tập real và tập fake rồi tính MAE.
# #
# #         Lower = better spectral fidelity.
# #         """
# #         def mean_amplitude(data: np.ndarray) -> np.ndarray:
# #             # (n, seq_len, features) → dùng tất cả features, trung bình qua n
# #             # shape after fft: (n, seq_len//2, features)
# #             amps = np.abs(fft(data, axis=1))[:, : data.shape[1] // 2, :]
# #             return np.mean(amps, axis=0)   # (seq_len//2, features)
# #
# #         amp_real = mean_amplitude(real)
# #         amp_fake = mean_amplitude(fake)
# #         return float(np.mean(np.abs(amp_real - amp_fake)))
