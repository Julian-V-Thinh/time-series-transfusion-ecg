from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

curr_dir = Path(__file__).resolve()
root_dir = curr_dir.parents[3]          # <root>/src/data/preprocessing/<file>
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.data.ecg_preprocessing import preprocess_record

from src.utils.utils import (
    load_raw_record,
    shuffle_with_trace,
    build_run_folder_name,
    save_segmentation_artifacts,
)

"""
Fixed-Length: 
    - HardFixedWindowing: each segment equal sibling and cut from zero to end 
    - SortFixedWindowing: each segment equal sibling, changing stride with different beat label, and cut from zero to end
    - FixedRpeakWindowing: segment equal R-peal with [R-pre;R+post] 
    - FixedRRintervalL segment equual R-R inverval with [R--R-pre:R--R+post]
Variable-Length:
    - AdaptiveRpeakWindowing: segment with around R-peak
    - AdaptiveRRintervalWindowing: segment with around R--R interval 

With the adaptive segments:  calculate the statistics and resampling to standardize the length
Fixed-Length:
    - HardFixedWindowing:  cắt đều từ đầu đến cuối, stride cố định   (đã cài)
    - FixedRpeakWindowing: [R-pre ; R+post]                           (TODO)
    - FixedRRinterval:     [R_i - pre ; R_{i+1} + post]               (TODO)
Variable-Length:
    - AdaptiveRpeakWindowing / AdaptiveRRintervalWindowing            (TODO)
    -> thống kê độ dài rồi resampling để chuẩn hoá.

Luồng: load_raw_record -> preprocess_record (bandpass + minmax scaler)
       -> windower.apply -> gom + trace -> shuffle -> save artifacts.
"""


## QRS_detection: Reference https://github.com/adityatripathiiit/Pan_Tompkins_QRS_Detection/tree/master

###############
# Help Function
###############

#******************************************************************************
#%%%%%%%%%%%%%% WINDOWING 
#==============================================================================

class BaseWindower:
    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """signals: (T, leads) -> windows (N, seq_len, leads), spans [(start, end), ...]"""
        raise NotImplementedError

class HardFixedWindowing(BaseWindower):
    def __init__(self, seq_len: int, stride: int):
        self.seq_len = seq_len
        self.stride = stride

    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        T, leads = signals.shape
        if T < self.seq_len:
            return np.empty((0, self.seq_len, leads), dtype=np.float32), []

        wins, spans = [], []
        for start in range(0, T - self.seq_len + 1, self.stride):
            end = start + self.seq_len
            wins.append(signals[start:end])
            spans.append((start, end))
        return np.asarray(wins, dtype=np.float32), spans

class FixedRpeakWindowing(BaseWindower):
    def __init__(self, left: int, right: int):
        self.left = left
        self.right = right

    def apply(self, signals: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int]]]:

        wins, spans = [], []

        return np.asarray(wins, dtype=np.float32), spans

    def _detect_r_peak(self, ):
        # Pan_Tompkins 




# class AdaptiveRpeakWindowing(BaseWindower):
#     def __init__(self,):
#
#
#     def apply(
#         self,
#         signals: np.ndarray,
#     )-> Tuple[np.ndarray, List[Tuple[int, int]]]:
#
#
# class AdaptiveRRintervalWindowing(BaseWindower):
#     def __init__(
#         self,
#
#     ):
#
#
#     def apply(
#         self,
#         signals: np.ndarray
#     )-> Tuple[np.ndarray, List[Tuple[int, int]]]:



def windowing(cfg: BaseWindowingConfig) -> BaseWindower:
    """Factory: config -> windower."""
    if isinstance(cfg, FixedWindowingConfig):
        print(f"[START_SEGMENT] method={cfg.method} seq_len={cfg.seq_len} stride={cfg.stride}")
        return HardFixedWindowing(seq_len=cfg.seq_len, stride=cfg.stride)
    raise ValueError(f"Unknown windowing config '{type(cfg).__name__}'")



#******************************************************************************
#%%%%%%%%%%%%%% SEGMENT 
#==============================================================================

class BaseSegmentation:
    def __init__(self, cfg: ProcessingPipeline):
        self.cfg = cfg
        self.ds = cfg.dataset_cfg
        self.bf = cfg.bandpass_filter_cfg
        self.w = cfg.windowing_cfg
        self.s = cfg.segmentation_cfg

    def _preprocess(self, signals: np.ndarray):
        """(T, leads) -> (processed (T, leads), scaler)"""
        return preprocess_record(
            signal=signals,
            lowcut=self.bf.lowcut,
            highcut=self.bf.highcut,
            fs=self.ds.fs,
            order=self.bf.order,
            return_scaler=True,
        )

    def _window_record(self, processed: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        raise NotImplementedError

    def _build_split(
        self, record_ids, desc: str
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        all_windows: List[np.ndarray] = []
        trace_list: List[Dict[str, Any]] = []
        global_idx = 0

        for rec_id in tqdm(record_ids, desc=desc):
            try:
                raw_signals, lead_names = load_raw_record(
                    data_dir=self.ds.data_dir,
                    rec_id=rec_id,
                    dataset_name=self.ds.dataset_name,
                    leads=self.ds.leads,
                )
                processed, scaler = self._preprocess(raw_signals)
                windows, spans = self._window_record(processed)
                if len(windows) == 0:
                    continue

                all_windows.append(windows)
                mins_str = "|".join(f"{v:.6f}" for v in scaler.data_min_)
                maxs_str = "|".join(f"{v:.6f}" for v in scaler.data_max_)
                leads_str = "|".join(map(str, lead_names))

                for local_idx, (start_s, end_s) in enumerate(spans):
                    trace_list.append({
                        "segment_idx": global_idx,
                        "record_id": str(rec_id),
                        "local_window_idx": local_idx,
                        "start_sample": start_s,
                        "end_sample": end_s,
                        "leads": leads_str,
                        "leads_min": mins_str,
                        "leads_max": maxs_str,
                    })
                    global_idx += 1
            except Exception as exc:
                print(f"[ERROR][skip] {rec_id}: {type(exc).__name__}: {exc}")

        if not all_windows:
            return np.empty((0, 0, 0), dtype=np.float32), []
        return np.concatenate(all_windows, axis=0), trace_list

    def run(self) -> Tuple[np.ndarray, np.ndarray, str]:
        cls = self.__class__.__name__
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("================== START PRE-PROCESSING ==================")
        print(f"[{cls}] Dataset: {self.ds.dataset_name} (fs={self.ds.fs} Hz)")
        
        train_records = self.ds.ds1_records 
        test_records = self.ds.ds2_records

        print(f"[{cls}] TRAIN — {len(train_records)} records")
        train, train_trace = self._build_split(self.ds.train_records, f"{cls}/train")

        print(f"[{cls}] TEST  — {len(test_records)} records")
        test, test_trace = self._build_split(self.ds.test_records, f"{cls}/test")

        if len(train) == 0 or len(test) == 0:
            raise RuntimeError(
                f"Split rỗng (train={train.shape}, test={test.shape}); "
                "kiểm tra records / seq_len / data_dir."
            )

        if self.s.shuffle:
            train, train_trace = shuffle_with_trace(train, train_trace, seed=self.s.seed)
            test, test_trace = shuffle_with_trace(test, test_trace, seed=self.s.seed)

        cfg_dict = self.cfg.to_dict()
        folder_name = build_run_folder_name(cfg_dict, timestamp)
        save_dir = os.path.join(self.s.processed_root_dir, self.s.data_source, folder_name)

        save_segmentation_artifacts(
            save_dir=save_dir,
            train=train,
            test=test,
            train_trace=train_trace,
            test_trace=test_trace,
            cfg_dict=cfg_dict,
            timestamp=timestamp,
        )
        print("================== END PRE-PROCESSING ==================")
        print(f"[{cls}] Done — train={train.shape}  test={test.shape}")
        print(f"Path saved: {save_dir}")
        return train, test, save_dir


class FixedSegmentation(BaseSegmentation):
    def __init__(self, cfg: ProcessingPipeline):
        super().__init__(cfg)
        self._windower = windowing(self.w)
        if not isinstance(self._windower, HardFixedWindowing):
            raise TypeError("FixedSegmentation yêu cầu windowing_method = 'hard_fixed'")

    def _window_record(self, processed: np.ndarray):
        return self._windower.apply(processed)


class AdaptiveRpeakSegmentation(BaseSegmentation):
    def __init__(self, cfg: ProcessingPipeline):
        super().__init__(cfg)
        self._windower = windowing(self.w)
        if not isinstance(self._windower,AdaptiveRpeakWindowing):
            raise TypeError("AdaptiveRpeakSegmentation requires windowing_method = 'adapt_r_peak'")
            
    def _window_record(self, processed: np.ndarray):
        return self._windower.apply(processed)

class AdaptiveRRintervalSegmentation(BaseSegmentation):
    def __init__(self, cfg: ProcessingPipeline):
        super().__init__(cfg)
        self._windower = windowing(self.w)
        if not isinstance(self._windower, AdaptiveRRintervalWindowing):
            raise TypeError("AdaptiveRRintervalSegmentation requires windowing_method = 'adaptive_r_r_interval'")

    def _window_record(self, processed: np.ndarray):
        return self._windower.apply(processed)


#******************************************************************************
#%%%%%%%%%%%%%% SEGMENT ENTRYPOINT
#==============================================================================
# Đây là nơi DUY NHẤT quyết định "windowing_cfg nào -> segmentation nào".
# Muốn thêm thuật toán mới: viết class Segmentation + class Windower, rồi thêm
# một dòng vào dict bên dưới. Không cần sửa chỗ gọi.
_SEGMENTERS_BY_CONFIG: Dict[type, type] = {
    FixedWindowingConfig: FixedSegmentation,
    # AdaptiveWindowingConfig: AdaptiveRpeakSegmentation,      # TODO
    # AdaptiveRRintervalConfig: AdaptiveRRintervalSegmentation,  # TODO
}


def segment(cfg: ProcessingPipeline) -> BaseSegmentation:
    """Endpoint: tự chọn segmentation phù hợp dựa trên cfg.windowing_cfg.

    Ví dụ:
        seg = segment(cfg)
        train, test, save_dir = seg.run()
    """
    w_cfg = cfg.windowing_cfg

    for win_cfg_type, seg_cls in _SEGMENTERS_BY_CONFIG.items():
        if isinstance(w_cfg, win_cfg_type):
            print(f"[SEGMENT] cfg={type(w_cfg).__name__} -> {seg_cls.__name__}")
            return seg_cls(cfg)

    registered = ", ".join(c.__name__ for c in _SEGMENTERS_BY_CONFIG)
    raise ValueError(
        f"Chưa có segmentation cho windowing_cfg={type(w_cfg).__name__} "
        f"(method='{getattr(w_cfg, 'method', '?')}'). "
        f"Đã đăng ký: {registered}"
    )


def run_segmentation(cfg: ProcessingPipeline) -> Tuple[np.ndarray, np.ndarray, str]:
    """Tiện dụng: chọn segmentation rồi chạy luôn toàn bộ pipeline."""
    return segment(cfg).run()



# class CNNAdaptiveWindowing:
#     """
#     Sử dụng AdaptiveWindowSegmenter (CNN-based) để phát hiện beat và ranh giới,
#     sau đó cắt đoạn tín hiệu (Method I hoặc II) và tuỳ chọn co giãn phi tuyến về target_len.
#
#     Parameters
#     ----------
#     cnn_model : torch.nn.Module
#         Mô hình CNN đã train (seg_beat_cls_cnn).
#     device : str
#         'cpu' hoặc 'cuda'.
#     window_cfg : object (có các thuộc tính K, eta_w, eta_s, eta_of, p_b, ...)
#         Cấu hình cho AdaptiveWindowSegmenter (thường lấy từ CFG.segmentation).
#     signal_cfg : object (có fs, M, ...)
#         Cấu hình tín hiệu (CFG.signal).
#     method : str, default='I'
#         Loại ranh giới dùng để cắt beat: 'I' hoặc 'II'.
#     target_len : int or None, default=None
#         Nếu None, giữ nguyên độ dài gốc của mỗi beat (biến đổi theo RR).
#         Nếu là số nguyên, dùng PPLD (piecewise linear warping) để đưa về target_len.
#         Cần cung cấp thêm các tham số PPLD (formula, qtc_ms, ...) nếu target_len không None.
#     ppld_kwargs : dict
#         Các tham số cho PPLD: formula, qtc_ms, qrs_dur_ms, p_dur_ms, pr_ms, detector_lead.
#         Chỉ có hiệu lực khi target_len is not None.
#     """
#     def __init__(self, cnn_model, device, window_cfg, signal_cfg,
#                  method: str = 'I', target_len: int = None, **ppld_kwargs):
#         self.segmenter = AdaptiveWindowSegmenter(
#             cnn_model=cnn_model,
#             window_cfg=window_cfg,
#             signal_cfg=signal_cfg,
#             device=device
#         )
#         self.method = method.upper()
#         if self.method not in ('I', 'II'):
#             raise ValueError("method must be 'I' or 'II'")
#         self.target_len = target_len
#         self.ppld_kwargs = ppld_kwargs
#         self.fs = signal_cfg.fs
#
#         if target_len is not None and not ppld_kwargs:
#             # Thiết lập mặc định
#             self.ppld_kwargs = {
#                 'formula': 'fridericia',
#                 'qtc_ms': 400.0,
#                 'qrs_dur_ms': 90.0,
#                 'p_dur_ms': 90.0,
#                 'pr_ms': 160.0,
#                 'detector_lead': 0
#             }
#
#     def apply(self, signals: np.ndarray) -> np.ndarray:
#         """
#         Parameters
#         ----------
#         signals : (T, leads) float32, đã qua bandpass + zscore
#
#         Returns
#         -------
#         tensor : (N, L_out, leads) float32
#             - N = số beat phát hiện được
#             - L_out = độ dài gốc nếu target_len=None, ngược lại là target_len
#         """
#         # 1. Chạy adaptive segmentation
#         beats = self.segmenter.segment(signals)   # list[Beat]
#
#         if not beats:
#             # Trả về tensor rỗng
#             if self.target_len is None:
#                 return np.empty((0, 0, signals.shape[1]), dtype=np.float32)
#             else:
#                 return np.empty((0, self.target_len, signals.shape[1]), dtype=np.float32)
#
#         # 2. Trích xuất đoạn tín hiệu cho mỗi beat
#         segments = []
#         for beat in beats:
#             if self.method == 'I':
#                 seg = beat.segment_I(signals)
#             else:  # 'II'
#                 seg = beat.segment_II(signals)
#
#             if seg is None or len(seg) < 2:
#                 continue   # bỏ qua beat không hợp lệ
#
#             # seg có shape (L_i, leads) – lưu ý: signals là (T, leads)
#             segments.append(seg)
#
#         if not segments:
#             return np.empty((0, 0, signals.shape[1]), dtype=np.float32)
#
#         # 3. Tuỳ chọn: warp về target_len
#         if self.target_len is not None:
#             # Tạo đối tượng AdaptiveWindowing tạm thời để dùng nonlinear_warp
#             warper = AdaptiveWindowing(
#                 fs=self.fs,
#                 target_len=self.target_len,
#                 **self.ppld_kwargs
#             )
#             warped_beats = []
#             for seg in segments:
#                 # seg shape (L_i, leads)
#                 warped = warper.nonlinear_warp(seg, self.target_len)
#                 warped_beats.append(warped)
#             segments = warped_beats
#         else:
#             # Giữ nguyên độ dài gốc, nhưng cần padding/trimming về cùng length?
#             # Ở đây DatasetBuilder thường yêu cầu cùng kích thước, nên ta ép về target_len bắt buộc.
#             # Nếu không warp, ta vẫn cần fixed length – đề xuất: bắt buộc target_len.
#             raise ValueError("CNNAdaptiveWindowing yêu cầu target_len (không None) để tạo tensor đồng nhất.")
#
#         # 4. Stack thành tensor (N, target_len, leads)
#         return np.stack(segments, axis=0).astype(np.float32)




# def windowing(
#     configs: BaseWindowingConfig,
# )-> BaseWindower:
#
#     if isinstance(configs,FixedWindowing):
#         print(f"[START_SEGMENT] Sequence Length: {configs.fixed_segment.seq_len} and Stride: {configs.fixed_segment.stride}")
#         return FixedWindowing(
#             seq_len = configs.seq_len,
#             stride  = configs.stride,
#         )
#     # elif method == "adaptive_r_r_interval":
#     #     return AdaptiveRRIntervalWindowing(
#     #
#     #     )
#     else: 
#         raise ValueError(
#             f"Unknown windowing method '{type(configs).__name__}'"
#         )
#
#
# class BaseWindower:
#     def apply(
#         self,
#         signals: np.ndarray,
#     )->Tuple[np.ndarray, List[Tuple[int, int]]]:
#         raise NotImplementedError
#
# class HardFixedWindowing(BaseWindower):
#     def __init__(self, seq_len: int, stride: int):
#         self.seq_len = seq_len
#         self.stride  = stride
#
#     def apply(
#          self, 
#          signals: np.ndarray,
#     )-> Tuple[np.ndarray, List[Tuple[int, int]]]:
#
#         T, leads = signals.shape
#         if T < self.seq_len:
#             return np.empty((0, self.seq_len, leads), dtype=np.float32), []
#
#         wins = []
#         spans = []
#         for start in range(0, T - self.seq_len + 1, self.stride):
#             end = start + self.seq_len
#             wins.append(signals[start:end])
#             spans.append((start, end))
#
#         return np.asarray(wins, dtype=np.float32), spans
#
#
# # class AdaptiveRRIntervalWindowing(BaseWindower):
# #     """
# #     tính tham số của các vị trí cắt
# #     cắt lưu và các điểm theo r-r 
# #     cắt 
# #     tính toán thống kê -  bucketing
# #     phân tách các đoạn 
# #     resampling theo từng đoạn
# #     """
# #
# #     def apply(self, cfg: cfg_windowing):
# #         # Algorithm 1
# #     def _agumentation
# #         # Algorithm 2
# #     def _cnn_predict
# #     def _resampling
# #     def _qrs_detection()
# #     def qt_detection()
# #     def _butcketing 
# # # def predict_CNN()->bool:
# # ## R-R Adaptive Algorithm 
# # ## Resampling 
# # ## Wraping
# #     def _adaptive_windowing():
# #     def _prameter_windowing(): 
#
# #class fixedRsildingWindowing  referenced from https://github.com/hsd1503/resnet1d
# #class fixedRpeakWindowing:
# #class adaptiveRPeakWindowing:
#
#
# #*****************************************************************************
# # Segment
# class _BaseSegmentation:
#     def __init__(
#         self, 
#         cfg: ProcessingPipeline,
#     ):        
#         self.cfg = cfg
#
#         self.ds_cfg = cfg.dataset_cfg
#         self.bf_cfg = cfg.bandpass_filter_cfg
#         self.w_cfg = cfg.windowing_cfg
#         self.s_cfg = cfg.segmentation_cfg
#
#
#     def _preprocess(
#         self, 
#         signals: np.ndarray,
#     ):
#         """
#         Input:  (T, leads) float64  
#         Output: (T, leads),scaler 
#         """
#         return preprocess_record(
#             signals= signals,
#             lowcut= self.bf_cfg.lowcut,
#             highcut= self.bf_cfg.highcut,
#             fs= self.ds_cfg.fs,
#             order= self.bf_cfg.order,
#             return_scaler = True,
#         )
#
#     #abtract
#     def _window_record(self, processed: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int]]]:
#         raise NotImplementedError
#
#     def _build_split(
#         self, 
#         record_ids: tuple, 
#         desc: str,
#     )-> Tuple[np.ndarray, List[Dict[str,any]]]:
#
#         all_windows = []
#         trace_list = []
#         global_idx = 0
#
#         for rec_id in tqdm(record_ids, desc=desc):
#             try:
#                 raw_signals, lead_names = load_raw_record(
#                     data_dir=self.ds.data_dir,
#                     rec_id=rec_id,
#                     dataset_name=self.ds.dataset_name,
#                     leads=self.ds.leads,
#                 )
#                 processed, scaler = self._preprocess(raw_signals)
#                 windows, spans = self._window_record(processed)
#
#                 if len(windows) > 0:
#                     all_windows.append(windows)
#                     mins_str = "|".join(f"{v:.6f}" for v in scaler.data_min_)
#                     maxs_str = "|".join(f"{v:.6f}" for v in scaler.data_max_)
#                     leads_str = "|".join(lead_names)
#
#                     for local_idx, (start_s, end_s) in enumerate(spans):
#                         trace_list.append({
#                             "segment_idx": global_idx,
#                             "record_id": str(rec_id),
#                             "local_window_idx": local_idx,
#                             "start_sample": start_s,
#                             "end_sample": end_s,
#                             "leads": leads_str,
#                             "leads_min": mins_str,
#                             "leads_max": maxs_str,
#                         })
#                         global_idx += 1
#             except Exception as exc:
#                 print(f" [ERRPR]  [skip] {rec_id}; {type(exc).__name__}: {exc}")
#
#
#         if not all_windows:
#             return np.empty((0,), dtype=np.float32), []  # Empty window Shape(0, seq_len, leads),[]
#         return np.concatenate(all_windows, axis=0), trace_list
#
#     def _shuffle(self, data: np.ndarray) -> np.ndarray: return data[np.random.permutation(len(data))]
#
#
#     def run(
#         self,
#     )-> Tuple[np.ndarray, np.ndarray]:
#
#         cls = self.__class__.__name__
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")       
#
#         print("==================START PRE-PRECOSSING==============")
#         print(f"[{cls}] Dataset: {self.ds.dataset_name} (fs={self.ds.fs}Hz)")
#         print(f"[{cls}] TRAIN — {len(self.ds.train_records)} records")
#         train, train_trace = self._build_split(self.ds.train_records, f"{cls}/train")
#
#         print(f"[{cls}] TEST  — {len(self.ds.test_records)} records")
#         test, test_trace = self._build_split(self.ds.test_records, f"{cls}/test")
#
#         if self.s.shuffle:
#             train, train_trace = shuffle_with_trace(train, train_trace, seed=self.s.seed)
#             test, test_trace = shuffle_with_trace(test, test_trace, seed=self.s.seed)
#
#
#         cfg_dict = self.cfg.to_dict()
#         folder_name = build_run_folder_name(cfg_dict, timestamp)
#         save_dir = os.path.join(self.s.processed_root_dir, self.s.data_source, folder_name)
#
#         save_segmentation_artifacts(
#             save_dir=save_dir,
#             train=train,
#             test=test,
#             train_trace=train_trace,
#             test_trace=test_trace,
#             cfg_dict=cfg_dict,
#             timestamp=timestamp,
#         )
#
#         print("==================END PRE-PREPROCESSING=================")
#
#         print(f"[{cls}] Done — train={train.shape}  test={test.shape}")
#         print(f"Path saved: {save_dir}")
#
#         return train, test, save_dir
#
# class FixedSegmentation(_BaseSegmentation):
#     def __init__(self,cfg):
#         super().__init__(cfg)
#         self._windower = windowing(self.w_cfg)
#         assert isintance(self._windower, HardFixedWindowing), (
#         "!!!! The fixed length segments require: windowing_method = 'hard_fixed' "
#         ) 
#
#     def _window_record(self, processed: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int]]]:
#         return self._windower.apply(processed)
#
# # class RRintervalSegmentation(_BaseSegmentation):
# # class RpeakSegmentation(_BaseSegmentation): 
# # ### adaptive segment with R-R interval
# # class RRintervalSegmentation(_BaseSegmentation):
#
#
# def visualize_ecg(data, fs=360, n_segments=6):
#     data = np.asarray(data)
#
#     if data.ndim == 2:       # (N, L)
#         pass
#     elif data.ndim == 3:     # (N, L, C) hoặc (N, C, L)
#         data = data[:, :, 0] if data.shape[-1] <= 16 else data[:, 0, :]
#     else:
#         raise ValueError(f"Unsupported shape: {data.shape}")
#
#     n = min(n_segments, len(data))
#     fig, axes = plt.subplots(n, 1, figsize=(12, 2 * n), squeeze=False)
#
#     for i in range(n):
#         signal = data[i]
#         t = np.arange(len(signal)) / fs
#
#         axes[i, 0].plot(t, signal, linewidth=0.8)
#         axes[i, 0].set_title(
#             f"Segment {i} | min={signal.min():.3f}, max={signal.max():.3f}"
#         )
#         axes[i, 0].set_xlabel("Time (s)")
#         axes[i, 0].grid(True, alpha=0.3)
#
#     plt.tight_layout()
#     plt.show()
#
#     print(f"Shape: {data.shape}")
#     print(f"NaN: {np.isnan(data).sum()}, Inf: {np.isinf(data).sum()}")
#
# def main():
#
#     from configs.genModel.data import (
#         MITBIHDataset,
#         BandpassFilterConfig,
#         FixedWindowingConfig,
#         SegmentationConfig,
#     )
#     from src.data.datasets.loaderGenModel import load_data
#
#
#     cfg = ProcessingPipeline(
#         dataset_cfg=MITBIHDataset(
#             train_records=["100", "101", "102"],
#             test_records=["103", "104"],
#             leads=[0, 1],
#         ),
#         bandpass_filter_cfg=BandpassFilterConfig(lowcut=0.5, highcut=45.0, order=4),
#         windowing_cfg=FixedWindowingConfig(seq_len=1024, stride=512),
#         segmentation_cfg=SegmentationConfig(data_source="real", shuffle=True),
#     )
#
#     segmenter = FixedSegmentation(cfg)
#     train_np, test_np, saved_dir = segmenter.run()
#
#     train_loader, test_loader, metadata = load_data(
#         saved_dir, batch_size=32
#     )
#
#     print("Saved directory:", saved_dir)
#     visualize_ecg(train_np, fs=360, n_segments=6)
#     visualize_ecg(test_np, fs=360, n_segments=6)
#
#
# if __name__ ==  "__main__":
#     main()
