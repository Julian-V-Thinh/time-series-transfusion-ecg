"""Tiền xử lý dữ liệu cho mô hình sinh (GN).

Luồng cho mỗi record::

    load_raw_record
        -> preprocess_record (band-pass + min-max theo từng lead)
        -> windower.apply (cắt cửa sổ)
        -> trace (record_id, span, thống kê scaler)

Sau khi xử lý toàn bộ train/test: shuffle -> lưu artifacts
(``train.npy``, ``test.npy``, ``*_trace.csv``, ``metadata.json``).

"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.preprocessing import (
    AdaptiveWindowingConfig,
    FixedWindowingConfig,
    ProcessingPipeline,
)
from src.data.preprocessing import preprocess_record
from src.data.segmentation.windowing import (
    AdaptiveBeatWindower,
    BaseWindower,
    FixedWindower,
    windowing,
)
from src.utils.scores import build_beat_scorer
from src.utils.utils import (
    build_run_folder_name,
    load_raw_record,
    save_segmentation_artifacts,
    shuffle_with_trace,
)


class BaseSegmentation:
    """Gom các bước tiền xử lý + cắt cửa sổ cho một dataset."""

    _expected_windower: type[BaseWindower] | None = None

    def __init__(self, cfg: ProcessingPipeline):
        self.cfg = cfg
        self.ds = cfg.dataset_cfg
        self.bf = cfg.bandpass_filter_cfg
        self.w = cfg.windowing_cfg
        self.s = cfg.segmentation_cfg

        self._windower = windowing(self.w, scorer=self._build_scorer())
        if self._expected_windower is not None and not isinstance(
            self._windower, self._expected_windower
        ):
            raise TypeError(
                f"{type(self).__name__} yêu cầu windower "
                f"{self._expected_windower.__name__}, nhận "
                f"{type(self._windower).__name__}"
            )

    def _build_scorer(self):
        """Windower nào cần f^p() thì override; fixed windowing trả None."""
        return None

    def _preprocess(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, Any]:
        """(T, leads) -> (processed (T, leads), scaler)."""
        return preprocess_record(
            signal=signals,
            lowcut=self.bf.lowcut,
            highcut=self.bf.highcut,
            fs=self.ds.fs,
            order=self.bf.order,
            return_scaler=True,
        )

    def _window_record(
        self,
        processed: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        return self._windower.apply(processed)

    @staticmethod
    def _trace_rows(
        rec_id: str,
        lead_names: List[str],
        scaler: Any,
        spans: List[Tuple[int, int]],
        start_idx: int,
    ) -> List[Dict[str, Any]]:
        leads = "|".join(map(str, lead_names))
        mins = "|".join(f"{v:.6f}" for v in scaler.data_min_)
        maxs = "|".join(f"{v:.6f}" for v in scaler.data_max_)
        return [
            {
                "segment_idx": start_idx + local_idx,
                "record_id": str(rec_id),
                "local_window_idx": local_idx,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "leads": leads,
                "leads_min": mins,
                "leads_max": maxs,
            }
            for local_idx, (start_sample, end_sample) in enumerate(spans)
        ]

    def _build_split(
        self,
        record_ids: List[str],
        desc: str,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        all_windows: List[np.ndarray] = []
        trace: List[Dict[str, Any]] = []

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
            except Exception as exc:
                print(f"[ERROR][skip] {rec_id}: {type(exc).__name__}: {exc}")
                continue

            if len(windows) == 0:
                continue

            all_windows.append(windows)
            trace.extend(
                self._trace_rows(
                    rec_id=rec_id,
                    lead_names=lead_names,
                    scaler=scaler,
                    spans=spans,
                    start_idx=len(trace),
                )
            )

        if not all_windows:
            return np.empty((0, 0, 0), dtype=np.float32), []
        return np.concatenate(all_windows, axis=0), trace

    def run(self) -> Tuple[np.ndarray, np.ndarray, str]:
        cls = type(self).__name__
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("================== START PRE-PROCESSING ==================")
        print(f"[{cls}] Dataset: {self.ds.dataset_name} (fs={self.ds.fs} Hz)")

        print(f"[{cls}] TRAIN — {len(self.ds.train_records)} records")
        train, train_trace = self._build_split(self.ds.train_records, f"{cls}/train")

        print(f"[{cls}] TEST  — {len(self.ds.test_records)} records")
        test, test_trace = self._build_split(self.ds.test_records, f"{cls}/test")

        if len(train) == 0 or len(test) == 0:
            raise RuntimeError(
                f"Split rỗng (train={train.shape}, test={test.shape}); "
                "kiểm tra records / seq_len / data_dir."
            )

        if self.s.shuffle:
            train, train_trace = shuffle_with_trace(
                train, train_trace, seed=self.s.seed
            )
            test, test_trace = shuffle_with_trace(
                test, test_trace, seed=self.s.seed
            )

        cfg_dict = self.cfg.to_dict()
        save_dir = os.path.join(
            self.s.processed_root_dir,
            self.s.data_source,
            build_run_folder_name(cfg_dict, timestamp),
        )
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
    """Segmentation dùng cửa sổ cố định."""

    _expected_windower = FixedWindower


class AdaptiveSegmentation(BaseSegmentation):
    """Segmentation theo nhịp; f^p() là BeatCNN tại ``checkpoint``."""

    _expected_windower = AdaptiveBeatWindower

    def _build_scorer(self):
        cfg = self.w
        if not cfg.checkpoint:
            raise ValueError(
                "Adaptive windowing cần checkpoint BeatCNN. Truyền "
                "AdaptiveWindowingConfig(checkpoint='artifacts/beatcnn/cnn_fold0.pt'). "
                "Chạy `python scripts/run_beat_cnn_pipeline.py train` trước."
            )
        print(f"[SEGMENT] BeatCNN checkpoint={cfg.checkpoint} arch={cfg.arch}")
        return build_beat_scorer(cfg.checkpoint, cfg.arch)


_SEGMENTERS_BY_CONFIG: Dict[type, type] = {
    FixedWindowingConfig: FixedSegmentation,
    AdaptiveWindowingConfig: AdaptiveSegmentation,
}


def segment(cfg: ProcessingPipeline) -> BaseSegmentation:
    """Chọn segmentation phù hợp với ``cfg.windowing_cfg``."""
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
    """Chọn segmentation rồi chạy toàn bộ pipeline tiền xử lý."""
    return segment(cfg).run()


