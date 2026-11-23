"""Data preparation for the generative model (GN).

Per-record pipeline::

    load_raw_record
        -> preprocess_record (band-pass + per-lead min-max scaling)
        -> windower.apply (window cutting)
        -> trace (record_id, span, scaler statistics)

After all train/test records are processed, both splits are shuffled and the
artifacts are written (``train.npy``, ``test.npy``, ``*_trace.csv``,
``metadata.json``).

Note (Vietnamese): Mỗi record đi qua các bước trên; sau đó shuffle và lưu
artifacts. Trace ghi lại span và thông số scaler của từng cửa sổ.
"""

from __future__ import annotations

import logging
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
from src.data.segmentation.windowing.scores import build_beat_scorer
from src.utils.logging_utils import log
from src.utils.utils import (
    build_run_folder_name,
    load_raw_record,
    save_segmentation_artifacts,
    shuffle_with_trace,
)


class BaseSegmentation:
    """Combine preprocessing and windowing into one dataset pipeline."""

    _expected_windower: type[BaseWindower] | None = None

    def __init__(self, cfg: ProcessingPipeline):
        """Initialize the segmenter and the windower selected by ``cfg``.

        Args:
            cfg: Full processing pipeline configuration.

        Raises:
            TypeError: If the configuration yields a windower that is not of
                the type expected by this segmenter subclass.
        """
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
                f"{type(self).__name__} requires windower "
                f"{self._expected_windower.__name__}, got "
                f"{type(self._windower).__name__}"
            )

    def _build_scorer(self):
        """Return ``None``; windowers needing ``f^p()`` override this hook."""
        return None

    def _preprocess(
        self,
        signals: np.ndarray,
    ) -> Tuple[np.ndarray, Any]:
        """Band-pass filter and scale a raw record.

        Args:
            signals: Raw record with shape ``(T, leads)``.

        Returns:
            A pair ``(processed, scaler)`` where ``processed`` keeps the input
            shape and ``scaler`` holds the per-lead min-max statistics.
        """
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
        """Cut one preprocessed record into windows.

        Args:
            processed: Preprocessed record with shape ``(T, leads)``.

        Returns:
            The cut windows and their half-open ``(start, end)`` spans.
        """
        return self._windower.apply(processed)

    @staticmethod
    def _trace_rows(
        rec_id: str,
        lead_names: List[str],
        scaler: Any,
        spans: List[Tuple[int, int]],
        start_idx: int,
    ) -> List[Dict[str, Any]]:
        """Build CSV trace rows for the windows of a single record.

        Args:
            rec_id: Record identifier.
            lead_names: Names of the leads in the record.
            scaler: Fitted scaler holding per-lead min/max statistics.
            spans: Half-open ``(start, end)`` sample spans for each window.
            start_idx: Global segment index assigned to the first window.

        Returns:
            One trace row per window, in the same order as ``spans``.
        """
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
        """Process every listed record and stack the resulting windows.

        Args:
            record_ids: Identifiers of the records to process.
            desc: Progress-bar description, e.g. ``"FixedSegmentation/train"``.

        Returns:
            A pair ``(windows, trace)``. ``windows`` is the concatenation of
            all per-record windows (empty when none were produced), and
            ``trace`` holds one row per window.
        """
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
                log(
                    "segment",
                    f"Skipping record {rec_id}: {type(exc).__name__}: {exc}",
                    logging.ERROR,
                )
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
        """Preprocess both splits, shuffle them and save the artifacts.

        Returns:
            A triple ``(train, test, save_dir)`` with the shuffled window
            arrays and the directory where the artifacts were written.

        Raises:
            RuntimeError: If either split contains no windows.
        """
        cls = type(self).__name__
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        log("segment", "Start preprocessing.")
        log("segment", f"{cls}: dataset={self.ds.dataset_name}, fs={self.ds.fs} Hz")

        log("segment", f"{cls}: TRAIN - {len(self.ds.train_records)} records")
        train, train_trace = self._build_split(self.ds.train_records, f"{cls}/train")

        log("segment", f"{cls}: TEST - {len(self.ds.test_records)} records")
        test, test_trace = self._build_split(self.ds.test_records, f"{cls}/test")

        if len(train) == 0 or len(test) == 0:
            raise RuntimeError(
                f"Empty split (train={train.shape}, test={test.shape}); "
                "check records, seq_len and data_dir."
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

        log("segment", "Preprocessing finished.")
        log("segment", f"{cls}: train={train.shape}, test={test.shape}")
        log("segment", f"Artifacts saved to: {save_dir}")
        return train, test, save_dir


class FixedSegmentation(BaseSegmentation):
    """Segmentation using fixed-length windows."""

    _expected_windower = FixedWindower


class AdaptiveSegmentation(BaseSegmentation):
    """Beat-adaptive segmentation; ``f^p()`` is BeatCNN at ``checkpoint``."""

    _expected_windower = AdaptiveBeatWindower

    def _build_scorer(self):
        """Build a BeatCNN scorer from the configured checkpoint.

        Raises:
            ValueError: If no BeatCNN checkpoint has been configured.
        """
        cfg = self.w
        if not cfg.checkpoint:
            raise ValueError(
                "Adaptive windowing requires a BeatCNN checkpoint. Pass "
                "AdaptiveWindowingConfig(checkpoint='artifacts/beatcnn/cnn_fold0.pt'). "
                "Run `python scripts/run_beat_cnn_pipeline.py train` first."
            )
        log("segment", f"BeatCNN checkpoint={cfg.checkpoint}, arch={cfg.arch}")
        return build_beat_scorer(cfg.checkpoint, cfg.arch)


_SEGMENTERS_BY_CONFIG: Dict[type, type] = {
    FixedWindowingConfig: FixedSegmentation,
    AdaptiveWindowingConfig: AdaptiveSegmentation,
}


def segment(cfg: ProcessingPipeline) -> BaseSegmentation:
    """Select the segmenter matching ``cfg.windowing_cfg``.

    Args:
        cfg: Full processing pipeline configuration.

    Returns:
        An initialized segmenter for the configured windowing type.

    Raises:
        ValueError: If no segmenter is registered for the windowing config.
    """
    w_cfg = cfg.windowing_cfg
    for win_cfg_type, seg_cls in _SEGMENTERS_BY_CONFIG.items():
        if isinstance(w_cfg, win_cfg_type):
            log("segment", f"cfg={type(w_cfg).__name__} -> {seg_cls.__name__}")
            return seg_cls(cfg)

    registered = ", ".join(c.__name__ for c in _SEGMENTERS_BY_CONFIG)
    raise ValueError(
        f"No segmentation registered for windowing_cfg={type(w_cfg).__name__} "
        f"(method='{getattr(w_cfg, 'method', '?')}'). "
        f"Registered segmenters: {registered}"
    )


def run_segmentation(cfg: ProcessingPipeline) -> Tuple[np.ndarray, np.ndarray, str]:
    """Select the configured segmenter and run the full preprocessing pipeline.

    Args:
        cfg: Full processing pipeline configuration.

    Returns:
        A triple ``(train, test, save_dir)``; see :meth:`BaseSegmentation.run`.
    """
    return segment(cfg).run()


