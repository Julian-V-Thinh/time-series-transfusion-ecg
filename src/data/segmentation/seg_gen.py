"""Segmentation orchestration: raw ECG records to processed window arrays."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.processing.preprocessing import bandpass_filter, preprocess_record
from src.data.segmentation.windowing import (
    AdaptiveRRintervalWindowing,
    BaseWindower,
    HardFixedWindowing,
)
from src.utils.logging_utils import log
from src.utils.utils import (
    build_run_folder_name,
    load_raw_record,
    save_normalization_traces,
    save_segmentation_artifacts,
    shuffle_with_trace,
)

ROOT = Path(__file__).resolve().parents[3]


def _cfg_value(cfg: Any, key: str, default: Any = None, *sections: str) -> Any:
    """Read a config value from dataclasses, mappings or nested sections."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for section in sections:
            nested = cfg.get(section)
            if isinstance(nested, dict) and key in nested:
                return nested[key]
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    for section in sections:
        nested = getattr(cfg, section, None)
        if nested is not None and hasattr(nested, key):
            return getattr(nested, key)
    return default


class BaseSegmentation:
    """Combine preprocessing and windowing into one dataset pipeline."""

    _expected_windower: type[BaseWindower] | None = None

    def __init__(
        self,
        cfg: Any,
        max_records: int = 0,
        max_segments_per_record: int = 0,
    ) -> None:
        """Store configuration and optional smoke-test limits.

        Args:
            cfg: Shared pipeline configuration.
            max_records: Limit the number of raw records processed (0 = all).
            max_segments_per_record: Limit segments taken per record.
        """
        self.cfg = cfg
        self.max_records = int(max_records)
        self.max_segments_per_record = int(max_segments_per_record)
        self.processed_dir: Optional[Path] = None

    def _build_windower(self, fs: float) -> BaseWindower:
        """Instantiate the windower expected by this segmentation class."""
        raise NotImplementedError

    def _discover_records(self, raw_dir: Path) -> List[str]:
        """Discover WFDB record identifiers under ``raw_dir``."""
        configured = _cfg_value(self.cfg, "records", None, "segmentation_cfg")
        if configured:
            return [str(value) for value in configured]

        if raw_dir.is_file():
            if raw_dir.suffix.lower() in {".txt", ".csv", ".lst"}:
                return [
                    line.strip()
                    for line in raw_dir.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                ]
            return [raw_dir.with_suffix("").name]

        records_lists = sorted(raw_dir.rglob("RECORDS"))
        if records_lists:
            record_ids: List[str] = []
            for records_file in records_lists:
                for line in records_file.read_text(encoding="utf-8").splitlines():
                    value = line.strip()
                    if value and not value.startswith("#"):
                        record_ids.append(value)
            if record_ids:
                return sorted(set(record_ids))

        return sorted(
            {path.with_suffix("").name for path in raw_dir.rglob("*.hea")}
        )

    def _split_records(
        self, record_ids: Sequence[str]
    ) -> Tuple[List[str], List[str]]:
        """Split records deterministically into train and test sets."""
        ids = list(record_ids)
        seed = int(_cfg_value(self.cfg, "seed", 2021, "segmentation_cfg"))
        random.Random(seed).shuffle(ids)
        train_frac = float(
            _cfg_value(self.cfg, "train_frac", 0.8, "segmentation_cfg")
        )
        n_train = int(round(len(ids) * min(1.0, max(0.0, train_frac))))
        n_train = min(max(n_train, 1), max(len(ids) - 1, 1))
        return ids[:n_train], ids[n_train:]

    def run(self) -> Tuple[np.ndarray, np.ndarray, str]:
        """Preprocess, segment, split and persist the dataset.

        Returns:
            Tuple ``(train, test, processed_dir)`` where the arrays are either
            dense ``(N, L, C)`` windows or object arrays of variable-length
            windows for adaptive segmentation. In adaptive mode the processed
            directory also contains aligned before/after-normalization traces.

        Raises:
            FileNotFoundError: If no raw WFDB records are found.
            ValueError: If no windows can be produced.
        """
        raw_value = _cfg_value(
            self.cfg, "raw_data_dir", None, "segmentation_cfg", "dataset_cfg"
        )
        if raw_value is None:
            raise ValueError("No raw data directory configured for segmentation.")
        raw_path = Path(raw_value).expanduser().resolve()
        raw_dir = raw_path.parent if raw_path.is_file() else raw_path
        record_ids = self._discover_records(raw_path)
        if self.max_records:
            record_ids = record_ids[: self.max_records]
        if not record_ids:
            raise FileNotFoundError(f"No WFDB records found under {raw_path}.")

        train_ids, test_ids = self._split_records(record_ids)
        fs = float(_cfg_value(self.cfg, "fs", 360.0, "dataset_cfg"))
        lowcut = float(_cfg_value(self.cfg, "lowcut", 0.5, "bandpass_filter_cfg"))
        highcut = float(_cfg_value(self.cfg, "highcut", 40.0, "bandpass_filter_cfg"))
        order = int(_cfg_value(self.cfg, "order", 4, "bandpass_filter_cfg"))
        leads = _cfg_value(self.cfg, "leads", None, "dataset_cfg")
        leads = [int(value) for value in leads] if leads else None
        dataset_name = str(
            _cfg_value(self.cfg, "dataset_name", "mitdb", "dataset_cfg")
        )
        windower = self._build_windower(fs)
        preprocessed_value = _cfg_value(
            self.cfg, "preprocessed_dir", None, "segmentation_cfg"
        )
        preprocessed_dir = (
            Path(preprocessed_value).expanduser().resolve()
            if preprocessed_value
            else None
        )

        method = str(
            _cfg_value(self.cfg, "method", "hard_fixed", "windowing_cfg")
        )
        is_adaptive = "adaptive" in method.lower() or isinstance(
            windower, AdaptiveRRintervalWindowing
        )

        grouped: Dict[str, Dict[str, List[Any]]] = {
            "train": {"windows": [], "before_windows": [], "trace": []},
            "test": {"windows": [], "before_windows": [], "trace": []},
        }
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        for split_name, ids in (("train", train_ids), ("test", test_ids)):
            for record_id in ids:
                try:
                    cached = (
                        preprocessed_dir / f"{record_id}.npy"
                        if preprocessed_dir is not None
                        else None
                    )
                    # Adaptive mode needs the filtered, pre-normalization signal
                    # so the same spans can be saved on both sides of scaling.
                    # Vietnamese: adaptive cần tín hiệu đã lọc nhưng chưa chuẩn hóa.
                    signals: Optional[np.ndarray] = None
                    if cached is None or not cached.exists() or is_adaptive:
                        signals, _ = load_raw_record(
                            str(raw_dir),
                            record_id,
                            dataset_name=dataset_name,
                            leads=leads,
                        )
                    if cached is not None and cached.exists():
                        processed = np.load(cached, allow_pickle=False)
                    else:
                        assert signals is not None
                        processed = preprocess_record(
                            signals,
                            lowcut=lowcut,
                            highcut=highcut,
                            fs=fs,
                            order=order,
                        )
                    before_signal: Optional[np.ndarray] = None
                    if is_adaptive:
                        assert signals is not None
                        before_signal = bandpass_filter(
                            signals,
                            lowcut=lowcut,
                            highcut=highcut,
                            fs=fs,
                            order=order,
                        ).astype(np.float32, copy=False)
                        if before_signal.shape != processed.shape:
                            raise ValueError(
                                f"Cached normalization for {record_id} has shape "
                                f"{processed.shape}, expected {before_signal.shape}"
                            )
                except Exception as exc:
                    log(
                        "segment",
                        f"Skipping record {record_id}: {type(exc).__name__}: {exc}",
                    )
                    continue

                windows, spans = windower.apply(processed)
                if len(windows) == 0:
                    continue
                if self.max_segments_per_record:
                    windows = windows[: self.max_segments_per_record]
                    spans = spans[: self.max_segments_per_record]

                for segment_idx, (window, (start, end)) in enumerate(
                    zip(windows, spans)
                ):
                    grouped[split_name]["windows"].append(window)
                    if is_adaptive:
                        assert before_signal is not None
                        grouped[split_name]["before_windows"].append(
                            np.ascontiguousarray(
                                before_signal[start:end], dtype=np.float32
                            )
                        )
                    grouped[split_name]["trace"].append(
                        {
                            "record_id": str(record_id),
                            "segment_idx": int(segment_idx),
                            "start": int(start),
                            "end": int(end),
                            "length": int(end - start),
                            "method": method,
                        }
                    )

        train_windows = grouped["train"]["windows"]
        test_windows = grouped["test"]["windows"]
        if not train_windows or not test_windows:
            raise ValueError(
                "Segmentation produced no windows for both train and test splits."
            )

        if isinstance(windower, HardFixedWindowing):
            train_data = np.stack(train_windows).astype(np.float32, copy=False)
            test_data = np.stack(test_windows).astype(np.float32, copy=False)
        else:
            train_data = np.empty((len(train_windows),), dtype=object)
            test_data = np.empty((len(test_windows),), dtype=object)
            for index, window in enumerate(train_windows):
                train_data[index] = window
            for index, window in enumerate(test_windows):
                test_data[index] = window

        before_data: Dict[str, np.ndarray] = {}
        if is_adaptive:
            for split_name in ("train", "test"):
                values = grouped[split_name]["before_windows"]
                array = np.empty((len(values),), dtype=object)
                for index, window in enumerate(values):
                    array[index] = window
                before_data[split_name] = array

        normalized_data = {"train": train_data, "test": test_data}
        shuffle = bool(_cfg_value(self.cfg, "shuffle", True, "segmentation_cfg"))
        if shuffle:
            seed = int(_cfg_value(self.cfg, "seed", 2021, "segmentation_cfg"))
            for split_name, split_seed in (("train", seed), ("test", seed + 1)):
                original_trace = list(grouped[split_name]["trace"])
                if is_adaptive:
                    before_data[split_name], _ = shuffle_with_trace(
                        before_data[split_name], list(original_trace), seed=split_seed
                    )
                normalized_data[split_name], grouped[split_name]["trace"] = (
                    shuffle_with_trace(
                        normalized_data[split_name],
                        list(original_trace),
                        seed=split_seed,
                    )
                )
        train_data = normalized_data["train"]
        test_data = normalized_data["test"]

        cfg_dict = self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg)
        run_name = build_run_folder_name(cfg_dict, timestamp)
        processed_root = Path(
            _cfg_value(
                self.cfg,
                "processed_root_dir",
                "./artifacts/data/processed",
                "segmentation_cfg",
            )
        )
        data_source = str(
            _cfg_value(self.cfg, "data_source", "real", "segmentation_cfg")
        )
        processed_dir = (processed_root / data_source / run_name).resolve()

        extra_metadata: Dict[str, Any] = {}
        if is_adaptive:
            trace_payload: Dict[str, Dict[str, Any]] = {}
            for split_name in ("train", "test"):
                rows = grouped[split_name]["trace"]
                trace_payload[split_name] = {
                    "before_windows": before_data[split_name],
                    "after_windows": normalized_data[split_name],
                    "before_trace": [
                        {**row, "normalization": "before"} for row in rows
                    ],
                    "after_trace": [
                        {**row, "normalization": "after"} for row in rows
                    ],
                }
            extra_metadata["adaptive_normalization_traces"] = (
                save_normalization_traces(str(processed_dir), trace_payload)
            )
            log(
                "segment",
                "saved aligned before/after-normalization traces for adaptive mode",
            )

        save_segmentation_artifacts(
            str(processed_dir),
            train_data,
            test_data,
            grouped["train"]["trace"],
            grouped["test"]["trace"],
            cfg_dict,
            timestamp,
            extra_metadata=extra_metadata or None,
        )
        self.processed_dir = processed_dir
        log(
            "segment",
            f"saved {len(train_data)} train / {len(test_data)} test windows "
            f"to {processed_dir}",
        )
        return train_data, test_data, str(processed_dir)


class FixedSegmentation(BaseSegmentation):
    """Segmentation using fixed-length, fixed-stride windows."""

    _expected_windower = HardFixedWindowing

    def _build_windower(self, fs: float) -> BaseWindower:
        """Build the fixed-length windower from configuration."""
        return HardFixedWindowing(
            seq_len=int(_cfg_value(self.cfg, "seq_len", 512, "windowing_cfg")),
            stride=int(_cfg_value(self.cfg, "stride", 512, "windowing_cfg")),
        )


class AdaptiveRRintervalSegmentation(BaseSegmentation):
    """Segmentation using one variable-length window per R-R cycle."""

    _expected_windower = AdaptiveRRintervalWindowing

    def _build_windower(self, fs: float) -> BaseWindower:
        """Build the adaptive R-R windower from configuration."""
        return AdaptiveRRintervalWindowing(
            fs=fs,
            min_rr_s=float(_cfg_value(self.cfg, "min_rr_s", 0.3, "windowing_cfg")),
            max_rr_s=float(_cfg_value(self.cfg, "max_rr_s", 2.0, "windowing_cfg")),
            max_change=float(_cfg_value(self.cfg, "max_change", 0.10, "windowing_cfg")),
            target_method=str(
                _cfg_value(self.cfg, "target_method", "median", "windowing_cfg")
            ),
        )


def segment(cfg: Any, **kwargs: Any) -> BaseSegmentation:
    """Create the segmentation strategy selected by ``cfg.windowing_cfg.method``.

    Args:
        cfg: Shared pipeline configuration.
        **kwargs: Forwarded to the segmentation constructor (for example
            ``max_records`` for a smoke test).

    Returns:
        A segmentation instance exposing :meth:`run`.

    Raises:
        ValueError: If the configured method is unknown.
    """
    method = str(_cfg_value(cfg, "method", "hard_fixed", "windowing_cfg")).lower()
    if method in {"hard_fixed", "fixed", "rpeak"}:
        return FixedSegmentation(cfg, **kwargs)
    if "adaptive" in method or method in {"rr", "rr_interval"}:
        return AdaptiveRRintervalSegmentation(cfg, **kwargs)
    raise ValueError(f"Unknown windowing method: {method}")


def run_segmentation(cfg: Any, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray, str]:
    """Run segmentation and return ``(train, test, processed_dir)``."""
    return segment(cfg, **kwargs).run()
