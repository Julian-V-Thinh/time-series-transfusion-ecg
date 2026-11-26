import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import MinMaxScaler


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to a multi-lead signal.

    Args:
        signal: Input signal with shape ``(T, leads)``; axis 0 is time.
        lowcut: Lower cutoff frequency in Hz.
        highcut: Upper cutoff frequency in Hz.
        fs: Sampling frequency in Hz.
        order: Filter order.

    Returns:
        Filtered signal with the same shape as ``signal``.

    Raises:
        ValueError: If the cutoffs do not satisfy
            ``0 < lowcut < highcut < fs / 2``.
    """
    nyquist = fs / 2.0
    if not (0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Expected 0 < lowcut < highcut < fs/2, got "
            f"lowcut={lowcut}, highcut={highcut}, fs={fs}"
        )

    sos = butter(
        order,
        [lowcut, highcut],
        btype="band",
        fs=fs,
        output="sos",
    )
    return sosfiltfilt(sos, signal, axis=0)


def normalize(
    signals: np.ndarray,
    scaler: Optional[MinMaxScaler] = None,
) -> Tuple[np.ndarray, MinMaxScaler]:
    """Min-max scale each lead of a record to ``[0, 1]``.

    Args:
        signals: Signal with shape ``(T, leads)``.
        scaler: Previously fitted scaler; a new one is fitted when omitted.

    Returns:
        Tuple ``(scaled_signals, scaler)``.
    """
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
        return scaler.fit_transform(signals), scaler

    return scaler.transform(signals), scaler


def preprocess_record(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
    scaler: Optional[MinMaxScaler] = None,
    return_scaler: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, MinMaxScaler]]:
    """Filter one record with a bandpass and then min-max scale each lead.

    Args:
        signal: Input signal with shape ``(T, leads)`` or ``(T,)``.
        lowcut: Lower cutoff frequency in Hz.
        highcut: Upper cutoff frequency in Hz.
        fs: Sampling frequency in Hz.
        order: Filter order.
        scaler: Previously fitted scaler; a new one is fitted when omitted.
        return_scaler: Also return the fitted or supplied scaler.

    Returns:
        Float32 array with shape ``(T, leads)`` and values in ``[0, 1]``, or a
        tuple ``(array, scaler)`` when ``return_scaler`` is true.
    """
    signals = np.asarray(signal, dtype=np.float64)
    if signals.ndim == 1:
        signals = signals[:, None]

    filtered = bandpass_filter(
        signal=signals,
        lowcut=lowcut,
        highcut=highcut,
        fs=fs,
        order=order,
    )
    normalized, scaler = normalize(filtered, scaler)
    normalized = normalized.astype(np.float32)

    return (normalized, scaler) if return_scaler else normalized


def preprocess_raw_dataset(
    cfg: Any = None,
    raw_data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    records: Sequence[str] | None = None,
    max_records: int = 0,
) -> Dict[str, Path]:
    """Filter and min-max normalize every raw WFDB record once.

    Args:
        cfg: Shared pipeline configuration.
        raw_data_dir: Directory containing WFDB records; overrides ``cfg``.
        output_dir: Destination directory; defaults to ``<run>/preprocessed``.
        records: Explicit record identifiers; overrides ``cfg`` and discovery.
        max_records: Optional cap on the number of records processed.

    Returns:
        Mapping from record id to the saved ``.npy`` path.

    Raises:
        ImportError: If ``wfdb`` is not installed and discovery is needed.
        FileNotFoundError: If no records are found.
    """
    def value(key: str, default: Any = None, *sections: str) -> Any:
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

    raw_value = raw_data_dir or value("raw_data_dir", None, "segmentation_cfg", "dataset_cfg")
    if raw_value is None:
        raise ValueError("No raw_data_dir configured for preprocessing.")
    raw_path = Path(raw_value).expanduser().resolve()
    raw_root = raw_path.parent if raw_path.is_file() else raw_path

    if records is None:
        records = value("records", None, "segmentation_cfg")
    if records:
        record_ids = [str(item) for item in records]
    elif raw_path.is_file():
        if raw_path.suffix.lower() in {".txt", ".csv", ".lst"}:
            record_ids = [
                line.strip()
                for line in raw_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
        else:
            record_ids = [raw_path.with_suffix("").name]
    else:
        records_lists = sorted(raw_root.rglob("RECORDS"))
        if records_lists:
            record_ids = sorted(
                {
                    line.strip()
                    for records_file in records_lists
                    for line in records_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                }
            )
        else:
            import wfdb  # noqa: F401  (used to validate WFDB availability)

            record_ids = sorted(
                {path.with_suffix("").name for path in raw_root.rglob("*.hea")}
            )
    if max_records:
        record_ids = record_ids[: int(max_records)]
    if not record_ids:
        raise FileNotFoundError(f"No raw records found under {raw_path}.")

    if output_dir is None:
        output_dir = Path.cwd() / "artifacts" / "pipeline" / "preprocessed"
    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    lowcut = float(value("lowcut", 0.5, "bandpass_filter_cfg"))
    highcut = float(value("highcut", 40.0, "bandpass_filter_cfg"))
    order = int(value("order", 4, "bandpass_filter_cfg"))
    fs = float(value("fs", 360.0, "dataset_cfg"))
    dataset_name = str(value("dataset_name", "mitdb", "dataset_cfg"))
    leads = value("leads", None, "dataset_cfg")
    selected_leads = [int(item) for item in leads] if leads else None

    from src.utils.utils import load_raw_record

    saved: Dict[str, Path] = {}
    for record_id in record_ids:
        signals, _ = load_raw_record(
            str(raw_root), record_id, dataset_name=dataset_name, leads=selected_leads
        )
        processed = preprocess_record(
            signals,
            lowcut=lowcut,
            highcut=highcut,
            fs=fs,
            order=order,
        )
        target = target_dir / f"{record_id}.npy"
        np.save(target, processed.astype(np.float32, copy=False))
        saved[record_id] = target

    manifest = {
        "raw_data_dir": str(raw_path),
        "output_dir": str(target_dir),
        "fs": fs,
        "lowcut": lowcut,
        "highcut": highcut,
        "order": order,
        "leads": selected_leads,
        "records": sorted(saved),
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return saved

