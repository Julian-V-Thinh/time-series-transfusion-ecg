from __future__ import annotations

from typing import Optional, Tuple, Union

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
