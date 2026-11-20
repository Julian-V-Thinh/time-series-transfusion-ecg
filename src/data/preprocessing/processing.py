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
    """
    Butterworth bandpass filter for signal (T, leads)

    Args:
        signal: tín hiệu đầu vào, trục 0 là thời gian.
        lowcut: tần số cắt dưới (Hz).
        highcut: tần số cắt trên (Hz).
        fs: tần số lấy mẫu (Hz).
        order: bậc bộ lọc.
    """
    nyquist = fs / 2.0
    if not (0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Cần 0 < lowcut < highcut < fs/2, nhận "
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
    """Chuẩn hoá min-max từng lead của một record về khoảng [0, 1].

    Args:
        signals: (T, leads).
        scaler: scaler đã fit trước đó; nếu None thì fit mới.

    Returns:
        (signals đã chuẩn hoá, scaler).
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
    """Pipeline tiền xử lý một record: band-pass filter -> min-max normalize.

    Input: (T, leads) hoặc (T,).
    Output: (T, leads) float32 trong [0, 1], kèm scaler nếu return_scaler.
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
