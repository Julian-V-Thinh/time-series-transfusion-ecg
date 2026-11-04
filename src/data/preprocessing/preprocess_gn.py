from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import MinMaxScaler 


################
## PREPROCESSING
################

# Butterworth band-pass filter method
def bandpass_filter(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int =4,
)->np.ndarray:
    """
    params:
        - lowcut:
        - highcut:
        - fs: sampling frequency 
        - order: 

    """
    sos = butter(order, [lowcut,highcut], btype="band",fs=fs, output="sos") # second-order sections
    filtered_signal = sosfiltfilt(sos, signal, axis=0) 
    return filtered_signal 


# Normalize each lead within a signle record using min-Max method: [0,1] range 
def normalize(
    signals: np.ndarray,
    scaler: Optional[MinMaxScaler]=None,
)-> Tuple[np.ndarray,MinMaxScaler]:
    """
    params:
        - signals: (T,lead)
        - scaler: standardization method - min-Max  
    """
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
        return  scaler.fit_transform(signals), scaler     

    return scaler.transform(signals), scaler
    

def preprocess_record(
    signal: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
    scaler: Optional[MinMaxScaler] = None,
    return_scaler: bool = False,
)-> Union[np.ndarray, Tuple[np.ndarray,MinMaxScaler]]:
    """ 
    Input:(T,leads) || (T,) - float64
    Output: (T,leads) - float32: standardize [0,1]  
    """
    signals = np.asarray(signal, dtype=np.float64)
    if signals.ndim == 1:
        signals = signals[:, None]

    filtered = bandpass_filter(signal=signals, lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    out, scaler = normalize(filtered, scaler)
    out = out.astype(np.float32)

    return (out, scaler) if return_scaler else out
