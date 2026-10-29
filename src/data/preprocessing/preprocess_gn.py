from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import MinMaxScaler 


"""
##############################################################################
#*****************************************************************************
# Julian-VThinh Hello
#*****************************************************************************
##############################################################################
"""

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

###############
# AUGMENTATION
###############

@dataclass
class BeatTriplet:
    signal: np.ndarray
    cp_left: int
    cp_main: int
    cp_right: int

class PositiveAugmenter:
    """Generate positive segments (beat segments with augmentation)"""
    
    def __call__(self, triplet: BeatTriplet, M: int) -> List[np.ndarray]:
        """
        Generate multiple positive segments from a beat triplet
        Args:
            triplet: BeatTriplet containing the signal and critical points
            M: Target segment length
        Returns:
            List of positive segments
        """
        segments = []
        
        # Extract main beat as base
        main_beat = extract_main_beat(triplet)
        
        # Apply augmentations
        # 1. Original beat
        segments.append(main_beat)
        
        # 2. Slightly shifted version
        shift = int(0.05 * M)
        if len(main_beat) > shift:
            shifted = main_beat[shift:]
            if len(shifted) < M:
                shifted = np.pad(shifted, (0, M - len(shifted)))
            segments.append(shifted[:M])
        
        # 3. Add small noise
        noisy = main_beat + np.random.normal(0, 0.01, len(main_beat))
        segments.append(noisy[:M])
        
        # 4. Scale amplitude
        scaled = main_beat * np.random.uniform(0.9, 1.1)
        segments.append(scaled[:M])
        
        return [prepare_segment(seg, M=M) for seg in segments]


class NegativeAugmenter:
    """Generate negative segments (non-beat segments)"""
    
    def __call__(self, triplet: BeatTriplet) -> List[np.ndarray]:
        """
        Generate negative segments from inter-beat intervals
        Args:
            triplet: BeatTriplet containing the signal and critical points
        Returns:
            List of negative segments (non-beat intervals)
        """
        segments = []
        
        # Extract inter-beat intervals
        pre_interval = triplet.signal[:triplet.cp_main]
        post_interval = triplet.signal[triplet.cp_main:]
        
        # Take random windows from non-beat regions
        if len(pre_interval) > 100:
            start = np.random.randint(0, len(pre_interval) - 100)
            segments.append(pre_interval[start:start+100])
        
        if len(post_interval) > 100:
            start = np.random.randint(0, len(post_interval) - 100)
            segments.append(post_interval[start:start+100])
        
        # Also take inter-beat region
        inter_beat = triplet.signal[triplet.cp_left:triplet.cp_right]
        if len(inter_beat) > 100:
            segments.append(inter_beat[:100])
        
        return segments


def extract_main_beat(triplet: BeatTriplet) -> np.ndarray:
    """
    Extract the main beat segment around the central critical point
    Args:
        triplet: BeatTriplet containing the signal and critical points
    Returns:
        Array containing the main beat
    """
    # Extract window around the main beat
    window_size = 256  # Default window size
    half_window = window_size // 2
    
    start = max(0, triplet.cp_main - half_window)
    end = min(len(triplet.signal), triplet.cp_main + half_window)
    
    beat = triplet.signal[start:end]
    
    # Pad if necessary
    if len(beat) < window_size:
        beat = np.pad(beat, (0, window_size - len(beat)))
    
    return beat


def prepare_segment(segment: np.ndarray, M: int = 512, return_tensor: bool = True):
    """
    Prepare a segment for model input
    Args:
        segment: Input segment array
        M: Target length
        return_tensor: Whether to return a torch tensor
    Returns:
        Processed segment
    """
    # Ensure segment is 1D
    if segment.ndim > 1:
        segment = segment.flatten()
    
    # Trim or pad to length M
    if len(segment) > M:
        # Take center segment
        center = len(segment) // 2
        half = M // 2
        segment = segment[center - half:center + half]
    elif len(segment) < M:
        # Pad with zeros
        pad_left = (M - len(segment)) // 2
        pad_right = M - len(segment) - pad_left
        segment = np.pad(segment, (pad_left, pad_right))
    
    # Normalize
    if segment.std() > 0:
        segment = (segment - segment.mean()) / segment.std()
    
    if return_tensor:
        return torch.from_numpy(segment).float()
    
    return segment
