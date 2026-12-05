from __future__ import annotations 

import os 

import numpy as np 
from typing import Any, Dict, Optional, Union 

from .metric import BaseMetric


class MMD(BaseMetric):
    #TODO: 1. mmd: multi-scale-rbf kernel, R-peak aligned 
    #Reference: https://github.com/vlbthambawita/ECGEN-Eval/blob/main/ecgen_eval/metrics/mmd.py
    pass


class ContextFID(BaseMetric): 
    #TODO: 2.1 context-fid: TS2Vec encoder 
    #Reference: https://github.com/Y-debug-sys/Diffusion-TS/tree/main
    pass

class FED(BaseMetric):
    # 2.2 FED:  RetNet encoder, pretrained on ECG

class ACF(BaseMetric):
    #TODO: 5. ACF (autocorrelation function)  
    pass

class PSD(BaseMetric):
    #TODO: 7. PSD: 
    pass


class FFTMAE(BaseMetric):
    #TODO: 6. FFT mae: 
    pass

class DTW(BaseMetric):
    # 3. DTW:  

class SigW1(BaseMetric):
    # 4. Sig-W1:  

class PearsonCorrelation(BaseMetric):
    # 8. Pearson correlation: 

class RMSE(BaseMetric):
    # 9. RMSE: not apply pair-level

class MultivariateHellingerDistance(BaseMetric):
    # 10. multivariate hellinger distance 


# alpha-precision and beta-recall


