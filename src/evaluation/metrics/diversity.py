from __future__ import annotations  

import os 

import numpy as np 

from .metric import BaseMetric

try:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import tsgm  # noqa: F401
    from tsgm.metrics import (
        DiscriminativeMetric,
        EntropyMetric,
        ShannonEntropyMetric,
    )

    discriminative_metric = DiscriminativeMetric()
    spectral_entropy_metric = EntropyMetric()
    shannon_entropy_metric = ShannonEntropyMetric()
    AVAILABLE_TSGM = True
except Exception:
    discriminative_metric = spectral_entropy_metric = shannon_entropy_metric = pairwise_distance_metric = None
    AVAILABLE_TSGM = False



class SpectralEntropy(BaseMetric): 
    # 2. spectral entropy
    # TSGM Framework 
    
class ShannonEntropy(BaseMetric):
    # 3. shannon entropy 
    # TSGM Framework

class DiscriminativeScore(BaseMetric):
    # 1. discrimiantive score 
    # TSGM Framework

class DensityCoverage(BaseMetric):
    # 4. coverage density 
    # Refernce:  https://github.com/nicolassalvy/ClippedDensityCoverage/tree/main


