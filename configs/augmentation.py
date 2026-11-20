from dataclasses import dataclass


@dataclass(frozen=True)
class AugmentationConfigs:

    length: int = 512
    pos_sample: int = 12 
    samples: int = 24
        



