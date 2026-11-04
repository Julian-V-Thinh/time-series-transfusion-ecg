from dataclasses import dataclass

@dataclass(frozen=True)
class HyperParamsCNN:
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 15            

