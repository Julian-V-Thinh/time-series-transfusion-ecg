

from dataclasses import dataclass


@dataclass(frozen=True)
class GenTrainingConfig:
    checkpoint_path: str = "./checkpoint"
    artifacts_path: str = "./artifacts"

@dataclass(frozen=True)
class Hyperparameters:
    seed: int = 42
    learning_rate: float = 1e-4
    batch_size: int = 32
    epochs: int = 100
    latent_dim: int = 128
    num_layers: int = 4
    n_heads: int = 8
    seq_len: int = 1000
    timesteps: int = 1000
    beta_schedule: str = "linear"
    objective: str = "mse"


