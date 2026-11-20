from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional

from configs.data import BaseDatasetConfig, MITBIHDataset


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut: float = 0.5
    highcut: float = 40.0
    order: int = 4

    def __post_init__(self):
        if not (0 < self.lowcut < self.highcut):
            raise ValueError("[WARN] 0 < lowcut < highcut")


@dataclass(frozen=True)
class BaseWindowingConfig:
    method: str = field(default="base", init=False)
    strategy: Literal["hard_fixed", "rpeak", "adaptive"] = field(
        default="hard_fixed", init=False
    )


@dataclass(frozen=True)
class FixedWindowingConfig(BaseWindowingConfig):
    method: str = field(default="hard_fixed", init=False)
    seq_len: int = 512
    stride: int = 512

    def __post_init__(self):
        if self.seq_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len và stride phải > 0")


@dataclass(frozen=True)
class AdaptiveWindowingConfig(BaseWindowingConfig):
    """Adaptive beat segmentation dùng BeatCNN scorer (Algorithm 1-2)."""

    method: str = field(default="adaptive", init=False)
    strategy: Literal["hard_fixed", "rpeak", "adaptive"] = field(
        default="adaptive", init=False
    )
    checkpoint: Optional[str] = None
    arch: Literal["paper", "paper_bn", "resnet"] = "paper"
    boundary_method: Literal["I", "II"] = "II"
    fs: Optional[int] = None
    pb: float = 0.9
    K: int = 16
    eta_w: float = 0.9
    eta_of: float = 0.1
    eta_ar: float = 5 / 11
    eta_s: Optional[float] = None
    eta_cmin: float = 0.45
    eta_cmax: float = 1.45
    eta_sof: float = 0.02
    eta_delta: float = 0.9
    eta_l: float = 0.5
    eta_r: float = 0.5
    init_beats: int = 16
    min_interval_s: float = 0.2
    max_init_retries: int = 300

    def segmenter_kwargs(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "pb": self.pb,
            "K": self.K,
            "eta_w": self.eta_w,
            "eta_of": self.eta_of,
            "eta_ar": self.eta_ar,
            "eta_s": self.eta_s,
            "eta_cmin": self.eta_cmin,
            "eta_cmax": self.eta_cmax,
            "eta_sof": self.eta_sof,
            "eta_delta": self.eta_delta,
            "eta_l": self.eta_l,
            "eta_r": self.eta_r,
            "init_beats": self.init_beats,
            "min_interval_s": self.min_interval_s,
            "max_init_retries": self.max_init_retries,
        }
        if self.fs is not None:
            d["fs"] = self.fs
        return d


@dataclass(frozen=True)
class SegmentationConfig:
    processed_root_dir: str = "./artifacts/data/processed"
    data_source: Literal["real", "synthetic"] = "real"
    shuffle: bool = True
    seed: int = 2021


@dataclass(frozen=True)
class ProcessingPipeline:
    dataset_cfg: BaseDatasetConfig = field(default_factory=MITBIHDataset)
    bandpass_filter_cfg: BandpassFilterConfig = field(default_factory=BandpassFilterConfig )
    windowing_cfg: BaseWindowingConfig = field(default_factory=FixedWindowingConfig)
    segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
