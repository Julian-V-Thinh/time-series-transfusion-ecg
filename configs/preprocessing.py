from dataclasses import asdict, dataclass, field

# =========================
# GenModel
# =========================


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut: float = 0.5
    highcut: float = 40.0
    order: int = 4

    def __post_init__(self):
        if not (0 < self.lowcut < self.highcut):
            raise ValueError("[WARN] 0 < lowcut < highcut")


# fixed_start_ovl
# adaptive_r


@dataclass(frozen=True)
class BaseWindowingConfig:
    method: str = field(default="base", init=False)

    stratery: Literal["hard_fixed", "rpeak", "adaptive"] = field(
        default="hard_fixed", init=False
    )


"""
FIWIN = Fixed Windowing
ADWIN = Adaptive Windowing
ol = overlap
Ex: FIWIN_R_ol_512_312 = Fixed Windowing, R-peak aligned, overlap 512, stride 312
    FIWIN_S_nol_512_312 = Fixed Windowing, Start aligned, no overlap 512, stride 312
{METHOD}_{ALIGNMENT}_{SEQ_LEN}_{STRIDE}_{tail_policy}_{sampling_rate}
"""


@dataclass(frozen=True)
class FixedWindowingConfig(BaseWindowingConfig):
    method: str = field(default="hard_fixed", init=False)
    seq_len: int = 512
    stride: int = 512

    def __post_init__(self):
        if self.seq_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len và stride phải > 0")


# class AdaptiveWindowingConfig(BaseWindowingConfig): ...  # TODO


@dataclass(frozen=True)
class SegmentationConfig:
    processed_root_dir: str = "./artifacts/data/processed"
    data_source: Literal["real", "synthetic"] = "real"
    shuffle: bool = True
    seed: int = 2021  # seed cho shuffle_with_trace


# @dataclass(frozen=True)
# class BaseWindowingConfig:
#     method: str = field(init=False)
#
#
# @dataclass(frozen=True)
# class FixedWindowingConfig(BaseWindowingConfig):
#
#     seq_len: int = 512
#     stride:  int = 512
#
#     def __post__init__(self):
#         self.method = "hard_fixed"
#
# # class AdaptiveWindowingConfig:
# #
# #     hype_prameter: int = 0
#
#
# @dataclass(frozen=True)
# class ProcessingPipeline:
#     dataset_cfg: BaseDatasetConfig = field(default_factory=MITBIHDataset)
#     bandpass_filter_cfg: BandpassFilterConfig = field(default_factory=BandpassFilterConfig)
#     windowing_cfg:       BaseWindowingConfig   = field(default_factory=FixedWindowingConfig)
#     segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
#     notes: str = ""
#
#     def to_dict(self)-> dict:
#         return asdict(self)
#


@dataclass(frozen=True)
class ProcessingPipeline:
    dataset_cfg: BaseDatasetConfig = field(default_factory=MITBIHDataset)
    bandpass_filter_cfg: BandpassFilterConfig = field(
        default_factory=BandpassFilterConfig
    )
    windowing_cfg: BaseWindowingConfig = field(default_factory=FixedWindowingConfig)
    segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# =========================
# CNNModel
# =========================


@dataclass(frozen=True)
class ProcessingCNNModel:

    length_segment: int = 512

    # TOLS = (25, 50, 75)
    #
    # M = 512  # độ dài đầu vào cố định của CNN (~1.4 s)
    # N_ALT = 24  # 12 mẫu dương + 12 mẫu âm cho mỗi nhịp
    # N_POS = 12
