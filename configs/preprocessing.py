"""Configuration objects for filtering, beat windowing and segmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal, Optional

from configs.data import BaseDatasetConfig, MITBIHDataset


@dataclass(frozen=True)
class BandpassFilterConfig:
    """Band-pass filter settings applied to raw ECG signals.

    Args:
        lowcut: Lower cutoff frequency in hertz.
        highcut: Upper cutoff frequency in hertz.
        order: Filter order passed to the signal-processing backend.
    """

    lowcut: float = 0.5
    highcut: float = 40.0
    order: int = 4

    def __post_init__(self):
        """Check that the cutoff frequencies form a valid increasing pair.

        Raises:
            ValueError: If the cutoffs do not satisfy ``0 < lowcut < highcut``.
        """
        if not (0 < self.lowcut < self.highcut):
            raise ValueError("lowcut and highcut must satisfy 0 < lowcut < highcut")


@dataclass(frozen=True)
class BaseWindowingConfig:
    """Base fields shared by all beat-windowing strategies.

    Args:
        method: Strategy name; derived from the concrete subclass.
        strategy: Coarse strategy category used by downstream code.
    """

    method: str = field(default="base", init=False)
    strategy: Literal["hard_fixed", "rpeak", "adaptive"] = field(
        default="hard_fixed", init=False
    )


@dataclass(frozen=True)
class FixedWindowingConfig(BaseWindowingConfig):
    """Fixed-length slicing of each record into consecutive beat windows.

    Args:
        method: Strategy name, fixed to ``"hard_fixed"``.
        seq_len: Number of samples per window.
        stride: Number of samples between consecutive window starts.
    """

    method: str = field(default="hard_fixed", init=False)
    seq_len: int = 512
    stride: int = 512

    def __post_init__(self):
        """Check that the window length and stride are strictly positive.

        Raises:
            ValueError: If ``seq_len`` or ``stride`` is not positive.
        """
        if self.seq_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len and stride must be > 0")


@dataclass(frozen=True)
class AdaptiveWindowingConfig(BaseWindowingConfig):
    """Adaptive beat segmentation driven by a BeatCNN scorer (Algorithms 1-2).

    Args:
        method: Strategy name, fixed to ``"adaptive"``.
        strategy: Strategy category, fixed to ``"adaptive"``.
        checkpoint: Optional path to trained BeatCNN weights; ``None`` builds
            a randomly initialized model for smoke tests.
        arch: Architecture key used when no checkpoint is supplied.
        boundary_method: Beat-boundary rule, ``"I"`` or ``"II"``.
        fs: Optional sampling frequency override in hertz.
        pb: Probability threshold for accepting a candidate beat.
        K: Number of candidate beats considered during initialization.
        eta_w: Window-score weighting factor.
        eta_of: Overlap penalty factor.
        eta_ar: Arrhythmia adjustment factor.
        eta_s: Optional score-scale factor.
        eta_cmin: Lower bound for the candidate score scale.
        eta_cmax: Upper bound for the candidate score scale.
        eta_sof: Soft-offset applied to overlap scoring.
        eta_delta: Score-decay factor between beats.
        eta_l: Weight of the left boundary.
        eta_r: Weight of the right boundary.
        init_beats: Number of beats used to initialize the segmenter.
        min_interval_s: Minimum allowed spacing between beats, in seconds.
        max_init_retries: Maximum attempts to find a valid initialization.
    """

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
        """Return the scoring and threshold parameters for the segmenter.

        The optional ``fs`` field is included only when it was explicitly set.

        Returns:
            Keyword arguments accepted by the adaptive segmenter.
        """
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
    """Output and sampling settings for the segmentation stage.

    Args:
        processed_root_dir: Root directory receiving segmented arrays and traces.
        data_source: Source of the records, ``"real"`` or ``"synthetic"``.
        shuffle: Whether to shuffle records before splitting.
        seed: Seed controlling record shuffling.
    """

    processed_root_dir: str = "./artifacts/data/processed"
    data_source: Literal["real", "synthetic"] = "real"
    shuffle: bool = True
    seed: int = 2021


@dataclass(frozen=True)
class ProcessingPipeline:
    """Bundle of configuration objects that define one preprocessing run.

    Args:
        dataset_cfg: Dataset reader, split and lead settings.
        bandpass_filter_cfg: Frequency filtering settings.
        windowing_cfg: Chosen beat-windowing strategy and parameters.
        segmentation_cfg: Output location and sampling settings.
        notes: Optional free-form description of the run.
    """

    dataset_cfg: BaseDatasetConfig = field(default_factory=MITBIHDataset)
    bandpass_filter_cfg: BandpassFilterConfig = field(default_factory=BandpassFilterConfig )
    windowing_cfg: BaseWindowingConfig = field(default_factory=FixedWindowingConfig)
    segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
    notes: str = ""

    def to_dict(self) -> dict:
        """Return the whole pipeline configuration as a nested dictionary.

        Returns:
            A new dictionary suitable for JSON serialization and run metadata.
        """
        return asdict(self)
