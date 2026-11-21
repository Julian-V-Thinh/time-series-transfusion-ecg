"""Registry and hyperparameters for the supported BeatCNN architectures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple

__all__ = [
    "BeatCNNConfig",
    "ArchSpec",
    "ARCH_SPECS",
    "ARCH_ALIASES",
    "ARCH_CHOICES",
    "resolve_spec",
    "arch_specs_to_dict",
]


@dataclass
class BeatCNNConfig:
    """Hyperparameters of one BeatCNN variant, kept compatible with old checkpoints.

    Args:
        version: Registry version string (``v0``, ``v1`` or ``v2``).
        arch: Architecture key (``paper``, ``paper_bn`` or ``resnet``).
        channels: Output channels of each convolution or residual stage.
        kernels: Convolution kernel widths used by the paper architectures.
        dropout: Dropout probability before the classification head.
        batch_norm: Whether to use batch normalization (paper ``v0`` only).
        coord: Whether to append a positional channel to the input.
        stem_kernel: Kernel width of the initial ResNet convolution.
        kernel: Kernel width inside ResNet residual blocks.
        block_dropout: Dropout probability inside ResNet residual blocks.
        head_dropout: Dropout probability before the ResNet classification head.
        se: Whether to apply squeeze-and-excitation in ResNet blocks.
    """

    version: str = "v0"
    arch: str = "paper"  # paper | paper_bn | resnet
    channels: Tuple[int, ...] = field(default_factory=lambda: (16, 32, 64, 128, 128))
    kernels: Tuple[int, ...] = field(default_factory=lambda: (49, 25, 15, 9, 9))
    dropout: float = 0.5
    batch_norm: bool = False
    coord: bool = False
    # ResNet-specific fields, used only when arch == "resnet".
    stem_kernel: int = 15
    kernel: int = 9
    block_dropout: float = 0.1
    head_dropout: float = 0.5
    se: bool = True

    @classmethod
    def from_arch(cls, arch: str = "paper", **overrides: Any) -> "BeatCNNConfig":
        """Build a configuration from a registered architecture name.

        Args:
            arch: Version key, alias, architecture spec or existing config.
            **overrides: Field values that replace the registry defaults.

        Returns:
            A config whose ``arch`` and ``version`` always match the registry.

        Raises:
            ValueError: If ``arch`` is not a known architecture.
        """
        spec = resolve_spec(arch)
        data = asdict(spec.config)
        if overrides:
            data.update(overrides)
        # The registry always decides arch and version to avoid name drift.
        data["arch"] = spec.arch
        data["version"] = spec.version
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        """Return all configuration fields as a plain dictionary.

        Returns:
            A new dictionary containing every field of this config.
        """
        return asdict(self)

    def model_kwargs(self) -> Dict[str, Any]:
        """Return only the keyword arguments accepted by the matching model class.

        Returns:
            Constructor arguments for the selected architecture.

        Raises:
            ValueError: If ``arch`` is not one of the supported architectures.
        """
        if self.arch in {"paper", "paper_bn"}:
            kwargs: Dict[str, Any] = {
                "channels": tuple(self.channels),
                "kernels": tuple(self.kernels),
                "dropout": float(self.dropout),
                "coord": bool(self.coord),
            }
            # v0 still accepts batch_norm for old checkpoints; v1 always enables it.
            if self.arch == "paper":
                kwargs["batch_norm"] = bool(self.batch_norm)
            return kwargs
        if self.arch == "resnet":
            return {
                "channels": tuple(self.channels),
                "stem_kernel": int(self.stem_kernel),
                "kernel": int(self.kernel),
                "block_dropout": float(self.block_dropout),
                "head_dropout": float(self.head_dropout),
                "se": bool(self.se),
                "coord": bool(self.coord),
            }
        raise ValueError(f"unknown arch '{self.arch}'")


@dataclass(frozen=True)
class ArchSpec:
    """Descriptive record for one registered architecture version.

    Args:
        version: Canonical version key such as ``v0``.
        arch: Architecture key used by model builders.
        name: Human-readable architecture name.
        reference: Paper or source that introduced the variant.
        module: Relative path to the implementation module.
        class_name: Name of the model class inside that module.
        aliases: Alternative names accepted by :func:`resolve_spec`.
        notes: Short description of the architecture's structure.
        config: Default hyperparameters for this version.
    """

    version: str
    arch: str
    name: str
    reference: str
    module: str
    class_name: str
    aliases: Tuple[str, ...]
    notes: str
    config: BeatCNNConfig

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the spec and its hyperparameters for run metadata.

        Returns:
            Dictionary with identity fields, aliases, notes and ``params``.
        """
        return {
            "version": self.version,
            "arch": self.arch,
            "name": self.name,
            "reference": self.reference,
            "module": self.module,
            "class": self.class_name,
            "aliases": list(self.aliases),
            "notes": self.notes,
            "params": self.config.to_dict(),
        }


_ARCH_DEFS: Tuple[Dict[str, Any], ...] = (
    {
        "version": "v0",
        "arch": "paper",
        "name": "Original paper (Niroshana CNN)",
        "reference": "Niroshana et al., Sci. Rep. 13:11039, 2023",
        "module": "src/models/beatcnn/v0_paper.py",
        "class_name": "ECGBeatCNN",
        "aliases": ("paper", "niroshana", "v0_paper"),
        "notes": "5 x (Conv1d-ReLU-MaxPool) -> Flatten -> Dropout -> Linear(2).",
        "config": BeatCNNConfig(
            version="v0",
            arch="paper",
            channels=(16, 32, 64, 128, 128),
            kernels=(49, 25, 15, 9, 9),
            dropout=0.5,
            batch_norm=False,
            coord=False,
        ),
    },
    {
        "version": "v1",
        "arch": "paper_bn",
        "name": "Paper + BatchNorm",
        "reference": "Variant of v0 (Niroshana et al., 2023)",
        "module": "src/models/beatcnn/v1_paper_bn.py",
        "class_name": "ECGBeatCNNBatchNorm",
        "aliases": ("paper_bn", "v1_paper_bn"),
        "notes": "Same as v0 with BatchNorm1d after each convolution.",
        "config": BeatCNNConfig(
            version="v1",
            arch="paper_bn",
            channels=(16, 32, 64, 128, 128),
            kernels=(49, 25, 15, 9, 9),
            dropout=0.5,
            batch_norm=True,
            coord=False,
        ),
    },
    {
        "version": "v2",
        "arch": "resnet",
        "name": "ResNet pre-act + SE + coord",
        "reference": "Proposed variant (pre-activation ResNet + squeeze-excitation)",
        "module": "src/models/beatcnn/v2_resnet.py",
        "class_name": "ECGBeatResNet",
        "aliases": ("resnet", "v2_resnet"),
        "notes": "Stem + 5 pre-activation residual stages (stride 2) + SE + position channels.",
        "config": BeatCNNConfig(
            version="v2",
            arch="resnet",
            channels=(32, 48, 64, 96, 128),
            stem_kernel=15,
            kernel=9,
            block_dropout=0.1,
            head_dropout=0.5,
            se=True,
            coord=True,
            batch_norm=True,
        ),
    },
)

ARCH_SPECS: Dict[str, ArchSpec] = {
    definition["version"]: ArchSpec(**definition) for definition in _ARCH_DEFS
}

ARCH_ALIASES: Dict[str, str] = {
    alias: spec.version
    for spec in ARCH_SPECS.values()
    for alias in (spec.version, *spec.aliases)
}

# For argparse: accept both version names (v0...) and legacy arch names (paper...).
ARCH_CHOICES: Tuple[str, ...] = tuple(sorted(ARCH_ALIASES))


def resolve_spec(arch: str | ArchSpec | BeatCNNConfig) -> ArchSpec:
    """Resolve a name or alias to its architecture spec.

    Args:
        arch: Version key, alias, architecture spec or existing config. When a
            config is passed, its declared ``arch`` takes precedence over a
            mismatched default ``version``.

    Returns:
        The matching :class:`ArchSpec` from the registry.

    Raises:
        ValueError: If the name is not registered.
    """
    if isinstance(arch, ArchSpec):
        return arch
    if isinstance(arch, BeatCNNConfig):
        spec = ARCH_SPECS.get(arch.version)
        # Hand-built configs may carry a default version that disagrees with
        # their declared arch; in that case prefer the explicit arch value.
        if spec is None or (arch.arch and arch.arch != spec.arch and arch.arch in ARCH_ALIASES):
            return resolve_spec(arch.arch)
        return spec
    key = str(arch).strip().lower()
    if key not in ARCH_ALIASES:
        raise ValueError(
            f"unknown arch '{arch}'. Choose one of: {', '.join(ARCH_CHOICES)}"
        )
    return ARCH_SPECS[ARCH_ALIASES[key]]


def arch_specs_to_dict() -> Dict[str, Any]:
    """Snapshot the hyperparameters of every registered architecture.

    Returns:
        Mapping from version key to serialized spec; model parameter counts
        are not included.
    """
    return {version: spec.to_dict() for version, spec in ARCH_SPECS.items()}





