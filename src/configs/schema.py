"""Configuration schemas moved verbatim from ``configs/data.py``/``configs/model.py``.

The dataclasses are *local*: they are declared inside cached factories
(:func:`data_types`, :func:`config_types`, :func:`augmentation_types`) and
published through module-level ``__getattr__`` so no dataclass lives at module
scope. Values for BeatCNN come from ``configs/beatcnn.yaml`` and are cached with
:func:`functools.lru_cache`.

Note (Vietnamese): các dataclass được khai báo cục bộ trong factory có cache,
không đặt ở mức module; giá trị mặc định đọc từ configs/beatcnn.yaml.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Mapping

from configs import MITBIH_SPLITS, get_mitbih_records, load_config

__all__ = [
    "ARCH_ALIASES",
    "ARCH_CHOICES",
    "ARCH_SPECS",
    "ArchSpec",
    "AugmentationConfig",
    "BEAT_SYMBOLS",
    "BeatCNNConfig",
    "MITBIHDataset",
    "arch_aliases",
    "arch_choices",
    "arch_specs",
    "arch_specs_to_dict",
    "augmentation_settings",
    "augmentation_types",
    "beat_symbols",
    "beatcnn_settings",
    "config_types",
    "data_types",
    "mitbih_dataset",
    "model_defaults",
    "resolve_spec",
]


@lru_cache(maxsize=1)
def data_types() -> SimpleNamespace:
    """Create and cache the local MIT-BIH config dataclass."""

    @dataclass(frozen=True)
    class MITBIHDataset:
        """MIT-BIH paths, sampling rate, and inter-patient record splits."""

        data_dir: str = "datasets/mitdb/1.0.0"
        fs: float = 360.0
        train_records: tuple[str, ...] = field(
            default_factory=lambda: tuple(get_mitbih_records()[0])
        )
        test_records: tuple[str, ...] = field(
            default_factory=lambda: tuple(get_mitbih_records()[1])
        )
        paced_record: tuple[str, ...] = field(
            default_factory=lambda: tuple(MITBIH_SPLITS["paced"])
        )
        beat_symbols: frozenset[str] = field(
            default_factory=lambda: frozenset(MITBIH_SPLITS["beat_symbols"])
        )

        def to_dict(self) -> dict[str, Any]:
            """Return a plain serialisable copy of the configuration."""
            return asdict(self)

    return SimpleNamespace(MITBIHDataset=MITBIHDataset)


@lru_cache(maxsize=1)
def mitbih_dataset() -> Any:
    """Return the cached default ``MITBIHDataset`` instance."""
    return data_types().MITBIHDataset()


@lru_cache(maxsize=1)
def beat_symbols() -> frozenset[str]:
    """Return the cached set of valid AAMI beat annotation symbols."""
    return mitbih_dataset().beat_symbols


def _section(value: Any) -> dict[str, Any]:
    """Return a plain dict from either a ConfigNode or a mapping."""
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value or {})


@lru_cache(maxsize=1)
def config_types() -> SimpleNamespace:
    """Create and cache the BeatCNN config dataclasses inside this factory."""

    @dataclass
    class BeatCNNConfig:
        """Hyperparameters accepted by the BeatCNN model family."""

        version: str = "v0"
        channels: list[int] = field(default_factory=lambda: [16, 32, 64, 128, 128])
        kernels: list[int] = field(default_factory=lambda: [49, 25, 15, 9, 9])
        dropout: float = 0.5
        batch_norm: bool = False
        coord: bool = False
        stem_kernel: int = 15
        kernel: int = 9
        block_dropout: float = 0.1
        head_dropout: float = 0.5
        se: bool = True

        def to_dict(self) -> dict[str, Any]:
            """Return a JSON-serialisable copy of every field."""
            return asdict(self)

        @classmethod
        def from_arch(
            cls,
            arch: str | Any | Mapping[str, Any],
            **overrides: Any,
        ) -> "BeatCNNConfig":
            """Build a config from an architecture alias and optional overrides."""
            types = config_types()
            specs = arch_specs()
            if isinstance(arch, cls):
                values = arch.to_dict()
            elif isinstance(arch, types.ArchSpec):
                values = arch.config.to_dict()
            elif isinstance(arch, Mapping):
                values = dict(arch)
            else:
                version = arch_aliases().get(str(arch).lower())
                if version is None:
                    raise ValueError(f"Unknown BeatCNN architecture: {arch}")
                values = specs[version].config.to_dict()
            values.update(overrides)
            names = {item.name for item in fields(cls)}
            return cls(**{key: value for key, value in values.items() if key in names})

        def model_kwargs(self) -> dict[str, Any]:
            """Return only the constructor arguments accepted by this version."""
            values = self.to_dict()
            values.pop("version", None)
            if self.version in {"v0", "paper"}:
                keys = ("channels", "kernels", "dropout", "batch_norm", "coord")
            elif self.version in {"v1", "paper_bn"}:
                # The v1 class always enables BatchNorm in its own constructor.
                keys = ("channels", "kernels", "dropout", "coord")
            elif self.version in {"v2", "resnet"}:
                keys = (
                    "channels",
                    "stem_kernel",
                    "kernel",
                    "block_dropout",
                    "head_dropout",
                    "se",
                    "coord",
                )
            else:
                raise ValueError(f"Unknown BeatCNN version: {self.version}")
            return {key: values[key] for key in keys if key in values}

    @dataclass(frozen=True)
    class ArchSpec:
        """Description of one BeatCNN architecture version."""

        key: str
        version: str
        arch: str
        name: str
        reference: str
        module: str
        config: BeatCNNConfig

    return SimpleNamespace(BeatCNNConfig=BeatCNNConfig, ArchSpec=ArchSpec)


@lru_cache(maxsize=1)
def augmentation_types() -> SimpleNamespace:
    """Create and cache the local augmentation config dataclass."""

    @dataclass(frozen=True)
    class AugmentationConfig:
        """Fixed-length sample configuration for the BeatCNN classifier."""

        length: int = 512
        n_pos: int = 12

    return SimpleNamespace(AugmentationConfig=AugmentationConfig)


@lru_cache(maxsize=1)
def beatcnn_settings() -> SimpleNamespace:
    """Cache the ``model`` and ``augmentation`` sections of beatcnn.yaml."""
    raw = load_config("configs/beatcnn.yaml")
    return SimpleNamespace(
        model=_section(raw.get("model")),
        augmentation=_section(raw.get("augmentation")),
    )


@lru_cache(maxsize=1)
def augmentation_settings() -> Any:
    """Return the cached augmentation config built from YAML values."""
    raw = dict(beatcnn_settings().augmentation)
    # Accept the older ``pos_sample`` spelling from previous configs.
    if "pos_sample" in raw:
        raw["n_pos"] = raw.pop("pos_sample")
    cls = augmentation_types().AugmentationConfig
    names = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in raw.items() if key in names})


@lru_cache(maxsize=1)
def model_defaults() -> dict[str, Any]:
    """Return a copy of the YAML model defaults used by every architecture."""
    return copy.deepcopy(dict(beatcnn_settings().model))


@lru_cache(maxsize=1)
def arch_specs() -> dict[str, Any]:
    """Build and cache one :class:`ArchSpec` per canonical version."""
    types = config_types()
    config_names = {item.name for item in fields(types.BeatCNNConfig)}
    defaults = {
        key: value for key, value in model_defaults().items() if key in config_names
    }
    entries = {
        "v0": {
            "version": "v0",
            "arch": "paper",
            "name": "Niroshana et al. baseline CNN",
            "reference": "Sci. Rep. 13:11039 (2023)",
            "module": "src.models.beatcnn.v0_cnn",
        },
        "v1": {
            "version": "v1",
            "arch": "paper_bn",
            "name": "Baseline CNN with BatchNorm",
            "reference": "Sci. Rep. 13:11039 (2023) + BatchNorm",
            "module": "src.models.beatcnn.v1_cnn_bn",
        },
        "v2": {
            "version": "v2",
            "arch": "resnet",
            "name": "Pre-activation ResNet with squeeze-excitation",
            "reference": "Proposed variant",
            "module": "src.models.beatcnn.v2_resnet",
        },
    }
    specs: dict[str, Any] = {}
    for key, meta in entries.items():
        values = copy.deepcopy(defaults)
        values["version"] = meta["version"]
        if key == "v1":
            values["coord"] = False
        specs[key] = types.ArchSpec(
            key=key,
            config=types.BeatCNNConfig(**values),
            **meta,
        )
    return specs


@lru_cache(maxsize=1)
def arch_aliases() -> dict[str, str]:
    """Return the cached mapping from user-facing names to canonical versions."""
    aliases = {
        "v0": "v0",
        "v0_paper": "v0",
        "paper": "v0",
        "niroshana": "v0",
        "v1": "v1",
        "v1_paper_bn": "v1",
        "paper_bn": "v1",
        "v2": "v2",
        "v2_resnet": "v2",
        "resnet": "v2",
    }
    for spec in arch_specs().values():
        aliases.setdefault(spec.arch, spec.version)
    return aliases


@lru_cache(maxsize=1)
def arch_choices() -> tuple[str, ...]:
    """Return the sorted architecture names accepted by the CLI."""
    return tuple(sorted(arch_aliases()))


def resolve_spec(value: Any = "paper") -> Any:
    """Resolve an alias, version, arch name, spec, or config to an ``ArchSpec``."""
    types = config_types()
    if isinstance(value, types.ArchSpec):
        return value
    if isinstance(value, types.BeatCNNConfig):
        value = value.version
    if isinstance(value, Mapping):
        value = value.get("version") or value.get("arch") or "paper"
    version = arch_aliases().get(str(value).lower())
    if version is None:
        raise ValueError(f"Unknown BeatCNN architecture: {value}")
    return arch_specs()[version]


def arch_specs_to_dict() -> dict[str, dict[str, Any]]:
    """Return serialisable architecture specs keyed by canonical version."""
    result: dict[str, dict[str, Any]] = {}
    for spec in arch_specs().values():
        payload = spec.config.to_dict()
        payload.update(
            {
                "key": spec.key,
                "arch": spec.arch,
                "name": spec.name,
                "reference": spec.reference,
                "module": spec.module,
            }
        )
        result[spec.version] = payload
    return result


def __getattr__(name: str) -> Any:
    """Expose locally declared dataclasses and cached config objects lazily."""
    if name == "MITBIHDataset":
        return data_types().MITBIHDataset
    if name == "BEAT_SYMBOLS":
        return beat_symbols()
    if name in {"BeatCNNConfig", "ArchSpec"}:
        return getattr(config_types(), name)
    if name == "AugmentationConfig":
        return getattr(augmentation_types(), name)
    if name == "ARCH_SPECS":
        return arch_specs()
    if name == "ARCH_ALIASES":
        return arch_aliases()
    if name == "ARCH_CHOICES":
        return arch_choices()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
