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
    """Hyperparameter của một phiên bản BeatCNN (giữ tương thích checkpoint cũ)."""

    version: str = "v0"
    arch: str = "paper"  # paper | paper_bn | resnet
    channels: Tuple[int, ...] = field(default_factory=lambda: (16, 32, 64, 128, 128))
    kernels: Tuple[int, ...] = field(default_factory=lambda: (49, 25, 15, 9, 9))
    dropout: float = 0.5
    batch_norm: bool = False
    coord: bool = False
    # resnet-specific (dùng khi arch == "resnet")
    stem_kernel: int = 15
    kernel: int = 9
    block_dropout: float = 0.1
    head_dropout: float = 0.5
    se: bool = True

    @classmethod
    def from_arch(cls, arch: str = "paper", **overrides: Any) -> "BeatCNNConfig":
        spec = resolve_spec(arch)
        data = asdict(spec.config)
        if overrides:
            data.update(overrides)
        # arch/version luôn do registry quyết định, tránh lệch tên.
        data["arch"] = spec.arch
        data["version"] = spec.version
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def model_kwargs(self) -> Dict[str, Any]:
        """Chỉ trả các kwargs mà class kiến trúc tương ứng nhận."""
        if self.arch in {"paper", "paper_bn"}:
            kwargs: Dict[str, Any] = {
                "channels": tuple(self.channels),
                "kernels": tuple(self.kernels),
                "dropout": float(self.dropout),
                "coord": bool(self.coord),
            }
            # v0 vẫn nhận batch_norm để đọc checkpoint cũ; v1 luôn bật BN.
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
    """Thông tin "danh thiếp" của một phiên bản kiến trúc."""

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
        "name": "Paper gốc (Niroshana CNN)",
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
        "reference": "Biến thể của v0 (Niroshana et al., 2023)",
        "module": "src/models/beatcnn/v1_paper_bn.py",
        "class_name": "ECGBeatCNNBatchNorm",
        "aliases": ("paper_bn", "v1_paper_bn"),
        "notes": "Giống v0 nhưng thêm BatchNorm1d sau mỗi conv.",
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
        "reference": "Biến thể tự đề xuất (pre-activation ResNet + squeeze-excitation)",
        "module": "src/models/beatcnn/v2_resnet.py",
        "class_name": "ECGBeatResNet",
        "aliases": ("resnet", "v2_resnet"),
        "notes": "Stem + 5 stage pre-act residual (stride 2) + SE + kênh vị trí.",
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

# Dùng cho argparse: chấp nhận cả tên version (v0...) lẫn tên arch cũ (paper...).
ARCH_CHOICES: Tuple[str, ...] = tuple(sorted(ARCH_ALIASES))


def resolve_spec(arch: str | ArchSpec | BeatCNNConfig) -> ArchSpec:
    """Đổi tên/alias thành ArchSpec; hỗ trợ truyền thẳng spec/config."""
    if isinstance(arch, ArchSpec):
        return arch
    if isinstance(arch, BeatCNNConfig):
        spec = ARCH_SPECS.get(arch.version)
        # Config tự tạo (không qua from_arch) có thể có version mặc định không
        # khớp arch; trong trường hợp đó ưu tiên arch được khai báo rõ ràng.
        if spec is None or (arch.arch and arch.arch != spec.arch and arch.arch in ARCH_ALIASES):
            return resolve_spec(arch.arch)
        return spec
    key = str(arch).strip().lower()
    if key not in ARCH_ALIASES:
        raise ValueError(
            f"unknown arch '{arch}'. Chọn một trong: {', '.join(ARCH_CHOICES)}"
        )
    return ARCH_SPECS[ARCH_ALIASES[key]]


def arch_specs_to_dict() -> Dict[str, Any]:
    """Snapshot toàn bộ tham số kiến trúc (chưa đếm số tham số mô hình)."""
    return {version: spec.to_dict() for version, spec in ARCH_SPECS.items()}





