"""BeatCNN - một file cho mỗi phiên bản kiến trúc.

    v0_paper.py     : paper gốc Niroshana et al., Sci. Rep. 13:11039, 2023
    v1_paper_bn.py  : paper + BatchNorm
    v2_resnet.py    : ResNet pre-activation + SE + positional channel

API công khai (``build_model``, ``save_checkpoint``, ``load_checkpoint``, ...)
được giữ nguyên so với file ``beatcnn.py`` cũ để không phải đổi pipeline.

Tham số của từng phiên bản nằm tập trung trong ``configs/model.py`` (``ARCH_SPECS``).
Gọi ``save_architecture_params(path)`` khi train để ghi file JSON dùng cho
việc so sánh giữa các kiến trúc.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from configs.model import (
    ARCH_ALIASES,
    ARCH_CHOICES,
    ARCH_SPECS,
    ArchSpec,
    BeatCNNConfig,
    arch_specs_to_dict,
    resolve_spec,
)

from .base import INPUT_LEN, NUM_CLASSES, NVB, VB, BeatNet, _BeatNet, _init_weights
from .v0_paper import ECGBeatCNN
from .v1_paper_bn import ECGBeatCNNBatchNorm
from .v2_resnet import ECGBeatResNet

__all__ = [
    "INPUT_LEN",
    "NUM_CLASSES",
    "NVB",
    "VB",
    "BeatCNNConfig",
    "ArchSpec",
    "ARCH_SPECS",
    "ARCH_ALIASES",
    "ARCH_CHOICES",
    "resolve_spec",
    "arch_specs_to_dict",
    "architecture_params",
    "save_architecture_params",
    "BeatNet",
    "_BeatNet",
    "ECGBeatCNN",
    "ECGBeatCNNBatchNorm",
    "ECGBeatResNet",
    "build_model",
    "save_checkpoint",
    "load_checkpoint",
]

_MODEL_CLASSES = {
    "v0": ECGBeatCNN,
    "v1": ECGBeatCNNBatchNorm,
    "v2": ECGBeatResNet,
}


def build_model(arch: str | ArchSpec | BeatCNNConfig = "paper", **overrides: Any) -> BeatNet:
    """Factory tạo BeatCNN theo tên version/arch hoặc theo config.

    Tên được chấp nhận: ``v0``/``v0_paper``/``paper``/``niroshana``,
    ``v1``/``v1_paper_bn``/``paper_bn``, ``v2``/``v2_resnet``/``resnet``.
    """
    if isinstance(arch, BeatCNNConfig):
        overrides = {**arch.to_dict(), **overrides}
    # arch do registry quyết định; tránh lặp tham số khi gọi from_arch.
    overrides.pop("arch", None)
    spec = resolve_spec(arch)
    cfg = BeatCNNConfig.from_arch(spec.arch, **overrides)
    return _MODEL_CLASSES[spec.version](**cfg.model_kwargs())


def architecture_params(with_param_count: bool = True) -> dict[str, Any]:
    """Toàn bộ hyperparameter + số tham số của các phiên bản (để so sánh)."""
    result = arch_specs_to_dict()
    if with_param_count:
        for version, spec in result.items():
            spec["n_params"] = build_model(version).n_params()
    return result


def save_architecture_params(path: str | Path, with_param_count: bool = True) -> Path:
    """Ghi snapshot tham số kiến trúc ra JSON (dùng để so sánh các lần chạy)."""
    payload = {
        "schema": 1,
        "io_contract": {
            "input": {"shape": [1, INPUT_LEN], "dtype": "float32",
                      "note": "đã căn giữa + min-max [0, 1]"},
            "output": {"shape": [1, NUM_CLASSES], "labels": {str(NVB): "NVB", str(VB): "VB"}},
        },
        "architectures": architecture_params(with_param_count=with_param_count),
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def save_checkpoint(model: BeatNet, path: str | Path, **meta: Any) -> None:
    """Lưu checkpoint kèm version/arch/config để khôi phục đúng kiến trúc."""
    payload = {
        "format": 1,
        "version": getattr(model, "version", "v0"),
        "arch": getattr(model, "arch", "paper"),
        "config": getattr(model, "config", {}),
        "state_dict": model.state_dict(),
        "meta": meta,
    }
    torch.save(payload, str(path))


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> BeatNet:
    """Tải checkpoint BeatCNN (hỗ trợ cả format cũ chỉ có state_dict thô)."""
    obj = torch.load(str(path), map_location=map_location, weights_only=True)
    if "state_dict" not in obj:
        model = ECGBeatCNN()
        try:
            model.load_state_dict(obj)
        except RuntimeError as exc:
            raise ValueError(
                "checkpoint chỉ có state_dict thô nên không biết arch; "
                "hãy lưu lại bằng save_checkpoint(model, path)"
            ) from exc
        return model

    meta = obj.get("meta", {}) or {}
    version = obj.get("version") or meta.get("arch_version")
    arch = obj.get("arch", "paper")
    spec = resolve_spec(version or arch)

    cfg = dict(obj.get("config", {}) or {})
    if spec.version == "v1":
        # class v1 luôn bật BatchNorm, không nhận kwargs batch_norm.
        cfg.pop("batch_norm", None)

    model = build_model(spec.version, **cfg)
    model.load_state_dict(obj["state_dict"])
    return model
