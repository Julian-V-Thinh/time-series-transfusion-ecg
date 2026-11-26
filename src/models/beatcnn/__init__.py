"""BeatCNN model registry with one file per architecture version.

    v0_paper.py     : original paper by Niroshana et al., Sci. Rep. 13:11039, 2023
    v1_paper_bn.py  : paper architecture plus BatchNorm
    v2_resnet.py    : pre-activation ResNet with SE and positional channel

The public API (``build_model``, ``build_beatcnn``, ``save_checkpoint``,
``load_checkpoint``, ...) is kept unchanged from the legacy ``beatcnn.py``
module so existing pipelines do not need to be updated. Per-version parameters
live in ``configs/model.py`` (``arch_specs()``); call
``save_architecture_params(path)`` during training to record a JSON snapshot
for cross-architecture comparisons.

Note (Vietnamese): Giữ nguyên API công khai để không phải sửa pipeline; tham số
nằm trong factory arch_specs().
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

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
    "build_beatcnn",
    "save_checkpoint",
    "load_checkpoint",
]

_MODEL_CLASSES = {
    "v0": ECGBeatCNN,
    "v1": ECGBeatCNNBatchNorm,
    "v2": ECGBeatResNet,
}


def build_model(arch: str | ArchSpec | BeatCNNConfig = "paper", **overrides: Any) -> BeatNet:
    """Build a BeatCNN from a version name, arch spec, or configuration.

    Accepted names are ``v0``/``v0_paper``/``paper``/``niroshana``,
    ``v1``/``v1_paper_bn``/``paper_bn``, and ``v2``/``v2_resnet``/``resnet``.

    Args:
        arch: Architecture name, :class:`ArchSpec`, or :class:`BeatCNNConfig`.
        **overrides: Field values that override the resolved configuration.

    Returns:
        The constructed model in its default (untrained) state.
    """
    if isinstance(arch, BeatCNNConfig):
        overrides = {**arch.to_dict(), **overrides}
    # The registry decides the arch, so drop it to avoid duplicate kwargs in from_arch.
    overrides.pop("arch", None)
    spec = resolve_spec(arch)
    cfg = BeatCNNConfig.from_arch(spec.arch, **overrides)
    return _MODEL_CLASSES[spec.version](**cfg.model_kwargs())


def build_beatcnn(mcfg: Mapping[str, Any]) -> BeatNet:
    """Build a model from a plain ``configs/beatcnn.yaml``-style mapping.

    Args:
        mcfg: Mapping containing an ``arch`` alias and optional model kwargs.

    Returns:
        The constructed model, using :func:`build_model` as the single source
        of architecture resolution.
    """
    values = dict(mcfg or {})
    arch = values.pop("arch", "paper")
    return build_model(arch, **values)


def architecture_params(with_param_count: bool = True) -> dict[str, Any]:
    """Collect hyperparameters and parameter counts for every variant.

    Args:
        with_param_count: Whether to instantiate each model and add its
            parameter count under the ``n_params`` key.

    Returns:
        Mapping from version name to an architecture-parameters dictionary.
    """
    result = arch_specs_to_dict()
    if with_param_count:
        for version, spec in result.items():
            spec["n_params"] = build_model(version).n_params()
    return result


def save_architecture_params(path: str | Path, with_param_count: bool = True) -> Path:
    """Write an architecture snapshot to JSON for run-to-run comparison.

    Args:
        path: Destination file path.
        with_param_count: Whether to include instantiated parameter counts.

    Returns:
        The resolved path of the file that was written.
    """
    payload = {
        "schema": 1,
        "io_contract": {
            "input": {"shape": [1, INPUT_LEN], "dtype": "float32",
                      "note": "centred and min-max scaled to [0, 1]"},
            "output": {"shape": [1, NUM_CLASSES], "labels": {str(NVB): "NVB", str(VB): "VB"}},
        },
        "architectures": architecture_params(with_param_count=with_param_count),
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def save_checkpoint(model: BeatNet, path: str | Path, **meta: Any) -> None:
    """Save a checkpoint with version, arch, and config metadata.

    Args:
        model: Model whose state dict is stored.
        path: Destination file path.
        **meta: Extra metadata stored under the ``meta`` key.
    """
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
    """Load a checkpoint, including legacy files with a raw state dict only.

    Args:
        path: Checkpoint file path.
        map_location: Device mapping passed to :func:`torch.load`.

    Returns:
        The reconstructed model with checkpoint weights loaded.

    Raises:
        ValueError: If a raw state dict does not identify its architecture.

    Note (Vietnamese): Checkpoint cũ chỉ có state_dict thì mặc định dùng v0.
    """
    obj = torch.load(str(path), map_location=map_location, weights_only=True)
    if "state_dict" not in obj:
        model = ECGBeatCNN()
        try:
            model.load_state_dict(obj)
        except RuntimeError as exc:
            raise ValueError(
                "checkpoint contains only a raw state_dict, so its architecture "
                "is unknown; re-save it with save_checkpoint(model, path)"
            ) from exc
        return model

    meta = obj.get("meta", {}) or {}
    version = obj.get("version") or meta.get("arch_version")
    arch = obj.get("arch", "paper")
    spec = resolve_spec(version or arch)

    cfg = dict(obj.get("config", {}) or {})
    if spec.version == "v1":
        # The v1 class always enables BatchNorm and does not accept a batch_norm kwarg.
        cfg.pop("batch_norm", None)

    model = build_model(spec.version, **cfg)
    model.load_state_dict(obj["state_dict"])
    return model
