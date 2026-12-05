# from __future__ import annotations
#
# from dataclasses import asdict, dataclass, field
# import json
# from pathlib import Path
# from typing import Any, Dict, Optional, Sequence, Tuple
#
# import torch
# from torch import nn
# import torch.nn.functional as F
#
# from configs import load_yaml
#
#
#
# INPUT_LEN = 512
# NUM_CLASSES = 2
# NVB, VB = 0, 1
#
# __all__ = [
#     "INPUT_LEN",
#     "NUM_CLASSES",
#     "NVB",
#     "VB",
#     "BeatCNNConfig",
#     "BeatNet",
#     "_BeatNet",
#     "_init_weights",
#     "ECGBeatCNN",
#     "ECGBeatCNNBatchNorm",
#     "ECGBeatResNet",
#     "_SE",
#     "_PreActRes",
#     "build_model",
# ]
#
#
#
# @dataclass
# class BeatCNNConfig:
#     """Hyperparameters for one BeatCNN variant parsed from ``configs/beatcnn.yaml``."""
#
#     version: str
#     arch: str  # paper | paper_bn | resnet
#     channels: Tuple[int, ...]
#     coord: bool
#
#     # Paper / Paper+BN fields
#     kernels: Optional[Tuple[int, ...]] = None
#     dropout: Optional[float] = None
#     batch_norm: bool = False
#
#     # ResNet-specific fields
#     stem_kernel: Optional[int] = None
#     kernel: Optional[int] = None
#     block_dropout: Optional[float] = None
#     head_dropout: Optional[float] = None
#     se: Optional[bool] = None
#
#     # Metadata
#     name: str = ""
#     reference: str = ""
#     notes: str = ""
#     extra: Dict[str, Any] = field(default_factory=dict)
#
#     @classmethod
#     def from_yaml(
#         cls,
#         yaml_path: str | Path = "configs/beatcnn.yaml",
#         arch: str | None = None,
#         **overrides: Any,
#     ) -> "BeatCNNConfig":
#         """Load a variant's configuration from ``configs/beatcnn.yaml``.
#
#         Args:
#             yaml_path: Path to the BeatCNN YAML file.
#             arch: Version key (``v0``, ``v1``, ``v2``) or arch name (``paper``,
#                 ``paper_bn``, ``resnet``). Defaults to ``active_arch`` in YAML.
#             **overrides: Runtime hyperparameter overrides from CLI/training script.
#         """
#         raw = load_yaml(yaml_path)
#         architectures = raw.get("architectures")
#         if not isinstance(architectures, dict) or not architectures:
#             raise ValueError(f"'architectures' mapping is missing or empty in {yaml_path}")
#
#         target_key = (arch or raw.get("active_arch") or "").strip().lower()
#         if not target_key:
#             raise ValueError(
#                 f"Specify 'arch' argument or set 'active_arch' in {yaml_path}"
#             )
#
#         # Match either by version key (v0, v1, v2) or by arch field (paper, paper_bn, resnet)
#         selected_version: str | None = None
#         selected_spec: Dict[str, Any] | None = None
#         for ver_key, spec in architectures.items():
#             if not isinstance(spec, dict):
#                 continue
#             spec_arch = str(spec.get("arch", "")).strip().lower()
#             if target_key in {ver_key.strip().lower(), spec_arch}:
#                 selected_version = ver_key.strip()
#                 selected_spec = spec
#                 break
#
#         if selected_spec is None or selected_version is None:
#             available = [
#                 f"{k} ({v.get('arch')})"
#                 for k, v in architectures.items()
#                 if isinstance(v, dict)
#             ]
#             raise ValueError(
#                 f"Unknown BeatCNN variant '{target_key}' in {yaml_path}. "
#                 f"Available: {', '.join(available)}"
#             )
#
#         arch_name = str(selected_spec.get("arch", "")).strip().lower()
#         params = dict(selected_spec.get("params") or {})
#         params.update({k: v for k, v in overrides.items() if v is not None})
#
#         if "channels" not in params or "coord" not in params:
#             raise ValueError(
#                 f"'params.channels' and 'params.coord' are required for '{selected_version}'"
#             )
#
#         channels = tuple(int(c) for c in params["channels"])
#         coord = bool(params["coord"])
#
#         if arch_name in {"paper", "paper_bn"}:
#             missing = [k for k in ("kernels", "dropout") if k not in params]
#             if missing:
#                 raise ValueError(
#                     f"Missing required params for '{selected_version}' ({arch_name}): {missing}"
#                 )
#             return cls(
#                 version=selected_version,
#                 arch=arch_name,
#                 channels=channels,
#                 kernels=tuple(int(k) for k in params["kernels"]),
#                 dropout=float(params["dropout"]),
#                 batch_norm=bool(params.get("batch_norm", arch_name == "paper_bn")),
#                 coord=coord,
#                 name=str(selected_spec.get("name", "")),
#                 reference=str(selected_spec.get("reference", "")),
#                 notes=str(selected_spec.get("notes", "")),
#             )
#
#         if arch_name == "resnet":
#             required = ("stem_kernel", "kernel", "block_dropout", "head_dropout", "se")
#             missing = [k for k in required if k not in params]
#             if missing:
#                 raise ValueError(
#                     f"Missing required params for '{selected_version}' (resnet): {missing}"
#                 )
#             return cls(
#                 version=selected_version,
#                 arch=arch_name,
#                 channels=channels,
#                 stem_kernel=int(params["stem_kernel"]),
#                 kernel=int(params["kernel"]),
#                 block_dropout=float(params["block_dropout"]),
#                 head_dropout=float(params["head_dropout"]),
#                 se=bool(params["se"]),
#                 coord=coord,
#                 name=str(selected_spec.get("name", "")),
#                 reference=str(selected_spec.get("reference", "")),
#                 notes=str(selected_spec.get("notes", "")),
#             )
#
#         raise ValueError(f"Unsupported arch '{arch_name}' in {yaml_path}")
#
#     @classmethod
#     def from_dict(cls, data: Dict[str, Any]) -> "BeatCNNConfig":
#         """Reconstruct a BeatCNNConfig from a checkpoint dictionary."""
#         d = dict(data)
#         if d.get("channels") is not None:
#             d["channels"] = tuple(int(c) for c in d["channels"])
#         if d.get("kernels") is not None:
#             d["kernels"] = tuple(int(k) for k in d["kernels"])
#         known_fields = set(cls.__dataclass_fields__.keys())
#         filtered = {k: v for k, v in d.items() if k in known_fields}
#         return cls(**filtered)
#
#     def to_dict(self) -> Dict[str, Any]:
#         """Serialize configuration to a JSON/checkpoint-friendly dictionary."""
#         out = asdict(self)
#         out["channels"] = list(self.channels)
#         if self.kernels is not None:
#             out["kernels"] = list(self.kernels)
#         return out
#
#     def model_kwargs(self) -> Dict[str, Any]:
#         """Return constructor keyword arguments for the target model class."""
#         if self.arch == "paper":
#             return {
#                 "channels": self.channels,
#                 "kernels": self.kernels,
#                 "dropout": self.dropout,
#                 "batch_norm": self.batch_norm,
#                 "coord": self.coord,
#             }
#         if self.arch == "paper_bn":
#             return {
#                 "channels": self.channels,
#                 "kernels": self.kernels,
#                 "dropout": self.dropout,
#                 "coord": self.coord,
#             }
#         if self.arch == "resnet":
#             return {
#                 "channels": self.channels,
#                 "stem_kernel": self.stem_kernel,
#                 "kernel": self.kernel,
#                 "block_dropout": self.block_dropout,
#                 "head_dropout": self.head_dropout,
#                 "se": self.se,
#                 "coord": self.coord,
#             }
#         raise ValueError(f"Unknown arch '{self.arch}'")
#
#
# # =====================================================================
# # 2. Base Contract & Weight Initialization
# # =====================================================================
#
#
# def _init_weights(m: nn.Module) -> None:
#     """Initialise Conv1d and Linear layers with Kaiming normal weights."""
#     if isinstance(m, (nn.Conv1d, nn.Linear)):
#         nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
#         if m.bias is not None:
#             nn.init.zeros_(m.bias)
#
#
# class BeatNet(nn.Module):
#     """Base class that normalises inputs and defines the BeatCNN I/O contract."""
#
#     arch: str = "base"
#     version: str = "base"
#
#     def __init__(self, coord: bool):
#         super().__init__()
#         self.coord = bool(coord)
#         self.in_ch = 2 if self.coord else 1
#         self.register_buffer(
#             "_ramp",
#             torch.linspace(-1.0, 1.0, INPUT_LEN).view(1, 1, INPUT_LEN),
#             persistent=False,
#         )
#         self.config: dict[str, Any] = {}
#
#     def _prepare(self, x: torch.Tensor) -> torch.Tensor:
#         if x.dim() == 1:
#             x = x.unsqueeze(0).unsqueeze(0)
#         elif x.dim() == 2:
#             x = x.unsqueeze(1)
#         if x.dim() != 3 or x.shape[1] != 1 or x.shape[2] != INPUT_LEN:
#             raise ValueError(
#                 f"expected input (B, 1, {INPUT_LEN}), got {tuple(x.shape)}"
#             )
#         x = x.float()
#         if self.coord:
#             ramp = self._ramp.to(dtype=x.dtype, device=x.device).expand(
#                 x.shape[0], -1, -1
#             )
#             x = torch.cat([x, ramp], dim=1)
#         return x
#
#     @torch.no_grad()
#     def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
#         """Return P(VB) probability after Softmax for valid-beat filtering."""
#         was_training = self.training
#         self.eval()
#         p = F.softmax(self(x), dim=1)[:, VB]
#         self.train(was_training)
#         return p
#
#     def n_params(self) -> int:
#         return sum(p.numel() for p in self.parameters())
#
#     def describe(self) -> dict[str, Any]:
#         return {
#             "version": getattr(self, "version", "base"),
#             "arch": getattr(self, "arch", "base"),
#             "params": dict(self.config),
#             "n_params": self.n_params(),
#         }
#
#
# _BeatNet = BeatNet
#
#
# # =====================================================================
# # 3. Model Architectures (v0, v1, v2)
# # =====================================================================
#
#
# class ECGBeatCNN(BeatNet):
#     """v0: Five-layer conv/pool CNN from Niroshana et al., Sci. Rep. 13:11039, 2023."""
#
#     arch = "paper"
#     version = "v0"
#
#     def __init__(
#         self,
#         channels: Sequence[int],
#         kernels: Sequence[int],
#         dropout: float,
#         batch_norm: bool,
#         coord: bool,
#     ):
#         super().__init__(coord=coord)
#         channels = tuple(int(c) for c in channels)
#         kernels = tuple(int(k) for k in kernels)
#         if len(channels) != len(kernels) or len(channels) != 5:
#             raise ValueError("the paper uses exactly five conv/pool layers")
#         if any(k % 2 == 0 for k in kernels):
#             raise ValueError("kernels must be odd so 'same' padding preserves the length")
#         if INPUT_LEN % (2 ** len(channels)) != 0:
#             raise ValueError("INPUT_LEN must be divisible by 2 ** (number of pooling layers)")
#
#         self.arch = "paper_bn" if batch_norm else "paper"
#         self.version = "v1" if batch_norm else "v0"
#         self.config = {
#             "version": self.version,
#             "arch": self.arch,
#             "channels": list(channels),
#             "kernels": list(kernels),
#             "dropout": float(dropout),
#             "batch_norm": bool(batch_norm),
#             "coord": bool(coord),
#         }
#
#         layers: list[nn.Module] = []
#         cin = self.in_ch
#         for c, k in zip(channels, kernels):
#             layers.append(nn.Conv1d(cin, c, k, padding=k // 2, bias=not batch_norm))
#             if batch_norm:
#                 layers.append(nn.BatchNorm1d(c))
#             layers.extend([nn.ReLU(inplace=True), nn.MaxPool1d(2)])
#             cin = c
#         self.features = nn.Sequential(*layers)
#
#         t = INPUT_LEN // (2 ** len(channels))
#         self.head = nn.Sequential(
#             nn.Flatten(),
#             nn.Dropout(float(dropout)),
#             nn.Linear(cin * t, NUM_CLASSES),
#         )
#         self.apply(_init_weights)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.head(self.features(self._prepare(x)))
#
#
# class ECGBeatCNNBatchNorm(ECGBeatCNN):
#     """v1: Paper architecture with BatchNorm1d after every convolution."""
#
#     arch = "paper_bn"
#     version = "v1"
#
#     def __init__(
#         self,
#         channels: Sequence[int],
#         kernels: Sequence[int],
#         dropout: float,
#         coord: bool,
#     ):
#         super().__init__(
#             channels=channels,
#             kernels=kernels,
#             dropout=dropout,
#             batch_norm=True,
#             coord=coord,
#         )
#         self.arch = "paper_bn"
#         self.version = "v1"
#
#
# class _SE(nn.Module):
#     """Squeeze-and-excitation block."""
#
#     def __init__(self, c: int, r: int = 8):
#         super().__init__()
#         mid = max(c // r, 4)
#         self.fc1 = nn.Linear(c, mid)
#         self.fc2 = nn.Linear(mid, c)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         s = x.mean(dim=2)
#         s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
#         return x * s.unsqueeze(2)
#
#
# class _PreActRes(nn.Module):
#     """Pre-activation 1D residual block with optional squeeze-excitation."""
#
#     def __init__(
#         self, cin: int, cout: int, k: int, stride: int, drop: float, se: bool
#     ):
#         super().__init__()
#         self.bn1 = nn.BatchNorm1d(cin)
#         self.bn2 = nn.BatchNorm1d(cout)
#         self.conv1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
#         self.conv2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
#         self.drop = nn.Dropout(float(drop))
#         self.se = _SE(cout) if se else nn.Identity()
#
#         skip: list[nn.Module] = []
#         if stride > 1:
#             skip.append(nn.MaxPool1d(stride))
#         if cin != cout:
#             skip.append(nn.Conv1d(cin, cout, 1, bias=False))
#         self.skip = nn.Sequential(*skip) if skip else nn.Identity()
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         y = self.conv1(F.relu(self.bn1(x)))
#         y = self.conv2(self.drop(F.relu(self.bn2(y))))
#         return self.se(y) + self.skip(x)
#
#
# class ECGBeatResNet(BeatNet):
#     """v2: Pre-activation 1D ResNet with SE blocks and a positional channel."""
#
#     arch = "resnet"
#     version = "v2"
#
#     def __init__(
#         self,
#         channels: Sequence[int],
#         stem_kernel: int,
#         kernel: int,
#         block_dropout: float,
#         head_dropout: float,
#         se: bool,
#         coord: bool,
#     ):
#         super().__init__(coord=coord)
#         channels = tuple(int(c) for c in channels)
#         if stem_kernel % 2 == 0 or kernel % 2 == 0:
#             raise ValueError("stem_kernel and kernel must be odd")
#         if INPUT_LEN % (2 ** len(channels)) != 0:
#             raise ValueError("INPUT_LEN must be divisible by 2 ** (number of stages)")
#
#         self.config = {
#             "version": self.version,
#             "arch": self.arch,
#             "channels": list(channels),
#             "stem_kernel": int(stem_kernel),
#             "kernel": int(kernel),
#             "block_dropout": float(block_dropout),
#             "head_dropout": float(head_dropout),
#             "se": bool(se),
#             "coord": bool(coord),
#         }
#
#         c0 = channels[0]
#         self.stem = nn.Sequential(
#             nn.Conv1d(self.in_ch, c0, stem_kernel, padding=stem_kernel // 2, bias=False),
#             nn.BatchNorm1d(c0),
#             nn.ReLU(inplace=True),
#         )
#
#         blocks: list[nn.Module] = []
#         cin = c0
#         for c in channels:
#             blocks.append(_PreActRes(cin, c, kernel, 2, block_dropout, se))
#             cin = c
#         self.blocks = nn.Sequential(*blocks)
#         self.post = nn.Sequential(nn.BatchNorm1d(cin), nn.ReLU(inplace=True))
#
#         t = INPUT_LEN // (2 ** len(channels))
#         self.head = nn.Sequential(
#             nn.Flatten(),
#             nn.Dropout(float(head_dropout)),
#             nn.Linear(cin * t, NUM_CLASSES),
#         )
#         self.apply(_init_weights)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.head(self.post(self.blocks(self.stem(self._prepare(x)))))
#
#
# # =====================================================================
# # 4. Builder & Checkpoint Management
# # =====================================================================
#
# _MODEL_CLASSES: dict[str, type[BeatNet]] = {
#     "paper": ECGBeatCNN,
#     "paper_bn": ECGBeatCNNBatchNorm,
#     "resnet": ECGBeatResNet,
# }
#
#
# def build_model(
#     config: BeatCNNConfig | str | Path = "configs/beatcnn.yaml",
#     arch: str | None = None,
#     **overrides: Any,
# ) -> BeatNet:
#     """Build a BeatCNN instance from ``configs/beatcnn.yaml`` or a ``BeatCNNConfig``.
#
#     Args:
#         config: Path to ``configs/beatcnn.yaml`` or an already-loaded ``BeatCNNConfig``.
#         arch: Optional variant selector (``v0``, ``v1``, ``v2``, ``paper``,
#             ``paper_bn``, ``resnet``) when ``config`` is a YAML path.
#         **overrides: Runtime hyperparameter overrides passed at training time.
#     """
#     if isinstance(config, (str, Path)):
#         cfg = BeatCNNConfig.from_yaml(config, arch=arch, **overrides)
#     elif isinstance(config, BeatCNNConfig):
#         if overrides:
#             merged = {**config.to_dict(), **{k: v for k, v in overrides.items() if v is not None}}
#             cfg = BeatCNNConfig.from_dict(merged)
#         else:
#             cfg = config
#     else:
#         raise TypeError(
#             f"config must be a BeatCNNConfig or YAML path, got {type(config).__name__}"
#         )
#
#     if cfg.arch not in _MODEL_CLASSES:
#         raise ValueError(
#             f"Unsupported arch '{cfg.arch}'. Expected one of: {list(_MODEL_CLASSES)}"
#         )
#
#     model = _MODEL_CLASSES[cfg.arch](**cfg.model_kwargs())
#     model.version = cfg.version
#     model.arch = cfg.arch
#     return model
#
#
