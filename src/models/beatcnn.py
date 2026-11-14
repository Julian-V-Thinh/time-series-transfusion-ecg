import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Tuple


"""
Binary CNN: 5x Conv1D + ReLU + MaxPool -> Fully-Connected -> Dropout > Softmax
"""
class ConvBlock(nn.Module):
    """Conv1D + BatchNorm + ReLU + MaxPool (one stage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, pool: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BeatCNN(nn.Module):
    """
    Input:  x ∈ [B, 1, 512]   (batch, channel, time)
    Output: logits ∈ [B, 2]   (NVB=0, VB=1)

    """

    def __init__(
        self,
        conv_channels: Tuple[int, ...] = (32, 64, 128, 128, 64),
        kernel_sizes:  Tuple[int, ...] = (5,  5,  3,   3,   3),
        pool_size: int = 2,
        fc_hidden: int = 128,
        n_classes: int = 2,
        dropout:   float = 0.5,
        input_length: int = 512,
    ):
        super().__init__()
        assert len(conv_channels) == len(kernel_sizes) == 5

        # Build 5 conv blocks
        channels = [1] + list(conv_channels)
        self.conv_layers = nn.ModuleList([
            ConvBlock(channels[i], channels[i + 1], kernel_sizes[i], pool_size)
            for i in range(5)
        ])

        # Compute flattened size after 5× MaxPool(2) on input 512
        # 512 → 256 → 128 → 64 → 32 → 16
        conv_out_len = input_length // (pool_size ** 5)
        flat_size = conv_channels[-1] * conv_out_len  # 64 * 16 = 1024

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes),
            # NOTE: No Softmax here — use CrossEntropyLoss (handles it internally)
            # Use Softmax only at inference: P(VB) = softmax(logits)[1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 1, 512] → logits: [B, 2]"""
        for layer in self.conv_layers:
            x = layer(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns P(VB) per sample. Shape: [B]"""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)[:, 1]  # P(class=VB)

def build_cnn(cfg=None) -> BeatCNN:
    if cfg is None:
        return BeatCNN()
    return BeatCNN(
        conv_channels=cfg.conv_channels,
        kernel_sizes=cfg.kernel_sizes,
        pool_size=cfg.pool_size,
        fc_hidden=cfg.fc_hidden,
        n_classes=cfg.n_classes,
        dropout=cfg.dropout,
        input_length=cfg.input_length,
    )


"""Bộ phân loại nhị phân VB / NVB cho adaptive windowing (Niroshana et al., Sci. Rep. 13:11039, 2023).

HỢP ĐỒNG ĐẦU RA (windowing.py / train.py / scorer.py phụ thuộc vào đây, không được đổi):
    input : (B, 1, 512) float32, đã căn giữa + min-max [0, 1]   (cũng nhận (B, 512) hoặc (512,))
    output: (B, 2) LOGITS;  chỉ số 0 = NVB (non-valid beat),  chỉ số 1 = VB (valid beat)
    P(B)  = softmax(logits)[:, 1]  -> dùng `predict_proba`

Ba kiến trúc (chọn bằng `build_model(arch)`):
  "paper"     5 x [Conv -> ReLU -> MaxPool2] -> Flatten -> Dropout -> FC(2)          (đúng mô tả trong bài)
  "paper_bn"  như trên + BatchNorm sau mỗi conv                                       (biến thể ổn định hơn)
  "resnet"    1D ResNet pre-activation (BN-ReLU-Dropout-Conv) + SE + kênh vị trí      (đề xuất cải tiến)

Các lựa chọn thiết kế dựa trên tài liệu (bài báo không nêu kiến trúc cụ thể):
  * Kernel đầu lớn (≈ độ rộng QRS ở 360 Hz) và Flatten giữ thông tin VỊ TRÍ  -> Silva et al. 2020 (Sci. Rep.),
    cùng bài toán "cửa sổ có căn tâm nhịp hay không". Nhãn VB phụ thuộc việc nhịp nằm ở giữa, nên KHÔNG dùng
    global-average-pooling thuần (làm mất vị trí).
  * Khối residual pre-activation, skip = MaxPool + conv1x1, He init, dropout giữa hai conv
    -> Hannun/Rajpurkar 2017, Ribeiro et al. 2020.
  * Trường tiếp nhận của "resnet" = 759 > 512 mẫu: mỗi đặc trưng cuối thấy toàn bộ cửa sổ.
  * SE (squeeze-and-excitation) chỉ gating theo kênh nên không làm mất thông tin vị trí.
  * Kênh toạ độ (ramp -1..1) cho conv biết vị trí tuyệt đối, hỗ trợ phán đoán "nhịp có ở giữa không".
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import M

INPUT_LEN = M          # 512
NUM_CLASSES = 2
NVB, VB = 0, 1


# --------------------------------------------------------------------------------------
# Lớp cơ sở: kiểm tra hợp đồng vào/ra, kênh toạ độ, predict_proba
# --------------------------------------------------------------------------------------
class _BeatNet(nn.Module):
    arch: str = "base"

    def __init__(self, coord: bool):
        super().__init__()
        self.coord = coord
        self.in_ch = 2 if coord else 1
        self.register_buffer("_ramp", torch.linspace(-1.0, 1.0, INPUT_LEN).view(1, 1, INPUT_LEN), persistent=False)
        self.config: Dict = {}

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x[None, None]
        elif x.dim() == 2:
            x = x[:, None]
        if x.dim() != 3 or x.shape[1] != 1 or x.shape[2] != INPUT_LEN:
            raise ValueError(f"expected input (B, 1, {INPUT_LEN}), got {tuple(x.shape)}")
        x = x.float()
        if self.coord:
            x = torch.cat([x, self._ramp.to(x.dtype).expand(x.shape[0], -1, -1)], dim=1)
        return x

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """P(B) = P(valid beat) cho từng mẫu, shape (B,)."""
        was_training = self.training
        self.eval()
        p = F.softmax(self(x), dim=1)[:, VB]
        self.train(was_training)
        return p

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _init_weights(m: nn.Module):
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------------------
# (1) CNN đúng theo bài: 5 x (Conv-ReLU-MaxPool) -> FC -> Dropout -> Softmax
# --------------------------------------------------------------------------------------
class ECGBeatCNN(_BeatNet):
    arch = "paper"

    def __init__(self, channels: Sequence[int] = (16, 32, 64, 128, 128),
                 kernels: Sequence[int] = (49, 25, 15, 9, 9),
                 dropout: float = 0.5, batch_norm: bool = False, coord: bool = False):
        super().__init__(coord)
        channels, kernels = tuple(channels), tuple(kernels)
        assert len(channels) == len(kernels) == 5, "bài báo: đúng 5 lớp conv"
        assert all(k % 2 == 1 for k in kernels), "kernel lẻ để padding 'same' giữ đúng độ dài"
        assert INPUT_LEN % (2 ** len(channels)) == 0
        self.arch = "paper_bn" if batch_norm else "paper"
        self.config = dict(channels=list(channels), kernels=list(kernels), dropout=dropout,
                           batch_norm=batch_norm, coord=coord)
        layers, cin = [], self.in_ch
        for c, k in zip(channels, kernels):
            layers.append(nn.Conv1d(cin, c, k, padding=k // 2, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm1d(c))
            layers += [nn.ReLU(inplace=True), nn.MaxPool1d(2)]
            cin = c
        self.features = nn.Sequential(*layers)
        t = INPUT_LEN // 2 ** len(channels)                       # 16
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin * t, NUM_CLASSES))
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self._prepare(x)))


# --------------------------------------------------------------------------------------
# (2) 1D ResNet pre-activation + SE + kênh vị trí
# --------------------------------------------------------------------------------------
class _SE(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, max(c // r, 4)), nn.Linear(max(c // r, 4), c)

    def forward(self, x):
        s = x.mean(dim=2)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(2)


class _PreActRes(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int, drop: float, se: bool):
        super().__init__()
        self.bn1, self.bn2 = nn.BatchNorm1d(cin), nn.BatchNorm1d(cout)
        self.conv1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.conv2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.drop = nn.Dropout(drop)
        self.se = _SE(cout) if se else nn.Identity()
        skip = [nn.MaxPool1d(stride)] if stride > 1 else []
        if cin != cout:
            skip.append(nn.Conv1d(cin, cout, 1, bias=False))
        self.skip = nn.Sequential(*skip)

    def forward(self, x):
        y = self.conv1(F.relu(self.bn1(x)))
        y = self.conv2(self.drop(F.relu(self.bn2(y))))
        return self.se(y) + self.skip(x)


class ECGBeatResNet(_BeatNet):
    arch = "resnet"

    def __init__(self, channels: Sequence[int] = (32, 48, 64, 96, 128), stem_kernel: int = 15,
                 kernel: int = 9, block_dropout: float = 0.1, head_dropout: float = 0.5,
                 se: bool = True, coord: bool = True):
        super().__init__(coord)
        channels = tuple(channels)
        assert stem_kernel % 2 == 1 and kernel % 2 == 1
        assert INPUT_LEN % (2 ** len(channels)) == 0
        self.config = dict(channels=list(channels), stem_kernel=stem_kernel, kernel=kernel,
                           block_dropout=block_dropout, head_dropout=head_dropout, se=se, coord=coord)
        c0 = channels[0]
        self.stem = nn.Sequential(nn.Conv1d(self.in_ch, c0, stem_kernel, padding=stem_kernel // 2, bias=False),
                                  nn.BatchNorm1d(c0), nn.ReLU(inplace=True))
        blocks, cin = [], c0
        for c in channels:                                       # mỗi stage: stride 2 -> 512 / 2^5 = 16
            blocks.append(_PreActRes(cin, c, kernel, 2, block_dropout, se))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.post = nn.Sequential(nn.BatchNorm1d(cin), nn.ReLU(inplace=True))
        t = INPUT_LEN // 2 ** len(channels)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(head_dropout), nn.Linear(cin * t, NUM_CLASSES))
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.post(self.blocks(self.stem(self._prepare(x)))))


# --------------------------------------------------------------------------------------
# Factory + checkpoint (checkpoint mang theo arch/config để scorer dựng lại đúng model)
# --------------------------------------------------------------------------------------
def build_model(arch: str = "paper", **overrides) -> _BeatNet:
    if arch == "paper":
        return ECGBeatCNN(batch_norm=False, **overrides)
    if arch == "paper_bn":
        return ECGBeatCNN(batch_norm=True, **overrides)
    if arch == "resnet":
        return ECGBeatResNet(**overrides)
    raise ValueError(f"unknown arch '{arch}' (paper | paper_bn | resnet)")


def save_checkpoint(model: _BeatNet, path: str, **meta):
    torch.save({"format": 1, "arch": model.arch, "config": model.config,
                "state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str, map_location="cpu") -> _BeatNet:
    obj = torch.load(path, map_location=map_location, weights_only=True)
    if "state_dict" not in obj:                                   # checkpoint cũ: chỉ có state_dict
        model = ECGBeatCNN()
        model.load_state_dict(obj)
        return model
    model = build_model(obj["arch"], **obj["config"] if obj["arch"] == "resnet" else _paper_cfg(obj["config"]))
    model.load_state_dict(obj["state_dict"])
    return model


def _paper_cfg(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "batch_norm"}     # batch_norm do arch quyết định
