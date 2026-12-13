"""
Masked 1D-ResNet for Variable-Length ECG Classification, Representation
Extraction (FED/FITD, alpha-precision, beta-recall, Coverage, MMD),
Post-hoc Discriminative Scoring (LDS), and Embedding Retrieval.

Key engineering invariant:
  Every convolution, normalization, and global pooling layer explicitly masks
  padded timesteps (`padding_mask == True`) to 0.0 so arbitrary padded values
  have strictly 0.0 effect on valid representations and gradients across both
  Adaptive RR (L in [144, 540]) and Fixed-512 beats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bucket_dataset import (
    DEFAULT_BUCKET_BOUNDARIES,
    ECGBeatDataset,
    GlobalBucketBatchSampler,
    collate_variable_ecg,
)


@dataclass
class MaskedResNetConfig:
    in_channels: int = 1
    base_channels: int = 64
    embed_dim: int = 256  # Concatenated Masked Avg + Max Pool => 2 * (base_channels * 2)
    dropout: float = 0.2
    num_classes: int = 1  # Binary logit (Abnormal vs Normal)


class MaskedBatchNorm1d(nn.Module):
    """BatchNorm1d computing batch statistics strictly over valid (non-padded) timesteps."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
            valid_mask: (B, 1, L) float32 tensor with 1.0 on valid positions, 0.0 on pad.
        """
        x = x * valid_mask
        if self.training:
            denom = valid_mask.sum(dim=(0, 2)).clamp_min(1.0)  # (1,)
            mean = x.sum(dim=(0, 2)) / denom  # (C,)
            diff = (x - mean.view(1, -1, 1)) * valid_mask
            var = (diff * diff).sum(dim=(0, 2)) / denom
            with torch.no_grad():
                self.running_mean.mul_(1.0 - self.momentum).add_(mean, alpha=self.momentum)
                # Bessel-like unbiased guard when denom > 1
                unbiased_factor = denom / (denom - 1.0).clamp_min(1.0)
                self.running_var.mul_(1.0 - self.momentum).add_(
                    var * unbiased_factor, alpha=self.momentum
                )
        else:
            mean = self.running_mean
            var = self.running_var

        x_hat = (x - mean.view(1, -1, 1)) / torch.sqrt(var.view(1, -1, 1) + self.eps)
        out = x_hat * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)
        return out * valid_mask


class MaskedResBlock1D(nn.Module):
    """Residual 1D convolutional block with strict zero-masking on padded positions."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = MaskedBatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn2 = MaskedBatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.shortcut_bn = MaskedBatchNorm1d(out_ch) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = x * valid_mask
        h = self.conv1(x)
        h = self.bn1(h, valid_mask)
        h = F.gelu(h) * valid_mask
        h = self.drop(h) * valid_mask

        h = self.conv2(h)
        h = self.bn2(h, valid_mask)

        res = self.shortcut(x)
        if self.shortcut_bn is not None:
            res = self.shortcut_bn(res, valid_mask)
        out = F.gelu(h + res) * valid_mask
        return out


class MaskedResNet1D(nn.Module):
    """
    Variable-length 1D-ResNet using dilated multi-scale residual blocks (no strided
    downsampling distortion across variable beat lengths) + Masked Global Avg & Max Pool.
    Produces 256-D embeddings (for FED/FITD, MMD, alpha-precision, beta-recall,
    Coverage, and Retrieval) and binary classification logits (TRTR/TRTS/TSTR/LDS).
    """

    def __init__(self, config: Optional[MaskedResNetConfig] = None) -> None:
        super().__init__()
        self.config = config or MaskedResNetConfig()
        c = self.config.base_channels

        self.stem_conv = nn.Conv1d(self.config.in_channels, c, kernel_size=9, padding=4, bias=False)
        self.stem_bn = MaskedBatchNorm1d(c)

        # Multi-scale receptive field covering P-QRS-T complexes (~40-150 samples at 360 Hz)
        self.block1 = MaskedResBlock1D(c, c, kernel_size=7, dilation=1, dropout=self.config.dropout)
        self.block2 = MaskedResBlock1D(c, c * 2, kernel_size=7, dilation=2, dropout=self.config.dropout)
        self.block3 = MaskedResBlock1D(c * 2, c * 2, kernel_size=5, dilation=4, dropout=self.config.dropout)
        self.block4 = MaskedResBlock1D(c * 2, c * 2, kernel_size=5, dilation=8, dropout=self.config.dropout)

        pooled_dim = c * 4  # Concat(MaskedAvgPool, MaskedMaxPool) => 2 * (2*c) = 4*c = 256
        self.embed_proj = (
            nn.Linear(pooled_dim, self.config.embed_dim)
            if pooled_dim != self.config.embed_dim
            else nn.Identity()
        )
        self.head_drop = nn.Dropout(self.config.dropout)
        self.classifier = nn.Linear(self.config.embed_dim, self.config.num_classes)

    def extract_embedding(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L_max, 1) or (B, 1, L_max)
            padding_mask: (B, L_max) bool tensor, True at padded slots.
            lengths: (B,) int tensor (used if padding_mask is None).
        Returns:
            embed: (B, embed_dim) float32 tensor strictly invariant to padded values.
        """
        if x.ndim == 3 and x.shape[-1] == self.config.in_channels:
            x_ch = x.transpose(1, 2)  # (B, C, L)
        elif x.ndim == 3 and x.shape[1] == self.config.in_channels:
            x_ch = x
        else:
            raise ValueError(f"Expected 3D input (B, L, 1) or (B, 1, L), got {tuple(x.shape)}.")

        seq_len = x_ch.size(-1)
        if padding_mask is None:
            if lengths is None:
                padding_mask = torch.zeros(
                    (x_ch.size(0), seq_len), dtype=torch.bool, device=x_ch.device
                )
            else:
                pos = torch.arange(seq_len, device=x_ch.device).unsqueeze(0)
                padding_mask = pos >= lengths.unsqueeze(1)

        valid_mask = (~padding_mask).unsqueeze(1).float()  # (B, 1, L)
        h = x_ch * valid_mask
        h = self.stem_conv(h)
        h = F.gelu(self.stem_bn(h, valid_mask)) * valid_mask

        h = self.block1(h, valid_mask)
        h = self.block2(h, valid_mask)
        h = self.block3(h, valid_mask)
        h = self.block4(h, valid_mask)

        # Strictly masked global average pooling
        valid_counts = valid_mask.sum(dim=-1).clamp_min(1.0)  # (B, 1)
        avg_pool = (h * valid_mask).sum(dim=-1) / valid_counts

        # Strictly masked global max pooling (-inf on padded slots)
        h_for_max = h.masked_fill(padding_mask.unsqueeze(1), float("-inf"))
        max_pool = h_for_max.max(dim=-1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([avg_pool, max_pool], dim=-1)
        embed = self.embed_proj(pooled)
        return embed

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        return_embed: bool = False,
    ) -> Any:
        embed = self.extract_embedding(x, padding_mask=padding_mask, lengths=lengths)
        logits = self.classifier(self.head_drop(embed))
        if return_embed:
            return logits, embed
        return logits


def train_masked_resnet_classifier(
    train_dataset: ECGBeatDataset,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    base_channels: int = 64,
    dropout: float = 0.2,
    use_pos_weight: bool = True,
    max_pos_weight: float = 10.0,
    boundaries: Sequence[int] = DEFAULT_BUCKET_BOUNDARIES,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
    verbose: bool = False,
    tag: str = "ResNet1D",
) -> Tuple[MaskedResNet1D, Dict[str, Any]]:
    """
    Train a MaskedResNet1D binary classifier on the provided dataset under a
    fixed schedule (zero peeking at any test split).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = MaskedResNetConfig(
        in_channels=1,
        base_channels=base_channels,
        embed_dim=base_channels * 4,
        dropout=dropout,
        num_classes=1,
    )
    model = MaskedResNet1D(cfg).to(device)

    y_arr = np.asarray(train_dataset.y_binary, dtype=np.int64)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if use_pos_weight and n_pos > 0 and n_neg > 0:
        pw_val = min(float(n_neg) / float(n_pos), float(max_pos_weight))
        pos_weight = torch.tensor([pw_val], dtype=torch.float32, device=device)
    else:
        pw_val = 1.0
        pos_weight = None

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01)

    sampler = GlobalBucketBatchSampler(
        lengths=train_dataset.lengths,
        batch_size=min(batch_size, max(len(train_dataset), 1)),
        boundaries=boundaries,
        drop_last=False,
        seed=seed,
    )
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        collate_fn=collate_variable_ecg,
        num_workers=0,
    )

    last_loss = float("nan")
    for ep in range(epochs):
        sampler.set_epoch(ep)
        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in loader:
            x0 = batch["x0"].to(device)
            mask = batch["padding_mask"].to(device)
            y = batch["y"].float().unsqueeze(-1).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x0, padding_mask=mask)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.detach().item())
            n_b += 1
        scheduler.step()
        last_loss = ep_loss / max(n_b, 1)
        if verbose and ((ep + 1) == 1 or (ep + 1) % max(epochs // 5, 1) == 0 or (ep + 1) == epochs):
            print(f"  [{tag}] Epoch {ep + 1:02d}/{epochs:02d} | BCE={last_loss:.4f}")

    model.eval()
    info = {
        "n_train": int(len(train_dataset)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_weight": round(pw_val, 4),
        "epochs": int(epochs),
        "final_bce_loss": round(last_loss, 5),
        "embed_dim": cfg.embed_dim,
    }
    return model, info


@torch.no_grad()
def predict_and_embed(
    model: MaskedResNet1D,
    dataset: ECGBeatDataset,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, np.ndarray]:
    """
    Run length-sorted batched inference to extract probabilities and penultimate
    embeddings with minimal padding waste, restored to exact dataset order.
    """
    model.eval()
    n_total = len(dataset)
    if n_total == 0:
        return {
            "probs": np.zeros((0,), dtype=np.float32),
            "logits": np.zeros((0,), dtype=np.float32),
            "embeddings": np.zeros((0, model.config.embed_dim), dtype=np.float32),
        }

    sort_order = np.argsort(dataset.lengths, kind="stable")
    inv_order = np.empty_like(sort_order)
    inv_order[sort_order] = np.arange(n_total)

    probs_sorted: List[np.ndarray] = []
    logits_sorted: List[np.ndarray] = []
    embeds_sorted: List[np.ndarray] = []

    for start in range(0, n_total, batch_size):
        idxs = sort_order[start : start + batch_size]
        items = [dataset[int(i)] for i in idxs]
        batch = collate_variable_ecg(items)
        x0 = batch["x0"].to(device)
        mask = batch["padding_mask"].to(device)
        logits, embed = model(x0, padding_mask=mask, return_embed=True)
        logits_np = logits.squeeze(-1).detach().cpu().numpy().astype(np.float32)
        probs_np = (1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))).astype(np.float32)
        embeds_np = embed.detach().cpu().numpy().astype(np.float32)

        logits_sorted.append(logits_np)
        probs_sorted.append(probs_np)
        embeds_sorted.append(embeds_np)

    logits_all = np.concatenate(logits_sorted, axis=0)[inv_order]
    probs_all = np.concatenate(probs_sorted, axis=0)[inv_order]
    embeds_all = np.concatenate(embeds_sorted, axis=0)[inv_order]
    return {
        "probs": probs_all,
        "logits": logits_all,
        "embeddings": embeds_all,
    }
