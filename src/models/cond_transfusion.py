"""
Masked Conditional TransFusion (Direction A — Fidelity-Driven & Task-Agnostic).

Architecture grounded in Sikder, Ramachandranpillai & Heintz (2023),
"TransFusion: Generating Long, High Fidelity Time Series using Diffusion Models
with Transformers" (arXiv:2307.12667):
  - Forward process: Cosine variance schedule (Nichol & Dhariwal, 2021), T = 1000.
  - Denoising backbone: Linear(1 -> d_model) -> Sinusoidal Positional Encoding
    -> 6-layer Bidirectional Transformer Encoder (d_model=256, nhead=8)
    -> Linear(d_model -> 1).

Direction A Extensions for Variable-Length Adaptive-RR ECG Beats:
  1. Native variable-length support via `src_key_padding_mask` + strict zeroing
     on padded timesteps + Masked Diffusion MSE Loss (zero wave-warping).
  2. Fidelity-driven conditioning via AdaLN-Zero using timestep t, class y with
     stochastic Label Dropout (y -> NULL token with p_drop = 0.20), sequence
     length log(L), and optional relative R-peak anchor position r_ratio.
     No downstream classifier loss touches the generator.
  3. Fast DDIM sampler (50 steps) supporting both:
       - Pool U: pure unconditional p(x) via y = NULL_CLASS_ID
       - Pool C-Matched: conditional p(x | y, L) at DS1 natural prior.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F



NULL_CLASS_ID = 2  # 0 = Normal, 1 = Abnormal, 2 = NULL (unconditional)

@dataclass
class TransFusionConfig:
    in_channels: int = 1
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 600  # Covers Adaptive RR [144, 540] and Fixed-512
    num_classes: int = 2  # 0 = Normal, 1 = Abnormal (NULL token added internally)
    label_dropout: float = 0.20
    use_r_ratio: bool = True
    timesteps: int = 1000
    cosine_s: float = 0.008


class SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding for 1D sequences."""

    def __init__(self, d_model: int, max_len: int = 600) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.pe.size(1)}."
            )
        return x + self.pe[:, :seq_len, :]


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal embedding + 2-layer SiLU MLP for diffusion timestep t."""

    def __init__(self, d_model: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNTransformerEncoderLayer(nn.Module):
    """
    Bidirectional Pre-LN Transformer Encoder block with AdaLN-Zero conditioning
    and strict padding-mask enforcement.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        # Zero-initialize modulation projection for stable diffusion training
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_ln(cond).chunk(6, dim=-1)
        )

        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = x + gate_msa.unsqueeze(1) * attn_out

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)

        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x


class MaskedConditionalTransFusion(nn.Module):
    """
    6-layer Bidirectional Transformer Encoder denoiser for variable-length
    1D ECG beats with Label Dropout (unconditional + conditional in one model).
    """

    def __init__(self, config: TransFusionConfig) -> None:
        super().__init__()
        self.config = config
        self.null_class_id = config.num_classes  # e.g., 2 when num_classes=2

        self.input_proj = nn.Linear(config.in_channels, config.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(config.d_model, config.max_seq_len)

        self.time_emb = SinusoidalTimestepEmbedding(config.d_model)
        # num_classes + 1 slots: [0..num_classes-1] + NULL_CLASS_ID
        self.class_emb = nn.Embedding(config.num_classes + 1, config.d_model)

        # Continuous structural condition: normalized log(L) and optional r_ratio
        struct_dim = 2 if config.use_r_ratio else 1
        self.struct_mlp = nn.Sequential(
            nn.Linear(struct_dim, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )

        self.layers = nn.ModuleList(
            [
                AdaLNTransformerEncoderLayer(
                    d_model=config.d_model,
                    nhead=config.nhead,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(config.d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.d_model, 2 * config.d_model),
        )
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)

        self.output_proj = nn.Linear(config.d_model, config.in_channels)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _build_condition(
        self,
        t: torch.Tensor,
        lengths: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        r_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = t.size(0)
        device = t.device

        if y is None:
            y = torch.full(
                (batch_size,), self.null_class_id, device=device, dtype=torch.long
            )

        # Smooth, scale-free length encoding around physiological beat length (~300 samples)
        log_len = (torch.log(lengths.float().clamp_min(1.0)) - math.log(300.0)).unsqueeze(-1)
        if self.config.use_r_ratio:
            if r_ratio is None:
                r_feat = torch.full((batch_size, 1), 0.42, device=device, dtype=torch.float32)
            else:
                r_feat = r_ratio.float().unsqueeze(-1)
            struct_in = torch.cat([log_len, r_feat], dim=-1)
        else:
            struct_in = log_len

        cond = self.time_emb(t) + self.class_emb(y) + self.struct_mlp(struct_in)
        return cond

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        lengths: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        r_ratio: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_t: Noisy ECG batch, shape (B, L_max, 1).
            t: Diffusion timesteps in [0, T-1], shape (B,).
            lengths: Valid beat lengths L_i, shape (B,).
            y: Class labels in {0, 1, NULL_CLASS_ID}, shape (B,).
            r_ratio: Relative R-peak index r_idx / L_i in (0, 1), shape (B,).
            padding_mask: Bool tensor (B, L_max), True at padded positions.
        Returns:
            eps_pred: Predicted Gaussian noise, shape (B, L_max, 1), strictly 0 on padded positions.
        """
        if padding_mask is None:
            seq_len = x_t.size(1)
            positions = torch.arange(seq_len, device=x_t.device).unsqueeze(0)
            padding_mask = positions >= lengths.unsqueeze(1)

        # Guarantee zero leakage from any garbage values in padded slots
        x_clean = x_t.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        h = self.pos_enc(self.input_proj(x_clean))
        h = h.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        cond = self._build_condition(t=t, lengths=lengths, y=y, r_ratio=r_ratio)

        for layer in self.layers:
            h = layer(h, cond=cond, padding_mask=padding_mask)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        out = self.output_proj(h)
        out = out.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return out


class CosineDiffusion(nn.Module):
    """
    Cosine-schedule DDPM training (Masked MSE + Label Dropout) and
    fast DDIM inference (default 50 steps) for MaskedConditionalTransFusion.
    """

    def __init__(self, model: MaskedConditionalTransFusion) -> None:
        super().__init__()
        self.model = model
        self.timesteps = model.config.timesteps
        self.label_dropout = model.config.label_dropout
        self.null_class_id = model.null_class_id

        # Construct cosine schedule in float64 for numerical accuracy
        s = model.config.cosine_s
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, min=1e-4, max=0.999)
        alphas = 1.0 - betas
        alphas_cumprod_clean = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod_clean.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod_clean).float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod_clean).float(),
        )

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        x_t = sqrt_ab * x0 + sqrt_omab * noise
        return x_t.masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def compute_loss(
        self,
        x0: torch.Tensor,
        lengths: torch.Tensor,
        padding_mask: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        r_ratio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Pure Masked Diffusion MSE Loss (fidelity-driven, zero classifier loss).
        Applies stochastic Label Dropout (p_drop) during training so one model
        learns both p(x) and p(x | y).
        """
        batch_size = x0.size(0)
        device = x0.device

        t = torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        noise = noise.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        x_t = self.q_sample(x0=x0, t=t, noise=noise, padding_mask=padding_mask)

        # Label Dropout for unified unconditional + conditional density estimation
        if y is None:
            y_in = torch.full(
                (batch_size,), self.null_class_id, device=device, dtype=torch.long
            )
            dropped_frac = 1.0
        else:
            y_in = y.clone()
            if self.training and self.label_dropout > 0.0:
                drop_mask = torch.rand(batch_size, device=device) < self.label_dropout
                y_in[drop_mask] = self.null_class_id
                dropped_frac = float(drop_mask.float().mean().item())
            else:
                dropped_frac = float((y_in == self.null_class_id).float().mean().item())

        eps_pred = self.model(
            x_t=x_t,
            t=t,
            lengths=lengths,
            y=y_in,
            r_ratio=r_ratio,
            padding_mask=padding_mask,
        )

        valid_mask = (~padding_mask).unsqueeze(-1).float()
        sq_err = ((eps_pred - noise) ** 2) * valid_mask
        # Mean strictly over valid non-padded timesteps across the batch
        loss = sq_err.sum() / valid_mask.sum().clamp_min(1.0)

        stats = {
            "loss": float(loss.detach().item()),
            "valid_tokens": float(valid_mask.sum().item()),
            "dropped_frac": dropped_frac,
        }
        return loss, stats

    @torch.no_grad()
    def sample_ddim(
        self,
        lengths: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        r_ratio: Optional[torch.Tensor] = None,
        num_steps: int = 50,
        eta: float = 0.0,
        cfg_scale: float = 1.0,
        clip_x0: Optional[float] = 15.0,
        generator: Optional[torch.Generator] = None,
    ) -> List[torch.Tensor]:
        """
        DDIM sampling returning exact variable-length 1D ECG beats sliced to [0:L_i].

        Modes:
          - Pool U (Unconditional): pass y=None (or all NULL_CLASS_ID) and cfg_scale=1.0.
          - Pool C-Matched (Conditional): pass y in {0, 1} sampled from DS1 natural prior.
            Default cfg_scale=1.0 preserves exact learned conditional distribution p(x|y)
            without artificial variance shrinkage; cfg_scale > 1.0 applies CFG.
        """
        was_training = self.model.training
        self.model.eval()

        device = lengths.device
        batch_size = lengths.size(0)
        max_len = int(lengths.max().item())
        positions = torch.arange(max_len, device=device).unsqueeze(0)
        padding_mask = positions >= lengths.unsqueeze(1)

        if y is None:
            y_cond = torch.full(
                (batch_size,), self.null_class_id, device=device, dtype=torch.long
            )
            use_cfg = False
        else:
            y_cond = y.to(device=device, dtype=torch.long)
            use_cfg = (cfg_scale != 1.0) and bool((y_cond != self.null_class_id).any().item())

        y_null = torch.full(
            (batch_size,), self.null_class_id, device=device, dtype=torch.long
        )

        # Initialize standard Gaussian noise on valid timesteps only
        x = torch.randn(
            (batch_size, max_len, self.model.config.in_channels),
            device=device,
            generator=generator,
        )
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        # Monotonically decreasing DDIM timestep schedule from T-1 down to 0
        step_indices = torch.linspace(
            self.timesteps - 1, 0, steps=num_steps, device=device
        ).round().long()
        step_indices = torch.unique_consecutive(step_indices)

        for idx in range(len(step_indices)):
            t_cur = int(step_indices[idx].item())
            t_prev = int(step_indices[idx + 1].item()) if idx + 1 < len(step_indices) else -1

            t_tensor = torch.full((batch_size,), t_cur, device=device, dtype=torch.long)

            if use_cfg:
                x_cat = torch.cat([x, x], dim=0)
                t_cat = torch.cat([t_tensor, t_tensor], dim=0)
                l_cat = torch.cat([lengths, lengths], dim=0)
                y_cat = torch.cat([y_null, y_cond], dim=0)
                m_cat = torch.cat([padding_mask, padding_mask], dim=0)
                r_cat = torch.cat([r_ratio, r_ratio], dim=0) if r_ratio is not None else None
                eps_both = self.model(
                    x_t=x_cat,
                    t=t_cat,
                    lengths=l_cat,
                    y=y_cat,
                    r_ratio=r_cat,
                    padding_mask=m_cat,
                )
                eps_uncond, eps_cond = eps_both.chunk(2, dim=0)
                eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
            else:
                eps = self.model(
                    x_t=x,
                    t=t_tensor,
                    lengths=lengths,
                    y=y_cond,
                    r_ratio=r_ratio,
                    padding_mask=padding_mask,
                )

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_t.dtype)
            )

            sqrt_ab_t = torch.sqrt(alpha_bar_t)
            sqrt_omab_t = torch.sqrt(1.0 - alpha_bar_t)

            x0_pred = (x - sqrt_omab_t * eps) / sqrt_ab_t.clamp_min(1e-6)
            if clip_x0 is not None:
                x0_pred = torch.clamp(x0_pred, -clip_x0, clip_x0)

            if t_prev < 0:
                x = x0_pred
            else:
                sigma_t = (
                    eta
                    * torch.sqrt(
                        ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp_min(1e-8))
                        * (1.0 - alpha_bar_t / alpha_bar_prev.clamp_min(1e-8)).clamp_min(0.0)
                    )
                )
                dir_coeff = torch.sqrt((1.0 - alpha_bar_prev - sigma_t ** 2).clamp_min(0.0))
                if eta > 0.0:
                    z = torch.randn(x.shape, device=device, generator=generator)
                else:
                    z = torch.zeros_like(x)
                x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_coeff * eps + sigma_t * z

            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        if was_training:
            self.model.train()

        # Slice each generated beat to its exact target length L_i
        beats = [x[i, : int(lengths[i].item()), 0].detach().cpu() for i in range(batch_size)]
        return beats


class ExponentialMovingAverage:
    """EMA weight tracker (decay=0.999) for smoother ECG diffusion sampling."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v.to(state[k].device))

    def clone_ema_model(self, model: nn.Module) -> nn.Module:
        ema_model = copy.deepcopy(model)
        self.copy_to(ema_model)
        ema_model.eval()
        return ema_model

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        for k in self.shadow:
            if k in state_dict:
                self.shadow[k] = state_dict[k].to(self.shadow[k].device).clone()
