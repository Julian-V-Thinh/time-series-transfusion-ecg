from __future__ import annotations 


import numpy as np 
from typing import List, Tuple, Optional, 

import torch 
from torch import nn

class _ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.act(x + self.net(x))
        return out * mask


class MaskAwareResNet1D(nn.Module):
    """ResNet1D bất biến với padding mask cho ECG Adaptive RR & Fixed-512."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        num_blocks: int = 3,
        kernel_size: int = 7,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_ResBlock1D(base_channels, kernel_size, dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(base_channels * 2, base_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(base_channels, 1),
        )

    @staticmethod
    def _build_mask(B: int, T: int, lengths: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
        if lengths is None:
            return torch.ones((B, 1, T), device=device, dtype=torch.float32)
        idx = torch.arange(T, device=device).unsqueeze(0)  # (1, T)
        return (idx < lengths.unsqueeze(1)).unsqueeze(1).float()  # (B, 1, T)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, C, T)
        B, _, T = x.shape
        mask = self._build_mask(B, T, lengths, x.device)
        h = self.stem(x) * mask
        for block in self.blocks:
            h = block(h, mask)

        # Masked Global Avg + Max Pooling
        valid_len = mask.sum(dim=-1).clamp(min=1.0)  # (B, 1)
        avg_pool = (h * mask).sum(dim=-1) / valid_len
        max_pool = h.masked_fill(mask == 0, -1e9).max(dim=-1).values
        feat = torch.cat([avg_pool, max_pool], dim=-1)
        return self.head(feat).squeeze(-1)  # (B,)


class TorchMaskedBinaryAdapter:
    """Adapter nối mô hình PyTorch (nhận x, lengths) vào giao thức đánh giá."""

    def __init__(
        self,
        model_fn: Callable[[], nn.Module],
        *,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        use_pos_weight: bool = True,
        threshold: float = 0.5,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.model_fn = model_fn
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_pos_weight = use_pos_weight
        self.threshold = threshold
        self.seed = seed
        self.device = device
        self.model_: Optional[nn.Module] = None

    def _dev(self) -> torch.device:
        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @staticmethod
    def _prep_inputs(
        X: np.ndarray, lengths: Optional[np.ndarray]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # X: (N, T, C) -> (N, C, T)
        x_nct = np.transpose(np.ascontiguousarray(X, dtype=np.float32), (0, 2, 1))
        if lengths is None:
            lens = np.full((len(X),), X.shape[1], dtype=np.int64)
        else:
            lens = np.asarray(lengths, dtype=np.int64).reshape(-1)
        return torch.from_numpy(x_nct), torch.from_numpy(lens)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lengths: Optional[np.ndarray] = None,
    ) -> "TorchMaskedBinaryAdapter":
        torch.manual_seed(self.seed)
        dev = self._dev()
        self.model_ = self.model_fn().to(dev)

        x_t, l_t = self._prep_inputs(X, lengths)
        y_t = torch.from_numpy(np.asarray(y, dtype=np.float32).reshape(-1))

        # Tự động cân bằng trọng số lớp dương theo DS1 natural prior
        pos_weight = None
        if self.use_pos_weight:
            n_pos = float((y_t == 1).sum().item())
            n_neg = float((y_t == 0).sum().item())
            if n_pos > 0 and n_neg > 0:
                pos_weight = torch.tensor([n_neg / n_pos], device=dev)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        loader = DataLoader(
            TensorDataset(x_t, l_t, y_t), batch_size=self.batch_size, shuffle=True
        )
        self.model_.train()
        for _ in range(self.epochs):
            for bx, bl, by in loader:
                optimizer.zero_grad()
                logits = self.model_(bx.to(dev), bl.to(dev))
                loss = criterion(logits, by.to(dev))
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    def predict_proba(
        self, X: np.ndarray, lengths: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Mô hình chưa được gọi fit().")
        dev = self._dev()
        self.model_.eval()
        x_t, l_t = self._prep_inputs(X, lengths)
        probs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x_t), self.batch_size):
                logits = self.model_(
                    x_t[i : i + self.batch_size].to(dev),
                    l_t[i : i + self.batch_size].to(dev),
                )
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs, axis=0)

    def predict(
        self, X: np.ndarray, lengths: Optional[np.ndarray] = None
    ) -> np.ndarray:
        return (self.predict_proba(X, lengths) >= self.threshold).astype(np.int64)

    def clone(self) -> "TorchMaskedBinaryAdapter":
        return TorchMaskedBinaryAdapter(
            self.model_fn,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            use_pos_weight=self.use_pos_weight,
            threshold=self.threshold,
            seed=self.seed,
            device=self.device,
        )


