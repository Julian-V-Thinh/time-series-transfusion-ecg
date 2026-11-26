"""TS2Vec encoder used by the Context-FID metric.

This is a compact, fixed-length adaptation of TS2Vec. It keeps the original
dilated convolutional encoder and the hierarchical contrastive objective, but
removes the optional sliding-window and variable-length utilities that are not
needed when evaluating fixed-length ECG windows.

References
----------
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
    TS2Vec: Towards Universal Representation of Time Series.
    Proceedings of the AAAI Conference on Artificial Intelligence, 36(8),
    8980-8987. https://doi.org/10.1609/aaai.v36i8.20881

Yuan, X., & Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for General
    Time Series Generation. International Conference on Learning
    Representations (ICLR 2024). https://openreview.net/forum?id=4h1apFjO99

Implementation adapted from the MIT-licensed Diffusion-TS repository:
    https://github.com/Y-debug-sys/Diffusion-TS
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.logging_utils import log


class SamePadConv(nn.Module):
    """1D convolution that preserves the input length for odd receptive fields.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Width of the convolution kernel.
        dilation: Spacing between kernel taps.
        groups: Number of grouped convolution channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        """Construct a SamePadConv instance.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Width of the convolution kernel.
            dilation: Spacing between kernel taps.
            groups: Number of grouped convolution channels.
        """
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolve the input and trim an extra sample for even kernels.

        Args:
            x: Tensor with shape ``(B, in_channels, L)``.

        Returns:
            Tensor with shape ``(B, out_channels, L)``.
        """
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class ConvBlock(nn.Module):
    """Dilated residual block with two convolutions and a skip projection.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Width of both convolution kernels.
        dilation: Spacing between kernel taps.
        final: Whether to project the residual even when channel counts match.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        final: bool = False,
    ) -> None:
        """Construct a ConvBlock instance.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Width of both convolution kernels.
            dilation: Spacing between kernel taps.
            final: Whether to project the residual even when channel counts match.
        """
        super().__init__()
        self.conv1 = SamePadConv(
            in_channels, out_channels, kernel_size, dilation=dilation
        )
        self.conv2 = SamePadConv(
            out_channels, out_channels, kernel_size, dilation=dilation
        )
        self.projector = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels or final
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual block to an input tensor.

        Args:
            x: Tensor with shape ``(B, in_channels, L)``.

        Returns:
            Tensor with shape ``(B, out_channels, L)``.
        """
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual


class DilatedConvEncoder(nn.Module):
    """Stack of residual blocks with exponentially increasing dilation.

    Args:
        in_channels: Number of input channels.
        channels: Output channel count of each residual block.
        kernel_size: Width of the convolution kernels in every block.
    """

    def __init__(
        self, in_channels: int, channels: list[int], kernel_size: int
    ) -> None:
        """Construct a DilatedConvEncoder instance.

        Args:
            in_channels: Number of input channels.
            channels: Output channel count of each residual block.
            kernel_size: Width of the convolution kernels in every block.
        """
        super().__init__()
        self.net = nn.Sequential(
            *[
                ConvBlock(
                    channels[i - 1] if i > 0 else in_channels,
                    channels[i],
                    kernel_size=kernel_size,
                    dilation=2**i,
                    final=(i == len(channels) - 1),
                )
                for i in range(len(channels))
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass the input through the dilated residual stack.

        Args:
            x: Tensor with shape ``(B, in_channels, L)``.

        Returns:
            Tensor with shape ``(B, channels[-1], L)``.
        """
        return self.net(x)


class TSEncoder(nn.Module):
    """TS2Vec encoder that maps time series to timestamp-wise representations.

    Args:
        input_dims: Number of channels in the time series.
        output_dims: Dimensionality of the learned representation.
        hidden_dims: Width of the projection and convolutional blocks.
        depth: Number of dilated residual blocks before the output block.
        mask_mode: Default timestamp masking mode used during training.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        hidden_dims: int = 64,
        depth: int = 10,
        mask_mode: str = "binomial",
    ) -> None:
        """Construct a TSEncoder instance.

        Args:
            input_dims: Number of channels in the time series.
            output_dims: Dimensionality of the learned representation.
            hidden_dims: Width of the projection and convolutional blocks.
            depth: Number of dilated residual blocks before the output block.
            mask_mode: Default timestamp masking mode used during training.
        """
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode

        self.input_fc = nn.Linear(input_dims, hidden_dims)
        self.feature_extractor = DilatedConvEncoder(
            hidden_dims, [hidden_dims] * depth + [output_dims], kernel_size=3
        )
        self.repr_dropout = nn.Dropout(p=0.1)

    def forward(self, x: torch.Tensor, mask: Optional[str] = None) -> torch.Tensor:
        """Encode a batch, zeroing masked and NaN timestamps before convolution.

        Args:
            x: Tensor with shape ``(B, T, input_dims)``.
            mask: Mask mode override; supported values are ``"binomial"``,
                ``"continuous"``, ``"all_true"``, ``"all_false"``, and
                ``"mask_last"``. Defaults to ``mask_mode`` while training and
                ``"all_true"`` otherwise.

        Returns:
            Tensor with shape ``(B, T, output_dims)``.

        Raises:
            ValueError: If ``mask`` is not a supported mode.
        """
        x = x.clone()
        nan_mask = ~torch.isnan(x).any(dim=-1)
        x[~nan_mask] = 0.0
        x = self.input_fc(x)

        if mask is None:
            mask = self.mask_mode if self.training else "all_true"

        if mask == "binomial":
            mask_tensor = torch.from_numpy(
                np.random.binomial(1, 0.5, size=(x.size(0), x.size(1)))
            ).to(device=x.device, dtype=torch.bool)
        elif mask == "continuous":
            mask_tensor = torch.ones(
                (x.size(0), x.size(1)), dtype=torch.bool, device=x.device
            )
        elif mask == "all_true":
            mask_tensor = torch.ones(
                (x.size(0), x.size(1)), dtype=torch.bool, device=x.device
            )
        elif mask == "all_false":
            mask_tensor = torch.zeros(
                (x.size(0), x.size(1)), dtype=torch.bool, device=x.device
            )
        elif mask == "mask_last":
            mask_tensor = torch.ones(
                (x.size(0), x.size(1)), dtype=torch.bool, device=x.device
            )
            mask_tensor[:, -1] = False
        else:
            raise ValueError(f"Unsupported mask mode: {mask}")

        mask_tensor &= nan_mask
        x[~mask_tensor] = 0.0

        x = x.transpose(1, 2)
        x = self.repr_dropout(self.feature_extractor(x))
        x = x.transpose(1, 2)
        return x


def instance_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Contrast each sample in one view against all samples in both views.

    Args:
        z1: Representations from the first view with shape ``(B, T, D)``.
        z2: Representations from the second view with the same shape.

    Returns:
        Scalar instance-contrastive loss, or zero when ``B == 1``.
    """
    batch_size, _ = z1.size(0), z1.size(1)
    if batch_size == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0)
    z = z.transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    i = torch.arange(batch_size, device=z1.device)
    loss = (logits[:, i, batch_size + i - 1].mean() + logits[:, batch_size + i, i].mean()) / 2
    return loss


def temporal_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Contrast each timestamp against timestamps at other positions.

    Args:
        z1: Representations from the first view with shape ``(B, T, D)``.
        z2: Representations from the second view with the same shape.

    Returns:
        Scalar temporal-contrastive loss, or zero when ``T == 1``.
    """
    _, time_len = z1.size(0), z1.size(1)
    if time_len == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    t = torch.arange(time_len, device=z1.device)
    loss = (logits[:, t, time_len + t - 1].mean() + logits[:, time_len + t, t].mean()) / 2
    return loss


def hierarchical_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    alpha: float = 0.5,
    temporal_unit: int = 0,
) -> torch.Tensor:
    """Combine instance and temporal losses over progressively pooled scales.

    Args:
        z1: Representations from the first view with shape ``(B, T, D)``.
        z2: Representations from the second view with the same shape.
        alpha: Weight of the instance-contrastive term; the temporal term uses
            ``1 - alpha``.
        temporal_unit: First pooling level at which the temporal term applies.

    Returns:
        Scalar loss averaged over the evaluated scales.
    """
    loss = torch.tensor(0.0, device=z1.device)
    unit = 0
    while z1.size(1) > 1:
        if alpha != 0:
            loss = loss + alpha * instance_contrastive_loss(z1, z2)
        if unit >= temporal_unit and 1 - alpha != 0:
            loss = loss + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        unit += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1 and alpha != 0:
        loss = loss + alpha * instance_contrastive_loss(z1, z2)
        unit += 1
    return loss / max(unit, 1)


def _take_per_row(A: torch.Tensor, indx: np.ndarray, num_elem: int) -> torch.Tensor:
    """Gather a contiguous slice of ``num_elem`` timestamps per batch row.

    Args:
        A: Tensor with shape ``(B, T, D)``.
        indx: Starting index for each row with shape ``(B,)``.
        num_elem: Number of consecutive timestamps to gather.

    Returns:
        Tensor with shape ``(B, num_elem, D)``.
    """
    all_indx = indx[:, None] + np.arange(num_elem)
    row_indx = torch.arange(all_indx.shape[0], device=A.device)[:, None]
    col_indx = torch.as_tensor(all_indx, device=A.device, dtype=torch.long)
    return A[row_indx, col_indx]


class TS2Vec:
    """TS2Vec encoder used to compute Context-FID representations.

    Args:
        input_dims: Number of channels in the time series.
        output_dims: Dimensionality of the learned representation.
        hidden_dims: Width of the projection and convolutional blocks.
        depth: Number of dilated residual blocks before the output block.
        device: Torch device; ``None`` selects CUDA when available.
        lr: Learning rate of the AdamW optimiser.
        batch_size: Default batch size for fitting and encoding.
        temporal_unit: First pooling level that contributes a temporal loss.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int = 320,
        hidden_dims: int = 64,
        depth: int = 10,
        device: Optional[Union[str, int, torch.device]] = None,
        lr: float = 1e-3,
        batch_size: int = 16,
        temporal_unit: int = 0,
    ) -> None:
        """Construct a TS2Vec instance.

        Args:
            input_dims: Number of channels in the time series.
            output_dims: Dimensionality of the learned representation.
            hidden_dims: Width of the projection and convolutional blocks.
            depth: Number of dilated residual blocks before the output block.
            device: Torch device; ``None`` selects CUDA when available.
            lr: Learning rate of the AdamW optimiser.
            batch_size: Default batch size for fitting and encoding.
            temporal_unit: First pooling level that contributes a temporal loss.
        """
        if isinstance(device, int):
            device = f"cuda:{device}"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.lr = lr
        self.batch_size = int(batch_size)
        self.temporal_unit = int(temporal_unit)

        self._net = TSEncoder(
            input_dims=input_dims,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            depth=depth,
        ).to(self.device)
        self.net = torch.optim.swa_utils.AveragedModel(self._net)
        self.net.update_parameters(self._net)

        self.n_epochs = 0
        self.n_iters = 0

    def fit(
        self,
        train_data: np.ndarray,
        n_epochs: Optional[int] = None,
        n_iters: Optional[int] = None,
        verbose: bool = False,
    ) -> list[float]:
        """Fit the encoder with hierarchical contrastive learning.

        Args:
            train_data: Samples with shape ``(N, T, C)``.
            n_epochs: Maximum number of epochs; runs until ``n_iters`` when both
                limits are omitted.
            n_iters: Maximum number of optimiser steps, counted across epochs.
            verbose: Whether to log the average loss at the end of each epoch.

        Returns:
            Mean loss per completed epoch.

        Raises:
            ValueError: If ``train_data`` is not a 3D array.
        """
        data = np.asarray(train_data, dtype=np.float32)
        if data.ndim != 3:
            raise ValueError("train_data must have shape (N, T, C).")

        if n_epochs is None and n_iters is None:
            n_iters = 200 if data.size <= 100_000 else 600

        dataset = TensorDataset(torch.from_numpy(data))
        loader = DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.AdamW(self._net.parameters(), lr=self.lr)

        loss_log: list[float] = []
        while True:
            if n_epochs is not None and self.n_epochs >= n_epochs:
                break

            cumulative_loss = 0.0
            n_epoch_iters = 0
            interrupted = False

            for (x,) in loader:
                if n_iters is not None and self.n_iters >= n_iters:
                    interrupted = True
                    break

                x = x.to(self.device)
                time_len = x.size(1)
                if time_len < max(4, 2 ** (self.temporal_unit + 1)):
                    continue

                crop_len = np.random.randint(
                    low=2 ** (self.temporal_unit + 1), high=time_len + 1
                )
                crop_left = np.random.randint(time_len - crop_len + 1)
                crop_right = crop_left + crop_len
                crop_eleft = np.random.randint(crop_left + 1)
                crop_eright = np.random.randint(low=crop_right, high=time_len + 1)
                crop_offset = np.random.randint(
                    low=-crop_eleft,
                    high=time_len - crop_eright + 1,
                    size=x.size(0),
                )

                optimizer.zero_grad()
                out1 = self._net(
                    _take_per_row(
                        x, crop_offset + crop_eleft, crop_right - crop_eleft
                    )
                )
                out1 = out1[:, -crop_len:]

                out2 = self._net(
                    _take_per_row(
                        x, crop_offset + crop_left, crop_eright - crop_left
                    )
                )
                out2 = out2[:, :crop_len]

                loss = hierarchical_contrastive_loss(
                    out1, out2, temporal_unit=self.temporal_unit
                )
                loss.backward()
                optimizer.step()
                self.net.update_parameters(self._net)

                cumulative_loss += float(loss.item())
                n_epoch_iters += 1
                self.n_iters += 1

            if interrupted or n_epoch_iters == 0:
                break

            loss_log.append(cumulative_loss / n_epoch_iters)
            if verbose:
                log("ts2vec", f"epoch {self.n_epochs}: loss={loss_log[-1]:.6f}")
            self.n_epochs += 1

        return loss_log

    @torch.no_grad()
    def encode(
        self,
        data: np.ndarray,
        mask: Optional[str] = None,
        encoding_window: Optional[Union[str, int]] = "full_series",
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Encode fixed-length time series into representation vectors.

        Args:
            data: Samples with shape ``(N, T, C)``.
            mask: Mask mode passed to :meth:`TSEncoder.forward`.
            encoding_window: ``"full_series"`` pools over time, an integer
                applies temporal max pooling with that kernel width, and any
                other value keeps every timestamp.
            batch_size: Batch size override; defaults to the configured value.

        Returns:
            Representations with shape ``(N, D)`` when ``encoding_window`` is
            ``"full_series"``, otherwise ``(N, T', D)``.

        Raises:
            ValueError: If ``data`` is not a 3D array.
        """
        X = np.asarray(data, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError("data must have shape (N, T, C).")

        old_training = self.net.training
        self.net.eval()
        batch_size = int(batch_size or self.batch_size)

        outputs: list[torch.Tensor] = []
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(X[start : start + batch_size])
            ).float().to(self.device)
            out = self.net(batch, mask)
            if encoding_window == "full_series":
                out = out.max(dim=1).values
            elif isinstance(encoding_window, int) and encoding_window > 1:
                out = F.max_pool1d(
                    out.transpose(1, 2),
                    kernel_size=encoding_window,
                    stride=1,
                    padding=encoding_window // 2,
                ).transpose(1, 2)
            outputs.append(out.cpu())

        self.net.train(old_training)
        if not outputs:
            return np.empty((0, 0), dtype=np.float32)
        return torch.cat(outputs, dim=0).numpy()
