"""Sequence-to-sequence ECG heartbeat labelling model.

This is a PyTorch re-implementation of the network proposed by Mousavi and
Afghah (ICASSP 2019). Each input item is a sequence of pre-processed heartbeats;
a shared convolutional stem embeds every beat independently, an LSTM encodes
the beat sequence, and an LSTM decoder predicts one label per beat with teacher
forcing. No pre-processing is performed here: the model consumes the
already-segmented and resized heartbeats directly.

Expected tensors
----------------
``inputs``
    Either ``(batch, max_time, input_depth)`` where ``input_depth`` is the
    flattened beat length (the reference implementation uses ``10 x 28 = 280``),
    or ``(batch, max_time, n_channels, beat_length)`` for an unflattened beat.
``decoder_inputs``
    ``(batch, max_time)`` integer token ids. Position 0 must be the ``<GO>``
    token (``model.go_token``) and positions ``1..T-1`` are the previous beat
    labels (teacher forcing).
``targets``
    ``(batch, max_time)`` integer labels in ``[0, n_classes)`` aligned with the
    decoder outputs. Use :meth:`BeatSeq2Seq.shift_targets` to build the
    teacher-forcing decoder input from labels.

References
----------
Mousavi, S., & Afghah, F. (2019). Inter- and intra-patient ECG heartbeat
    classification for arrhythmia detection: a sequence to sequence deep
    learning approach. In 2019 IEEE International Conference on Acoustics,
    Speech and Signal Processing (ICASSP), 1308-1312.
    https://doi.org/10.1109/ICASSP.2019.8683140
    arXiv:1812.07421, https://arxiv.org/abs/1812.07421

Reference implementation (TensorFlow 1.x, academic/non-commercial licence):
    https://github.com/MousaviSajad/ECG-Heartbeat-Classification-seq2seq-model
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BeatSeq2SeqConfig:
    """Hyper-parameters matching the reference implementation."""

    n_channels: int = 10
    input_depth: int = 280
    n_classes: int = 5
    num_units: int = 128
    embed_size: int = 10
    bidirectional: bool = False
    dropout: float = 0.0
    conv_channels: Tuple[int, int, int] = (32, 64, 128)
    kernel_size: int = 2
    pool_size: int = 2


class _SamePadConv1d(nn.Module):
    """Conv1d with TensorFlow ``padding="same"`` semantics for stride one."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total_padding = self.kernel_size - 1
        left = total_padding // 2
        right = total_padding - left
        if left or right:
            x = F.pad(x, (left, right))
        return self.conv(x)


class BeatSeq2Seq(nn.Module):
    """Convolutional encoder-decoder for beat-level ECG labelling.

    Parameters
    ----------
    n_channels:
        Number of channels in the flattened beat representation.
    input_depth:
        Flattened beat length (``n_channels * beat_length``).
    n_classes:
        Number of heartbeat classes. The vocabulary contains one extra ``<GO>``
        token at index ``n_classes``.
    num_units:
        LSTM hidden size per direction.
    embed_size:
        Dimension of the decoder label embedding.
    bidirectional:
        Use a bidirectional encoder LSTM, as in the paper's experiments.
    dropout:
        Dropout applied to the convolutional beat embedding (0 disables it).
    conv_channels:
        Output channels of the three convolutional stages.
    kernel_size, pool_size:
        Kernel size of each convolution and the two max-pooling stages.
    """

    def __init__(
        self,
        n_channels: int = 10,
        input_depth: int = 280,
        n_classes: int = 5,
        num_units: int = 128,
        embed_size: int = 10,
        bidirectional: bool = False,
        dropout: float = 0.0,
        conv_channels: Tuple[int, int, int] = (32, 64, 128),
        kernel_size: int = 2,
        pool_size: int = 2,
    ) -> None:
        super().__init__()
        if n_channels < 1 or input_depth < 1:
            raise ValueError("n_channels và input_depth phải dương.")
        if input_depth % n_channels != 0:
            raise ValueError(
                "input_depth phải chia hết cho n_channels, "
                f"nhận {input_depth} và {n_channels}."
            )
        if n_classes < 1:
            raise ValueError("n_classes phải >= 1.")
        if len(conv_channels) != 3:
            raise ValueError("conv_channels phải có đúng 3 phần tử.")

        self.n_channels = int(n_channels)
        self.input_depth = int(input_depth)
        self.beat_length = self.input_depth // self.n_channels
        self.n_classes = int(n_classes)
        self.go_token = self.n_classes
        self.vocab_size = self.n_classes + 1

        self.num_units = int(num_units)
        self.bidirectional = bool(bidirectional)
        self.decoder_units = self.num_units * (2 if self.bidirectional else 1)

        layers: list[nn.Module] = []
        in_channels = self.n_channels
        for index, out_channels in enumerate(conv_channels):
            layers.append(
                _SamePadConv1d(in_channels, int(out_channels), kernel_size)
            )
            layers.append(nn.ReLU(inplace=True))
            if index < 2:
                layers.append(
                    nn.MaxPool1d(
                        kernel_size=pool_size,
                        stride=pool_size,
                        ceil_mode=True,
                    )
                )
            in_channels = int(out_channels)
        self.conv = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(
                1, self.n_channels, self.beat_length, dtype=torch.float32
            )
            conv_features = self.conv(dummy)
        self.conv_feature_dim = int(
            conv_features.shape[1] * conv_features.shape[2]
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.encoder = nn.LSTM(
            input_size=self.conv_feature_dim,
            hidden_size=self.num_units,
            num_layers=1,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.embedding = nn.Embedding(self.vocab_size, int(embed_size))
        self.decoder = nn.LSTM(
            input_size=int(embed_size),
            hidden_size=self.decoder_units,
            num_layers=1,
            batch_first=True,
        )
        self.output_layer = nn.Linear(self.decoder_units, self.vocab_size)

    def _reshape_beats(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        if inputs.ndim == 3:
            batch_size, max_time, depth = inputs.shape
            if depth != self.input_depth:
                raise ValueError(
                    f"input_depth không khớp: model={self.input_depth}, "
                    f"nhận {depth}."
                )
            beats = inputs.reshape(
                batch_size * max_time, self.n_channels, self.beat_length
            )
        elif inputs.ndim == 4:
            batch_size, max_time, n_channels, beat_length = inputs.shape
            if n_channels != self.n_channels or beat_length != self.beat_length:
                raise ValueError(
                    "Shape beat không khớp: model nhận "
                    f"({self.n_channels}, {self.beat_length}), nhận "
                    f"({n_channels}, {beat_length})."
                )
            beats = inputs.reshape(
                batch_size * max_time, self.n_channels, self.beat_length
            )
        else:
            raise ValueError(
                "inputs phải có shape (B, T, input_depth) hoặc "
                f"(B, T, C, L), nhận {tuple(inputs.shape)}."
            )
        return beats, int(batch_size), int(max_time)

    def _encode(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beats, batch_size, max_time = self._reshape_beats(inputs)
        features = self.conv(beats)
        features = features.flatten(1)
        features = features.reshape(batch_size, max_time, self.conv_feature_dim)
        features = self.dropout(features)

        _, (hidden, cell) = self.encoder(features)
        if self.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)
            cell = torch.cat([cell[-2], cell[-1]], dim=-1)
        else:
            hidden = hidden[-1]
            cell = cell[-1]
        return hidden, cell

    def forward(
        self, inputs: torch.Tensor, decoder_inputs: torch.Tensor
    ) -> torch.Tensor:
        """Return per-beat logits ``(batch, max_time, vocab_size)``."""
        if decoder_inputs.ndim != 2:
            raise ValueError(
                "decoder_inputs phải có shape (B, T), "
                f"nhận {tuple(decoder_inputs.shape)}."
            )
        hidden, cell = self._encode(inputs)
        embedded = self.embedding(decoder_inputs.long())
        decoder_output, _ = self.decoder(
            embedded, (hidden.unsqueeze(0), cell.unsqueeze(0))
        )
        return self.output_layer(decoder_output)

    @torch.no_grad()
    def generate(
        self,
        inputs: torch.Tensor,
        max_steps: Optional[int] = None,
        start_token: Optional[int] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Autoregressively label a beat sequence.

        Returns predicted token ids with shape ``(batch, max_steps)`` or, when
        ``return_logits`` is true, logits with shape
        ``(batch, max_steps, vocab_size)``.
        """
        if max_steps is None:
            max_steps = int(inputs.shape[1])
        if start_token is None:
            start_token = self.go_token

        hidden, cell = self._encode(inputs)
        state = (hidden.unsqueeze(0), cell.unsqueeze(0))
        token = torch.full(
            (inputs.shape[0],),
            int(start_token),
            dtype=torch.long,
            device=inputs.device,
        )

        step_logits: list[torch.Tensor] = []
        for _ in range(int(max_steps)):
            embedded = self.embedding(token.unsqueeze(1))
            decoder_output, state = self.decoder(embedded, state)
            logits = self.output_layer(decoder_output[:, -1])[..., : self.n_classes]
            step_logits.append(logits)
            token = logits.argmax(dim=-1)

        all_logits = torch.stack(step_logits, dim=1)
        if return_logits:
            return all_logits
        return all_logits.argmax(dim=-1)

    def shift_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Build teacher-forcing decoder inputs from per-beat labels."""
        if targets.ndim != 2:
            raise ValueError(
                "targets phải có shape (B, T), "
                f"nhận {tuple(targets.shape)}."
            )
        go = torch.full(
            (targets.shape[0], 1),
            self.go_token,
            dtype=torch.long,
            device=targets.device,
        )
        return torch.cat([go, targets[:, :-1]], dim=1)

    def sequence_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        l2_beta: float = 1e-3,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-entropy loss plus the reference L2 penalty (``beta=1e-3``)."""
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1).long(),
            weight=class_weights,
        )
        if l2_beta > 0:
            l2 = sum(
                0.5 * parameter.pow(2).sum()
                for name, parameter in self.named_parameters()
                if parameter.requires_grad and "bias" not in name
            )
            loss = loss + l2_beta * l2
        return loss


def _config_value(cfg: Any, name: str, default: Any) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def build_seq2seq(cfg: Any = None) -> BeatSeq2Seq:
    """Create a :class:`BeatSeq2Seq` from a config object or dict."""
    if cfg is None:
        return BeatSeq2Seq()
    return BeatSeq2Seq(
        n_channels=_config_value(cfg, "n_channels", 10),
        input_depth=_config_value(cfg, "input_depth", 280),
        n_classes=_config_value(cfg, "n_classes", 5),
        num_units=_config_value(cfg, "num_units", 128),
        embed_size=_config_value(cfg, "embed_size", 10),
        bidirectional=_config_value(cfg, "bidirectional", False),
        dropout=_config_value(cfg, "dropout", 0.0),
        conv_channels=_config_value(
            cfg, "conv_channels", (32, 64, 128)
        ),
        kernel_size=_config_value(cfg, "kernel_size", 2),
        pool_size=_config_value(cfg, "pool_size", 2),
    )
