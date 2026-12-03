"""The proposed transfer-learning model architecture only."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


class _LegacyCompatibleLSTM(nn.LSTM):
    """Match the historical project's thin ``MetaLSTM`` call path."""

    def forward(self, inputs, hx=None):
        return super().forward(inputs, hx)


class _LegacyCompatibleLinear(nn.Linear):
    """Match historical ``MetaLinear`` when no meta-parameters are supplied."""

    def forward(self, inputs):
        return functional.linear(inputs, self.weight, self.bias)


class TransferRNN(nn.Module):
    """LSTM encoder plus a two-layer prediction head.

    This is the same architecture used by the legacy ``RNNLSTM`` class. Native
    PyTorch layers replace ``torchmeta`` layers because this experiment never
    supplies alternate meta-parameters or performs meta-gradient updates.
    """

    def __init__(
        self,
        *,
        rnn_input_dim: int,
        rnn_hidden_dim: int,
        rnn_num_layers: int,
        fcn_hidden_dim: int,
        tabular_input_dim: int | None,
        task_category: str,
    ) -> None:
        super().__init__()
        self.task_category = task_category
        self.rnn_hidden_dim = int(rnn_hidden_dim)
        self.rnn = _LegacyCompatibleLSTM(
            input_size=int(rnn_input_dim),
            hidden_size=int(rnn_hidden_dim),
            num_layers=int(rnn_num_layers),
            batch_first=True,
            dropout=0.3,
        )
        head_input_dim = int(rnn_hidden_dim)
        if tabular_input_dim is not None:
            head_input_dim += int(tabular_input_dim)
        self.classifier_layer1 = _LegacyCompatibleLinear(
            head_input_dim, int(fcn_hidden_dim)
        )
        self.dropout = nn.Dropout(p=0.5)
        self.classifier_layer3 = _LegacyCompatibleLinear(int(fcn_hidden_dim), 1)

    def forward(
        self,
        time_series: torch.Tensor,
        lengths: torch.Tensor,
        tabular: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            time_series,
            lengths.cpu(),
            enforce_sorted=False,
            batch_first=True,
        )
        packed_output, _ = self.rnn(packed)
        padded, unpacked_lengths = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
        )
        last_index = (
            unpacked_lengths.subtract(1)
            .unsqueeze(-1)
            .repeat(1, padded.size(-1))
            .unsqueeze(1)
            .to(padded.device)
        )
        encoded = torch.gather(padded, 1, last_index).squeeze(1)

        if tabular is not None:
            encoded = torch.cat((encoded, tabular), dim=1)
        output = self.classifier_layer1(encoded)
        output = self.dropout(output)
        output = self.classifier_layer3(output).flatten()
        if "classification" in self.task_category:
            output = torch.sigmoid(output)
        return output

    def freeze_encoder(self) -> None:
        """Train only layers whose historical names contain ``classifier``."""

        for name, parameter in self.named_parameters():
            parameter.requires_grad = "classifier" in name

    def unfreeze_all(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = True

