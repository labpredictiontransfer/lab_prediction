from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labpred.benchmarks import TemporalCNN, TemporalTransformer  # noqa: E402
from labpred.transfer_model import TransferRNN  # noqa: E402


class ModelContractTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261201)
        self.time_series = torch.randn(5, 7, 25)
        self.lengths = torch.tensor([7, 6, 5, 4, 3])
        self.tabular = torch.randn(5, 4)

    def test_transfer_classification_shape_and_range(self) -> None:
        model = TransferRNN(
            rnn_input_dim=25,
            rnn_hidden_dim=8,
            rnn_num_layers=2,
            fcn_hidden_dim=6,
            tabular_input_dim=4,
            task_category="classification-abnorm",
        ).eval()
        output = model(self.time_series, self.lengths, self.tabular)
        self.assertEqual(tuple(output.shape), (5,))
        self.assertTrue(torch.all((output >= 0) & (output <= 1)))

    def test_transfer_regression_shape(self) -> None:
        model = TransferRNN(
            rnn_input_dim=25,
            rnn_hidden_dim=8,
            rnn_num_layers=2,
            fcn_hidden_dim=6,
            tabular_input_dim=4,
            task_category="regression",
        ).eval()
        output = model(self.time_series, self.lengths, self.tabular)
        self.assertEqual(tuple(output.shape), (5,))

    def test_fine_tuning_freezes_only_the_encoder(self) -> None:
        model = TransferRNN(
            rnn_input_dim=25,
            rnn_hidden_dim=8,
            rnn_num_layers=2,
            fcn_hidden_dim=6,
            tabular_input_dim=4,
            task_category="regression",
        )
        model.freeze_encoder()
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, "classifier" in name, name)

    def test_deep_baselines_return_one_value_per_observation(self) -> None:
        models = (
            TemporalCNN(
                sequence_input_dim=25,
                tabular_input_dim=4,
                task_category="regression",
            ),
            TemporalTransformer(
                sequence_input_dim=25,
                tabular_input_dim=4,
                task_category="regression",
            ),
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                output = model.eval()(
                    self.time_series,
                    self.lengths,
                    self.tabular,
                )
                self.assertEqual(tuple(output.shape), (5,))


if __name__ == "__main__":
    unittest.main()

