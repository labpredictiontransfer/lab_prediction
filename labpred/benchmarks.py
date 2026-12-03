"""All benchmark model definitions and fitting helpers in one module.

The proposed transfer method does not import this file. That separation makes
it impossible for benchmark code to alter the proposed method's training path.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from torch import nn


def _valid_time_mask(
    lengths: torch.Tensor,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    lengths = lengths.long().to(device).clamp(min=1, max=max_length)
    steps = torch.arange(max_length, device=device).unsqueeze(0)
    return steps < lengths.unsqueeze(1)


class TemporalCNN(nn.Module):
    def __init__(
        self,
        *,
        sequence_input_dim: int,
        tabular_input_dim: int,
        task_category: str,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.task_category = task_category
        self.convolution = nn.Sequential(
            nn.Conv1d(sequence_input_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + tabular_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        time_series: torch.Tensor,
        lengths: torch.Tensor,
        tabular: torch.Tensor,
    ) -> torch.Tensor:
        mask = _valid_time_mask(lengths, time_series.size(1), time_series.device)
        time_series = time_series * mask.unsqueeze(-1).to(time_series.dtype)
        encoded = self.convolution(time_series.transpose(1, 2)).transpose(1, 2)
        mask_float = mask.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(
            min=1.0
        )
        output = self.head(torch.cat([pooled, tabular], dim=1)).flatten()
        if "classification" in self.task_category:
            output = torch.sigmoid(output)
        return output


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, model_dim: int, max_length: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, model_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / model_dim)
        )
        encoding = torch.zeros(max_length, model_dim)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.encoding[:, : inputs.size(1), :]


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        *,
        sequence_input_dim: int,
        tabular_input_dim: int,
        task_category: str,
        hidden_dim: int = 64,
        model_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        feedforward_dim: int = 128,
    ) -> None:
        super().__init__()
        self.task_category = task_category
        self.input_projection = nn.Linear(sequence_input_dim, model_dim)
        self.position = SinusoidalPositionEncoding(model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.3,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Linear(model_dim + tabular_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        time_series: torch.Tensor,
        lengths: torch.Tensor,
        tabular: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = _valid_time_mask(
            lengths, time_series.size(1), time_series.device
        )
        encoded = self.position(self.input_projection(time_series))
        encoded = self.encoder(encoded, src_key_padding_mask=~valid_mask)
        encoded_length = encoded.size(1)
        if int(lengths.max().detach().cpu()) > encoded_length:
            raise RuntimeError("Transformer output is shorter than a valid sequence.")
        encoded_mask = _valid_time_mask(lengths, encoded_length, encoded.device)
        mask_float = encoded_mask.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(
            min=1.0
        )
        output = self.head(torch.cat([pooled, tabular], dim=1)).flatten()
        if "classification" in self.task_category:
            output = torch.sigmoid(output)
        return output


def build_deep_benchmark(
    name: str,
    *,
    sequence_input_dim: int,
    tabular_input_dim: int,
    task_category: str,
) -> nn.Module:
    arguments = {
        "sequence_input_dim": sequence_input_dim,
        "tabular_input_dim": tabular_input_dim,
        "task_category": task_category,
    }
    if name == "cnn":
        return TemporalCNN(**arguments)
    if name == "transformer":
        return TemporalTransformer(**arguments)
    raise ValueError(f"Unknown deep benchmark: {name}")


def train_deep_benchmark(
    model: nn.Module,
    loader,
    *,
    task_category: str,
    device: str | torch.device,
    epochs: int = 64,
    learning_rate: float = 1e-3,
) -> float:
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.BCELoss() if "classification" in task_category else nn.MSELoss()
    final_losses: list[float] = []
    for _ in range(epochs):
        final_losses = []
        for time_series, lengths, tabular, target in loader:
            time_series = time_series.to(device=device, dtype=torch.float32)
            lengths = lengths.to(device=device)
            tabular = tabular.to(device=device, dtype=torch.float32)
            target = target.to(device=device, dtype=torch.float32)
            optimizer.zero_grad()
            loss = loss_function(model(time_series, lengths, tabular), target)
            loss.backward()
            optimizer.step()
            final_losses.append(float(loss.detach().cpu()))
    if not final_losses:
        raise RuntimeError("Deep benchmark training loader was empty.")
    return float(np.mean(final_losses))


def evaluate_deep_benchmark(
    model: nn.Module,
    loader,
    *,
    task_category: str,
    device: str | torch.device,
) -> dict[str, float]:
    model.to(device)
    model.eval()
    targets: list[float] = []
    predictions: list[float] = []
    with torch.no_grad():
        for time_series, lengths, tabular, target in loader:
            prediction = model(
                time_series.to(device=device, dtype=torch.float32),
                lengths.to(device=device),
                tabular.to(device=device, dtype=torch.float32),
            )
            targets.extend(target.cpu().numpy().reshape(-1))
            predictions.extend(prediction.cpu().numpy().reshape(-1))
    y = np.asarray(targets, dtype=float)
    prediction = np.asarray(predictions, dtype=float)
    if "classification" in task_category:
        if len(np.unique(y.astype(int))) != 2:
            raise RuntimeError("Held-out benchmark fold has only one class.")
        return {"auc": float(roc_auc_score(y, prediction))}
    return {"mse": float(mean_squared_error(y, prediction))}


def make_tabular_benchmarks(task_category: str, seed: int) -> dict[str, object]:
    if "classification" in task_category:
        return {
            "neural_network": MLPClassifier(
                hidden_layer_sizes=(32, 16),
                learning_rate_init=1e-4,
                solver="adam",
                batch_size=32,
                max_iter=3000,
                early_stopping=True,
                random_state=seed,
            ),
            "logistic_regression": LogisticRegression(
                C=1.0,
                penalty="l2",
                solver="saga",
                max_iter=8000,
                class_weight="balanced",
                random_state=seed,
            ),
            "random_forest": RandomForestClassifier(
                max_depth=8,
                n_estimators=800,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            "svm": SVC(C=1.0, kernel="rbf", class_weight="balanced"),
            "adaboost": AdaBoostClassifier(
                n_estimators=200, learning_rate=1.0, random_state=seed
            ),
        }
    return {
        "neural_network": MLPRegressor(
            hidden_layer_sizes=(32, 16),
            learning_rate_init=1e-4,
            solver="adam",
            batch_size=32,
            max_iter=3000,
            early_stopping=True,
            random_state=seed,
        ),
        "lasso_regression": Lasso(alpha=0.1, max_iter=8000),
        "random_forest": RandomForestRegressor(
            max_depth=8, n_estimators=800, random_state=seed, n_jobs=-1
        ),
        "svm": SVR(C=1.0, kernel="rbf"),
        "adaboost": AdaBoostRegressor(
            n_estimators=200, learning_rate=1.0, random_state=seed
        ),
    }


def evaluate_tabular_benchmark(
    model: object,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    task_category: str,
) -> dict[str, float]:
    model.fit(x_train, y_train)
    if "classification" in task_category:
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(x_test)[:, 1]
        elif hasattr(model, "decision_function"):
            score = model.decision_function(x_test)
        else:
            raise RuntimeError("Classifier has no continuous score for AUC.")
        return {"auc": float(roc_auc_score(y_test, score))}
    prediction = model.predict(x_test)
    return {"mse": float(mean_squared_error(y_test, prediction))}


def target_only_rnn_config(
    *,
    task_category: str,
    kidney_failure: bool,
    target: str,
    outer_fold: int,
    regression_config_path: str | Path,
) -> dict[str, int | float]:
    """Return the already-fixed architecture for the no-transfer RNN."""

    if task_category != "regression":
        return {
            "rnn_hidden_dim": 64,
            "rnn_num_layers": 2,
            "fcn_hidden_dim": 64,
            "epochs": 64,
            "learning_rate": 1e-4,
        }
    frame = pd.read_csv(regression_config_path)
    selected = frame.loc[
        frame["outer_fold"].astype(int).eq(int(outer_fold))
        & frame["kidney_failure"]
        .astype(str)
        .str.lower()
        .eq(str(bool(kidney_failure)).lower())
        & frame["target"].eq(target)
    ]
    columns = [
        "rnn_hidden_dim",
        "rnn_num_layers",
        "fcn_hidden_dim",
        "lr",
        "finetune_epoch",
    ]
    unique = selected[columns].drop_duplicates()
    if len(unique) != 1:
        raise RuntimeError(
            "Regression matrix must contain one common target-only RNN "
            "configuration across the four sources."
        )
    row = unique.iloc[0]
    return {
        "rnn_hidden_dim": int(row["rnn_hidden_dim"]),
        "rnn_num_layers": int(row["rnn_num_layers"]),
        "fcn_hidden_dim": int(row["fcn_hidden_dim"]),
        "epochs": int(row["finetune_epoch"]),
        "learning_rate": float(row["lr"]),
    }

