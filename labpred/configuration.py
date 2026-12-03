"""Read and validate frozen experiment configurations; never tune them."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .constants import SOURCES


@dataclass(frozen=True)
class TransferConfig:
    task_category: str
    kidney_failure: bool
    target: str
    source: str
    num_large_samples: int
    rnn_hidden_dim: int
    rnn_num_layers: int
    fcn_hidden_dim: int
    learning_rate: float
    pretrain_epochs: int
    finetune_epochs: int

    @classmethod
    def from_row(cls, row: pd.Series) -> "TransferConfig":
        return cls(
            task_category=str(row["task_category"]),
            kidney_failure=str(row["kidney_failure"]).lower() == "true",
            target=str(row["target"]),
            source=str(row["source"]),
            num_large_samples=int(row["num_large_samples"]),
            rnn_hidden_dim=int(row["rnn_hidden_dim"]),
            rnn_num_layers=int(row["rnn_num_layers"]),
            fcn_hidden_dim=int(row["fcn_hidden_dim"]),
            learning_rate=float(row["lr"]),
            pretrain_epochs=int(row["pretrain_epoch"]),
            finetune_epochs=int(row["finetune_epoch"]),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_fixed_transfer_configs(
    *,
    task_category: str,
    kidney_failure: bool,
    target: str,
    frozen_classification_configs: str | Path,
    frozen_regression_configs: str | Path,
) -> tuple[dict[str, TransferConfig], str]:
    """Load exactly one already-selected configuration per source lab."""

    if task_category == "regression":
        frame = pd.read_csv(frozen_regression_configs)
        frame = frame.loc[frame["outer_fold"].eq(0)].copy()
        identifier = "regression_final_f3_matrix.csv:outer_fold=0"
    else:
        frame = pd.read_csv(frozen_classification_configs)
        identifier = "frozen_transfer_configs_final.csv"

    selected = frame.loc[
        frame["task_category"].eq(task_category)
        & frame["kidney_failure"]
        .astype(str)
        .str.lower()
        .eq(str(bool(kidney_failure)).lower())
        & frame["target"].eq(target)
    ].copy()
    if len(selected) != len(SOURCES) or set(selected["source"]) != set(SOURCES):
        raise RuntimeError(
            "Frozen configuration error: expected exactly one row for each of "
            f"{list(SOURCES)}, found {len(selected)} rows."
        )

    configs = {
        str(row["source"]): TransferConfig.from_row(row)
        for _, row in selected.iterrows()
    }
    return configs, identifier


def load_condition_transfer_configs(
    *,
    task_category: str,
    kidney_failure: bool,
    target: str,
    configs_path: str | Path,
) -> tuple[dict[str, TransferConfig], str]:
    """Load the four frozen source rows for a final outer-fold condition."""

    path = Path(configs_path)
    frame = pd.read_csv(path)
    selected = frame.loc[
        frame["task_category"].eq(task_category)
        & frame["kidney_failure"]
        .astype(str)
        .str.lower()
        .eq(str(bool(kidney_failure)).lower())
        & frame["target"].eq(target)
    ].copy()
    if len(selected) != len(SOURCES) or set(selected["source"]) != set(SOURCES):
        raise RuntimeError(
            "Frozen configuration error: expected exactly one row per source "
            f"for {task_category}/{kidney_failure}/{target}; found {len(selected)}."
        )
    return (
        {
            str(row["source"]): TransferConfig.from_row(row)
            for _, row in selected.iterrows()
        },
        path.name,
    )

