"""Result contracts and seed-level summaries."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def primary_metric(task_category: str, performance: dict[str, float]) -> tuple[str, float]:
    if task_category.startswith("classification"):
        return "AUC", float(performance["test_auc"])
    return "MSE", float(performance["test_mse"])


def target_partition_diagnostics(
    frame: pd.DataFrame,
    *,
    task_category: str,
    target: str,
    prefix: str,
) -> dict[str, float | int]:
    """Describe target composition without emitting patient identifiers."""

    subset = frame.loc[frame["labname"].eq(target)]
    out: dict[str, float | int] = {
        f"{prefix}_target_rows": int(len(subset)),
        f"{prefix}_target_stays": int(subset["patientunitstayid"].nunique()),
    }
    if task_category.startswith("classification"):
        label = "abnorm" if task_category == "classification-abnorm" else "increased"
        counts = subset[label].astype(int).value_counts()
        out[f"{prefix}_class0_n"] = int(counts.get(0, 0))
        out[f"{prefix}_class1_n"] = int(counts.get(1, 0))
    else:
        values = subset["labresult"].astype(float)
        for name, quantile in (("min", 0.0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1.0)):
            out[f"{prefix}_target_{name}"] = (
                float(values.quantile(quantile)) if len(values) else np.nan
            )
    return out


def write_single_result(result: dict[str, object], path: str | Path) -> None:
    """Write one result atomically so interrupted jobs do not look complete."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame([result]).to_csv(temporary, index=False)
    os.replace(temporary, path)


def summarize_seed_results(
    detail: pd.DataFrame,
    *,
    expected_n_seeds: int,
) -> pd.DataFrame:
    """Compute seed-level mean, sample SD, minimum, and maximum."""

    expected_n_seeds = int(expected_n_seeds)
    if expected_n_seeds < 2:
        raise ValueError("At least two seeds are required to compute sample SD.")

    group_columns = [
        "task_category",
        "kidney_failure",
        "target",
        "source",
        "model",
        "metric",
    ]
    summary = (
        detail.groupby(group_columns, dropna=False)["value"]
        .agg(
            n_seeds="count",
            mean_test_score="mean",
            seed_SD=lambda values: values.std(ddof=1),
            seed_min="min",
            seed_max="max",
        )
        .reset_index()
    )

    complete = summary["n_seeds"].eq(expected_n_seeds)
    if not complete.all():
        bad = summary.loc[~complete, group_columns + ["n_seeds"]]
        raise RuntimeError(
            "Seed summary is incomplete; every condition must contain "
            f"{expected_n_seeds} runs.\n"
            + bad.to_string(index=False)
        )
    return summary
