"""Validate and summarize a frozen seeded-baseline experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


IDENTITY_COLUMNS = [
    "task_category",
    "kidney_failure",
    "target",
    "model",
    "split_seed",
    "training_seed",
]


def expected_models(task_category: str) -> set[str]:
    linear_model = (
        "logistic_regression"
        if "classification" in task_category
        else "lasso_regression"
    )
    return {
        "rnn_no_transfer",
        "cnn",
        "transformer",
        "neural_network",
        linear_model,
        "random_forest",
        "svm",
        "adaboost",
    }


def load_and_validate(run_dir: Path, matrix_path: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No baseline CSV files found in {run_dir}")
    detail = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    matrix = pd.read_csv(matrix_path)

    if matrix["job_index"].duplicated().any():
        raise RuntimeError("Baseline matrix contains duplicate job_index values.")
    if detail.duplicated(IDENTITY_COLUMNS).any():
        raise RuntimeError("Duplicate baseline condition/seed/model rows detected.")
    if len(detail) != len(matrix) * 8:
        raise RuntimeError(
            f"Expected {len(matrix) * 8} result rows, found {len(detail)}."
        )

    expected_design = matrix[
        [
            "job_index",
            "task_category",
            "kidney_failure",
            "target",
            "replicate_seed",
            "split_seed",
            "training_seed",
        ]
    ].copy()
    checked = detail.merge(
        expected_design,
        on="job_index",
        how="left",
        suffixes=("", "_matrix"),
        validate="many_to_one",
    )
    if checked["training_seed_matrix"].isna().any():
        raise RuntimeError("A baseline result refers to an unknown job_index.")
    for column in (
        "replicate_seed",
        "split_seed",
        "training_seed",
    ):
        if not checked[column].astype(int).eq(
            checked[f"{column}_matrix"].astype(int)
        ).all():
            raise RuntimeError(f"Result {column} does not match the matrix.")
    for column in ("task_category", "target"):
        if not checked[column].astype(str).eq(
            checked[f"{column}_matrix"].astype(str)
        ).all():
            raise RuntimeError(f"Result {column} does not match the matrix.")
    if not checked["kidney_failure"].astype(str).str.lower().eq(
        checked["kidney_failure_matrix"].astype(str).str.lower()
    ).all():
        raise RuntimeError("Result kidney_failure does not match the matrix.")

    per_job = detail.groupby("job_index")["model"].agg(lambda x: set(x))
    for job_index, models in per_job.items():
        task_category = str(
            matrix.loc[matrix["job_index"].eq(job_index), "task_category"].iloc[0]
        )
        if models != expected_models(task_category):
            raise RuntimeError(
                f"job_index={job_index} has incorrect models: {sorted(models)}"
            )

    condition_columns = ["task_category", "kidney_failure", "target", "model"]
    condition_counts = detail.groupby(condition_columns).size()
    expected_runs = int(
        matrix.groupby(["task_category", "kidney_failure", "target"])
        .size()
        .iloc[0]
    )
    if not condition_counts.eq(expected_runs).all():
        raise RuntimeError(
            "Every condition/model must contain the same number of frozen runs."
        )
    return detail.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "task_category",
        "kidney_failure",
        "target",
        "model",
        "metric",
    ]
    return (
        detail.groupby(group_columns, as_index=False)
        .agg(
            n_runs=("value", "count"),
            mean_test_score=("value", "mean"),
            run_SD=("value", "std"),
            run_min=("value", "min"),
            run_max=("value", "max"),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--detail-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()

    detail = load_and_validate(args.run_dir, args.matrix)
    summary = summarize(detail)
    args.detail_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.detail_output, index=False)
    summary.to_csv(args.summary_output, index=False)
    print(f"Validated {len(detail)} baseline rows and {len(summary)} summaries.")


if __name__ == "__main__":
    main()
