"""Validate and summarize completed seed-stability run files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from labpred.constants import SOURCES
from labpred.evaluation import summarize_seed_results


IDENTITY_COLUMNS = [
    "task_category",
    "kidney_failure",
    "target",
    "source",
    "replicate_seed",
]

MATRIX_DESIGN_COLUMNS = [
    "job_index",
    "data_seed_group",
    "training_seed_within_group",
    "replicate_seed",
    "split_seed",
    "source_sampling_seed",
    "training_seed",
]


def load_and_validate(run_dir: Path, matrix_path: Path) -> tuple[pd.DataFrame, int]:
    files = sorted(run_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No run CSV files found in {run_dir}")
    detail = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    duplicates = detail.duplicated(IDENTITY_COLUMNS, keep=False)
    if duplicates.any():
        raise RuntimeError(
            "Duplicate condition/seed results detected:\n"
            + detail.loc[duplicates, IDENTITY_COLUMNS].to_string(index=False)
        )

    matrix = pd.read_csv(matrix_path)
    missing_matrix_columns = sorted(set(MATRIX_DESIGN_COLUMNS) - set(matrix.columns))
    missing_detail_columns = sorted(set(MATRIX_DESIGN_COLUMNS) - set(detail.columns))
    if missing_matrix_columns or missing_detail_columns:
        raise RuntimeError(
            "Grouped-seed design columns are missing: "
            f"matrix={missing_matrix_columns}, detail={missing_detail_columns}"
        )

    expected_n_seeds = int(matrix["replicate_seed"].astype(int).nunique())
    if expected_n_seeds < 2:
        raise RuntimeError("The frozen matrix must contain at least two seeds.")

    matrix_condition_counts = matrix.groupby(
        ["task_category", "kidney_failure", "target"]
    )["replicate_seed"].nunique()
    if not matrix_condition_counts.eq(expected_n_seeds).all():
        raise RuntimeError(
            "The frozen matrix does not contain the same seeds for every condition."
        )

    group_mapping = matrix[
        ["data_seed_group", "split_seed", "source_sampling_seed"]
    ].drop_duplicates()
    n_data_seed_groups = int(matrix["data_seed_group"].nunique())
    if len(group_mapping) != n_data_seed_groups:
        raise RuntimeError(
            "Each data-seed group must map to exactly one split seed and one "
            "source-sampling seed."
        )

    group_sizes = matrix.groupby(
        ["task_category", "kidney_failure", "target", "data_seed_group"]
    )["training_seed"].nunique()
    if group_sizes.nunique() != 1:
        raise RuntimeError(
            "Every condition/data-seed group must contain the same number of "
            "training seeds."
        )

    expected = len(matrix) * len(SOURCES)
    if len(detail) != expected:
        raise RuntimeError(f"Expected {expected} result rows, found {len(detail)}.")
    expected_seeds = set(matrix["replicate_seed"].astype(int))
    actual_seeds = set(detail["replicate_seed"].astype(int))
    if actual_seeds != expected_seeds:
        raise RuntimeError(
            f"Result seeds do not match frozen matrix: expected={sorted(expected_seeds)}, "
            f"actual={sorted(actual_seeds)}"
        )

    expected_design = matrix[MATRIX_DESIGN_COLUMNS].copy()
    expected_design = expected_design.rename(
        columns={
            column: f"{column}_matrix"
            for column in MATRIX_DESIGN_COLUMNS
            if column != "job_index"
        }
    )
    checked = detail.merge(
        expected_design,
        on="job_index",
        how="left",
        validate="many_to_one",
    )
    if checked["replicate_seed_matrix"].isna().any():
        raise RuntimeError("A result row refers to a job_index absent from the matrix.")
    for column in MATRIX_DESIGN_COLUMNS[1:]:
        expected_column = f"{column}_matrix"
        if not checked[column].astype(int).eq(checked[expected_column].astype(int)).all():
            raise RuntimeError(
                f"Result column {column!r} does not match the frozen matrix."
            )
    return (
        detail.sort_values(IDENTITY_COLUMNS).reset_index(drop=True),
        expected_n_seeds,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--detail-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()

    detail, expected_n_seeds = load_and_validate(
        args.run_dir,
        args.matrix,
    )
    summary = summarize_seed_results(
        detail,
        expected_n_seeds=expected_n_seeds,
    )
    args.detail_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.detail_output, index=False)
    summary.to_csv(args.summary_output, index=False)
    print(f"Validated {len(detail)} detail rows and {len(summary)} conditions.")


if __name__ == "__main__":
    main()

