"""Generate and freeze random seeds for the stability experiment."""

from __future__ import annotations

import argparse
import random
from collections.abc import Collection
from pathlib import Path

import pandas as pd

from labpred.constants import SMALL_LABS, TASK_CATEGORIES


def build_matrix(
    n_training_seeds: int,
    training_seeds_per_data_group: int,
    *,
    excluded_seeds: Collection[int] = (),
    generator: random.Random | random.SystemRandom | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Create grouped data seeds and randomized training runs.

    Training seeds in the same data-seed group share one split seed and one
    source-sampling seed. Both data-related seeds change between groups.
    """

    n_training_seeds = int(n_training_seeds)
    training_seeds_per_data_group = int(training_seeds_per_data_group)
    if n_training_seeds < 2:
        raise ValueError("At least two training seeds are required.")
    if training_seeds_per_data_group < 2:
        raise ValueError(
            "Each data-seed group needs at least two training seeds."
        )
    if n_training_seeds % training_seeds_per_data_group != 0:
        raise ValueError(
            "The number of training seeds must be divisible by the number "
            "of training seeds per data-seed group."
        )

    n_data_seed_groups = n_training_seeds // training_seeds_per_data_group

    generator = generator or random.SystemRandom()
    excluded = {int(seed) for seed in excluded_seeds}
    required_seed_count = n_training_seeds + 2 * n_data_seed_groups
    all_seeds: list[int] = []
    selected: set[int] = set()
    while len(all_seeds) < required_seed_count:
        candidate = generator.randrange(1, 2**31 - 1)
        if candidate in excluded or candidate in selected:
            continue
        all_seeds.append(candidate)
        selected.add(candidate)
    split_seeds = all_seeds[:n_data_seed_groups]
    source_sampling_seeds = all_seeds[
        n_data_seed_groups : 2 * n_data_seed_groups
    ]
    training_seeds = all_seeds[2 * n_data_seed_groups :]

    rows = []
    job_index = 0
    for task_category in TASK_CATEGORIES:
        for kidney_failure in (True, False):
            for target in SMALL_LABS:
                for training_seed_index, training_seed in enumerate(training_seeds):
                    data_seed_group_index = (
                        training_seed_index // training_seeds_per_data_group
                    )
                    rows.append(
                        {
                            "job_index": job_index,
                            "task_category": task_category,
                            "kidney_failure": kidney_failure,
                            "target": target,
                            "data_seed_group": data_seed_group_index + 1,
                            "training_seed_within_group": (
                                training_seed_index
                                % training_seeds_per_data_group
                            )
                            + 1,
                            "replicate_seed": training_seed,
                            "split_seed": split_seeds[data_seed_group_index],
                            "source_sampling_seed": source_sampling_seeds[
                                data_seed_group_index
                            ],
                            "training_seed": training_seed,
                            "test_fraction": 0.20,
                        }
                    )
                    job_index += 1
    return pd.DataFrame(rows), training_seeds


def load_excluded_seeds(matrix_paths: Collection[Path]) -> set[int]:
    """Collect every historical value stored in a true seed column."""

    excluded: set[int] = set()
    for path in matrix_paths:
        if not path.exists():
            raise FileNotFoundError(f"Excluded-seed matrix does not exist: {path}")
        frame = pd.read_csv(path)
        seed_columns = [
            column
            for column in frame.columns
            if column == "seed" or column.endswith("_seed")
        ]
        for column in seed_columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            excluded.update(values.astype(int).tolist())
    return excluded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n-training-seeds",
        "--n-seeds",
        dest="n_training_seeds",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--training-seeds-per-data-group",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--exclude-matrix",
        type=Path,
        action="append",
        default=[],
        help=(
            "Historical CSV whose seed, *_seed columns must be excluded. "
            "May be provided more than once."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            f"Refusing to replace frozen seed matrix: {args.output}. "
            "Choose a new path if a new design is intentional."
        )
    excluded_seeds = load_excluded_seeds(args.exclude_matrix)
    matrix, training_seeds = build_matrix(
        args.n_training_seeds,
        args.training_seeds_per_data_group,
        excluded_seeds=excluded_seeds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.output, index=False)
    print(f"Wrote {len(matrix)} jobs to {args.output}")
    print(
        f"Excluded {len(excluded_seeds)} historical seed values from "
        f"{len(args.exclude_matrix)} files."
    )

    group_seeds = matrix[
        ["data_seed_group", "split_seed", "source_sampling_seed"]
    ].drop_duplicates()
    print("Data-seed groups:")
    print(
        group_seeds.sort_values("data_seed_group").to_string(index=False)
    )
    print("Training seeds:", ", ".join(map(str, training_seeds)))


if __name__ == "__main__":
    main()

