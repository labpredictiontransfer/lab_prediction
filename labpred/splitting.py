"""ICU-stay-grouped train/test splitting.

This module decides *who* is in train and test. It deliberately performs no
feature fitting, imputation, scaling, sampling, or model training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .constants import LABEL_COLUMN, TASK_CATEGORIES


@dataclass(frozen=True)
class GroupedSplit:
    """One ICU-stay-group-disjoint split before fitted preprocessing."""

    train: pd.DataFrame
    test: pd.DataFrame
    split_seed: int
    fold_index: int

    @property
    def n_train_stays(self) -> int:
        return int(self.train["patientunitstayid"].nunique())

    @property
    def n_test_stays(self) -> int:
        return int(self.test["patientunitstayid"].nunique())


def stratification_labels(df: pd.DataFrame, task_category: str) -> pd.Series:
    """Return the exact labels used by the historical grouped splitter."""

    if task_category not in TASK_CATEGORIES:
        raise ValueError(f"Unknown task category: {task_category}")

    lab = df["labname"].astype(str)
    if task_category == "regression":
        return lab

    label_col = LABEL_COLUMN[task_category]
    return lab + df[label_col].astype(int).astype(str)


def _assert_group_disjoint(train: pd.DataFrame, test: pd.DataFrame) -> None:
    overlap = set(train["patientunitstayid"]) & set(test["patientunitstayid"])
    if overlap:
        raise RuntimeError(
            f"ICU-stay leakage: {len(overlap)} stays occur in train and test."
        )


def repeated_holdout_split(
    df: pd.DataFrame,
    task_category: str,
    split_seed: int,
) -> GroupedSplit:
    """Create one reproducible grouped 80/20 split.

    ``StratifiedGroupKFold`` with five partitions is used as a grouped,
    stratified holdout generator. Only partition 0 is evaluated; this is not
    five-fold cross-validation and performs no hyperparameter selection.
    """

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=int(split_seed),
    )
    train_idx, test_idx = next(
        splitter.split(
            df,
            stratification_labels(df, task_category),
            groups=df["patientunitstayid"],
        )
    )
    train = df.iloc[train_idx].reset_index(drop=True).copy()
    test = df.iloc[test_idx].reset_index(drop=True).copy()
    _assert_group_disjoint(train, test)
    return GroupedSplit(train=train, test=test, split_seed=int(split_seed), fold_index=0)


def grouped_five_fold_splits(
    df: pd.DataFrame,
    task_category: str,
    split_seed: int = 0,
) -> Iterator[GroupedSplit]:
    """Yield the five historical outer folds for final-model evaluation.

    This function is separate from :func:`repeated_holdout_split` so a caller
    cannot accidentally turn the training-seed stability analysis into tuning CV.
    """

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=int(split_seed),
    )
    for fold_index, (train_idx, test_idx) in enumerate(
        splitter.split(
            df,
            stratification_labels(df, task_category),
            groups=df["patientunitstayid"],
        )
    ):
        train = df.iloc[train_idx].reset_index(drop=True).copy()
        test = df.iloc[test_idx].reset_index(drop=True).copy()
        _assert_group_disjoint(train, test)
        yield GroupedSplit(
            train=train,
            test=test,
            split_seed=int(split_seed),
            fold_index=fold_index,
        )


def grouped_outer_split(
    df: pd.DataFrame,
    task_category: str,
    fold_index: int,
    split_seed: int = 0,
) -> GroupedSplit:
    """Construct only the requested outer fold, avoiding five full copies."""

    if int(fold_index) not in range(5):
        raise ValueError(f"fold_index must be 0-4, got {fold_index}")
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=int(split_seed),
    )
    for current_fold, (train_idx, test_idx) in enumerate(
        splitter.split(
            df,
            stratification_labels(df, task_category),
            groups=df["patientunitstayid"],
        )
    ):
        if current_fold != int(fold_index):
            continue
        train = df.iloc[train_idx].reset_index(drop=True).copy()
        test = df.iloc[test_idx].reset_index(drop=True).copy()
        _assert_group_disjoint(train, test)
        return GroupedSplit(
            train=train,
            test=test,
            split_seed=int(split_seed),
            fold_index=current_fold,
        )
    raise RuntimeError(f"Could not construct outer fold {fold_index}.")

