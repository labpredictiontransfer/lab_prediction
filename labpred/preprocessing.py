"""Data loading and leakage-safe preprocessing for all study models.

Every transform that learns from values is fit on training data only. The
module accepts an explicit data directory; no result depends on the caller's
current working directory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .constants import LABEL_COLUMN, LARGE_LABS, SMALL_LABS, TASK_CATEGORIES


APACHE_CATEGORICAL = (
    "gender",
    "teachtype",
    "region",
    "admitsource",
    "meds",
    "verbal",
    "motor",
    "eyes",
    "thrombolytics",
    "aids",
    "hepaticfailure",
    "lymphoma",
    "metastaticcancer",
    "leukemia",
    "immunosuppression",
    "cirrhosis",
    "electivesurgery",
    "activetx",
    "readmit",
    "ima",
    "midur",
    "ventday1",
    "oobventday1",
    "oobintubday1",
    "diabetes",
    "managementsystem",
    "var03hspxlos",
    "amilocation",
    "day1meds",
    "day1verbal",
    "day1motor",
    "day1eyes",
)

APACHE_NUMERIC = (
    "sicuday",
    "saps3day1",
    "saps3today",
    "saps3yesterday",
    "bedcount",
    "graftcount",
    "age",
    "pao2",
    "fio2",
    "creatinine",
    "visitnumber",
    "day1pao2",
    "day1fio2",
    "ejectfx",
)


@dataclass(frozen=True)
class DataPaths:
    """Locations of private input files under one explicit data directory."""

    data_dir: Path

    @classmethod
    def from_directory(cls, data_dir: str | Path) -> "DataPaths":
        return cls(Path(data_dir).expanduser().resolve())

    @property
    def apache(self) -> Path:
        return self.data_dir / "apachePredVar.csv"

    @property
    def lab_features(self) -> Path:
        return self.data_dir / "tmp" / "labHF_features.csv"

    @property
    def labels(self) -> Path:
        return self.data_dir / "tmp" / "labHF_labeled.csv"

    @property
    def vital_time_series(self) -> Path:
        return self.data_dir / "tmp" / "vitalPeriodicHF_ts_features_1day.csv"

    @property
    def vital_statistics(self) -> Path:
        return self.data_dir / "tmp" / "vitalPeriodicHF_stat_features.csv"

    def require_for_transfer(self) -> None:
        missing = [
            path
            for path in (self.apache, self.lab_features, self.labels, self.vital_time_series)
            if not path.is_file()
        ]
        if missing:
            joined = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(f"Required private input files are missing:\n{joined}")

    def require_for_benchmarks(self) -> None:
        self.require_for_transfer()
        if not self.vital_statistics.is_file():
            raise FileNotFoundError(
                "Tabular benchmarks additionally require:\n"
                f"  - {self.vital_statistics}"
            )


@dataclass
class PreprocessingAudit:
    """Compact, serializable record of what was learned from a split."""

    raw_train_rows: int
    raw_test_rows: int
    post_target_train_rows: int
    post_target_test_rows: int
    kept_lab_features: list[str] = field(default_factory=list)
    dropped_lab_features: list[str] = field(default_factory=list)
    all_nan_train_features: list[str] = field(default_factory=list)
    regression_bounds: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreparedSplit:
    train: tuple[pd.DataFrame, pd.DataFrame]
    test: tuple[pd.DataFrame, pd.DataFrame]
    audit: PreprocessingAudit


def _require_task(task_category: str) -> None:
    if task_category not in TASK_CATEGORIES:
        raise ValueError(f"Unknown task category: {task_category}")


def raw_lab_feature_columns(paths: DataPaths) -> list[str]:
    columns = pd.read_csv(paths.lab_features, nrows=0).columns.tolist()
    return [column for column in columns if column not in {"patientunitstayid", "labid"}]


def load_apache_features(paths: DataPaths) -> pd.DataFrame:
    apache = pd.read_csv(paths.apache)
    useful = list(APACHE_CATEGORICAL) + list(APACHE_NUMERIC) + ["patientunitstayid"]
    missing = sorted(set(useful) - set(apache.columns))
    if missing:
        raise RuntimeError(f"APACHE file is missing columns: {missing}")
    apache = pd.get_dummies(apache[useful], columns=list(APACHE_CATEGORICAL))
    apache[list(APACHE_NUMERIC)] = apache[list(APACHE_NUMERIC)].replace(-1, np.nan)
    return apache


def load_lab_features(paths: DataPaths) -> pd.DataFrame:
    features = pd.read_csv(paths.lab_features).set_index(["patientunitstayid", "labid"])
    missing_indicators = features.isna().astype(float)
    missing_indicators.columns = [f"{column}_isna" for column in features.columns]
    return pd.concat([features, missing_indicators], axis=1)


def _padded_event_array(group: pd.DataFrame, max_window: int) -> np.ndarray:
    values = group.values
    if len(group) > max_window:
        raise RuntimeError(
            f"An event contains {len(group)} rows but max_window is {max_window}."
        )
    return np.pad(
        values,
        pad_width=((0, max_window - len(group)), (0, 0)),
        mode="constant",
        constant_values=0,
    ).astype(float)


def load_vital_time_series(paths: DataPaths) -> pd.DataFrame:
    """Create the historical 25-channel padded event representation."""

    vital = pd.read_csv(paths.vital_time_series)
    max_window = int(vital["window"].max()) + 1
    vital = vital.set_index(["patientunitstayid", "labid", "window"])
    missing_indicators = vital.isna().astype(float)
    missing_indicators.columns = [f"{column}_isna" for column in vital.columns]
    labeled = pd.concat([vital, missing_indicators], axis=1)

    # Forward fill stays inside one event; residual NaN is handled after split.
    labeled = (
        labeled.sort_index()
        .groupby(["patientunitstayid", "labid"])
        .ffill()
        .reset_index()
    )

    rows: list[dict[str, Any]] = []
    for (stay_id, lab_id), group in labeled.groupby(
        ["patientunitstayid", "labid"], sort=True
    ):
        event = group.drop(columns=["patientunitstayid", "labid"])
        array = _padded_event_array(event, max_window)
        rows.append(
            {
                "patientunitstayid": stay_id,
                "labid": lab_id,
                "vitalsigntimeseries": array,
                # Preserve the legacy definition: channel 0 is window.
                "timeserieslength": int(array[:, 0].max()) + 1,
            }
        )

    output = pd.DataFrame(rows).set_index(["patientunitstayid", "labid"])
    if len(output):
        width = output.iloc[0]["vitalsigntimeseries"].shape[1]
        if width != 25:
            raise RuntimeError(f"Unexpected RNN input width: {width}; expected 25.")
    return output


def build_feature_table(
    paths: DataPaths,
    *,
    use_vital_time_series: bool = True,
    use_tabular_features: bool = True,
) -> pd.DataFrame:
    """Load event-level features without fitting population statistics."""

    if use_vital_time_series:
        vital = load_vital_time_series(paths).reset_index()
    else:
        vital = pd.read_csv(paths.vital_statistics)

    feature_table = vital
    if use_tabular_features:
        feature_table = feature_table.merge(
            load_apache_features(paths),
            how="inner",
            on="patientunitstayid",
        )
        feature_table = feature_table.merge(
            load_lab_features(paths).reset_index(),
            how="inner",
            on=["patientunitstayid", "labid"],
        )
    return feature_table.set_index(["patientunitstayid", "labid"])


def load_labels(paths: DataPaths, task_category: str) -> pd.DataFrame:
    """Build one task's labels, including same-lab direction labels."""

    _require_task(task_category)
    labels = pd.read_csv(paths.labels)
    allowed_labs = set(SMALL_LABS) | set(LARGE_LABS) | {"creatinine"}
    labels = labels.loc[labels["labname"].isin(allowed_labs)].copy()
    output_columns = ["labid", "patientunitstayid", "labname", "abnorm", "labresult"]

    if task_category == "classification-increase":
        labels = labels.sort_values(
            ["patientunitstayid", "labname", "labresultoffset", "labid"]
        )
        labels["previous_labresult"] = labels.groupby(
            ["patientunitstayid", "labname"]
        )["labresult"].shift(1)
        labels = labels.dropna(subset=["labresult", "previous_labresult"]).copy()
        labels = labels.loc[
            labels["labresult"].ne(labels["previous_labresult"])
        ].copy()
        labels["increased"] = labels["labresult"].gt(
            labels["previous_labresult"]
        ).astype(float)
        labels = labels.drop(columns=["previous_labresult"])
        output_columns.append("increased")

    if task_category == "classification-abnorm":
        required = ["labid", "patientunitstayid", "labname", "abnorm"]
    elif task_category == "classification-increase":
        required = output_columns
    else:
        required = ["labid", "patientunitstayid", "labname", "abnorm", "labresult"]
    return labels[output_columns].dropna(subset=required)


def merge_features_and_labels(
    features: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    if "patientunitstayid" not in features.columns:
        features = features.reset_index()
    if "patientunitstayid" not in labels.columns:
        labels = labels.reset_index()
    return features.merge(
        labels,
        how="inner",
        on=["labid", "patientunitstayid"],
    )


def filter_kidney_subgroup(
    frame: pd.DataFrame,
    *,
    kidney_failure: bool | None,
    reference_labels: pd.DataFrame,
) -> pd.DataFrame:
    """Apply task-independent kidney membership derived from creatinine."""

    if kidney_failure is None:
        return frame
    creatinine = reference_labels.loc[
        reference_labels["labname"].eq("creatinine")
    ].dropna(subset=["abnorm"])
    all_stays = set(creatinine["patientunitstayid"].unique())
    kidney_stays = set(
        creatinine.loc[creatinine["abnorm"].eq(1), "patientunitstayid"].unique()
    )
    selected = kidney_stays if kidney_failure else all_stays - kidney_stays
    return frame.loc[frame["patientunitstayid"].isin(selected)].copy()


def sample_source_task(
    frame: pd.DataFrame,
    *,
    source: str,
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    source_rows = frame.loc[frame["labname"].eq(source)]
    sampled = source_rows.sample(
        n=int(sample_size),
        replace=len(source_rows) < int(sample_size),
        random_state=int(random_state),
        ignore_index=True,
    )
    other_rows = frame.loc[~frame["labname"].eq(source)]
    return pd.concat([sampled, other_rows], ignore_index=True)


def _unpadded_rows(array: np.ndarray) -> int:
    array = np.asarray(array, dtype=float)
    active = np.any(np.logical_or(array != 0, np.isnan(array)), axis=1)
    indices = np.flatnonzero(active)
    return 1 if len(indices) == 0 else int(indices[-1] + 1)


def _fit_channel_means(frame: pd.DataFrame) -> np.ndarray:
    valid_rows = []
    for array in frame["vitalsigntimeseries"]:
        array = np.asarray(array, dtype=float)
        valid_rows.append(array[: _unpadded_rows(array), :])
    means = np.nanmean(np.vstack(valid_rows), axis=0)
    if np.isnan(means).any():
        bad = np.where(np.isnan(means))[0].tolist()
        raise RuntimeError(f"Undefined training-fold RNN channel means: {bad}")
    return means


def _apply_channel_means(frame: pd.DataFrame, means: np.ndarray) -> pd.DataFrame:
    arrays = []
    for original in frame["vitalsigntimeseries"]:
        array = np.array(original, dtype=float, copy=True)
        n_rows = _unpadded_rows(array)
        valid = array[:n_rows, :]
        missing = np.isnan(valid)
        if missing.any():
            row_index, column_index = np.where(missing)
            valid[row_index, column_index] = means[column_index]
        array[:n_rows, :] = valid
        if np.isnan(array).any():
            raise RuntimeError("Residual NaN remained in an RNN array.")
        arrays.append(array)
    output = frame.copy()
    output["vitalsigntimeseries"] = arrays
    return output


def _fit_transform_regression_targets(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    train = train.copy()
    test = test.copy()
    # Explicit float dtype avoids pandas-version-dependent assignment behavior.
    train["labresult"] = train["labresult"].astype(float)
    test["labresult"] = test["labresult"].astype(float)
    train_keep = pd.Series(True, index=train.index, dtype=bool)
    test_keep = pd.Series(True, index=test.index, dtype=bool)
    bounds: dict[str, tuple[float, float]] = {}

    for lab_name in train["labname"].unique():
        train_mask = train["labname"].eq(lab_name)
        values = train.loc[train_mask, "labresult"].dropna()
        if values.empty:
            raise RuntimeError(f"No training regression outcomes for {lab_name}")
        mean = float(values.mean())
        standard_deviation = float(values.std())
        if pd.isna(standard_deviation) or standard_deviation == 0:
            lower, upper = -np.inf, np.inf
        else:
            lower = mean - 3 * standard_deviation
            upper = mean + 3 * standard_deviation
        bounds[str(lab_name)] = (lower, upper)
        train_keep.loc[train_mask] = train.loc[train_mask, "labresult"].between(
            lower, upper, inclusive="both"
        )
        test_mask = test["labname"].eq(lab_name)
        if test_mask.any():
            test_keep.loc[test_mask] = test.loc[test_mask, "labresult"].between(
                lower, upper, inclusive="both"
            )

    unseen = set(test.loc[test_keep, "labname"]) - set(bounds)
    if unseen:
        raise RuntimeError(f"Regression test labs absent from train: {sorted(unseen)}")

    train = train.loc[train_keep].reset_index(drop=True)
    test = test.loc[test_keep].reset_index(drop=True)
    audit: dict[str, dict[str, float]] = {}
    for lab_name in train["labname"].unique():
        train_mask = train["labname"].eq(lab_name)
        test_mask = test["labname"].eq(lab_name)
        scaler = MinMaxScaler()
        train.loc[train_mask, "labresult"] = scaler.fit_transform(
            train.loc[train_mask, ["labresult"]]
        ).ravel()
        if test_mask.any():
            test.loc[test_mask, "labresult"] = scaler.transform(
                test.loc[test_mask, ["labresult"]]
            ).ravel()
        lower, upper = bounds[str(lab_name)]
        audit[str(lab_name)] = {
            "lower_3sd": float(lower),
            "upper_3sd": float(upper),
            "train_min": float(scaler.data_min_[0]),
            "train_max": float(scaler.data_max_[0]),
        }
    return train, test, audit


def _fit_transform_features(
    train: pd.DataFrame,
    y_train: pd.DataFrame,
    test: pd.DataFrame,
    y_test: pd.DataFrame,
    *,
    all_raw_lab_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    train = train.reset_index(drop=True).copy()
    test = test.reset_index(drop=True).copy()
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    raw_lab_columns = [column for column in all_raw_lab_columns if column in train.columns]
    threshold = 0.20 * len(train)
    kept = [column for column in raw_lab_columns if train[column].notna().sum() >= threshold]
    dropped = [column for column in raw_lab_columns if column not in kept]
    drop_columns = dropped + [
        f"{column}_isna" for column in dropped if f"{column}_isna" in train.columns
    ]
    train = train.drop(columns=drop_columns, errors="ignore")
    test = test.drop(columns=drop_columns, errors="ignore")

    if "vitalsigntimeseries" in train.columns:
        channel_means = _fit_channel_means(train)
        train = _apply_channel_means(train, channel_means)
        test = _apply_channel_means(test, channel_means)
        width = train["vitalsigntimeseries"].iloc[0].shape[1]
        if width != 25:
            raise RuntimeError(f"Unexpected RNN input width: {width}; expected 25.")

    numeric_columns = [
        column
        for column in train.select_dtypes(include=[np.number]).columns
        if column != "timeserieslength"
    ]
    for lab_name in y_train["labname"].unique():
        train_mask = y_train["labname"].eq(lab_name).values
        test_mask = y_test["labname"].eq(lab_name).values
        means = train.loc[train_mask, numeric_columns].mean()
        train.loc[train_mask, numeric_columns] = train.loc[
            train_mask, numeric_columns
        ].fillna(means)
        if test_mask.any():
            test.loc[test_mask, numeric_columns] = test.loc[
                test_mask, numeric_columns
            ].fillna(means)

    global_means = train[numeric_columns].mean()
    all_nan = [column for column in numeric_columns if pd.isna(global_means[column])]
    train = train.drop(columns=all_nan)
    test = test.drop(columns=all_nan)
    numeric_columns = [
        column
        for column in train.select_dtypes(include=[np.number]).columns
        if column != "timeserieslength"
    ]
    global_means = train[numeric_columns].mean()
    train[numeric_columns] = train[numeric_columns].fillna(global_means)
    test[numeric_columns] = test[numeric_columns].fillna(global_means)

    special_columns = [
        column
        for column in ("lastlabresult_target", "lastlababnorm_target")
        if column in train.columns
    ]
    for lab_name in y_train["labname"].unique():
        train_mask = y_train["labname"].eq(lab_name).values
        test_mask = y_test["labname"].eq(lab_name).values
        for column in special_columns:
            scaler = StandardScaler()
            train.loc[train_mask, column] = scaler.fit_transform(
                train.loc[train_mask, [column]]
            ).ravel()
            if test_mask.any():
                test.loc[test_mask, column] = scaler.transform(
                    test.loc[test_mask, [column]]
                ).ravel()

    scale_columns = [column for column in numeric_columns if column not in special_columns]
    if scale_columns:
        scaler = StandardScaler()
        train[scale_columns] = scaler.fit_transform(train[scale_columns])
        test[scale_columns] = scaler.transform(test[scale_columns])

    if train[numeric_columns].isna().sum().sum():
        raise RuntimeError("NaNs remain in training tabular features.")
    if test[numeric_columns].isna().sum().sum():
        raise RuntimeError("NaNs remain in held-out tabular features.")
    if list(train.columns) != list(test.columns):
        raise RuntimeError("Train/test schemas differ after fitted preprocessing.")

    return train, test, {
        "kept_lab_features": kept,
        "dropped_lab_features": dropped,
        "all_nan_train_features": all_nan,
    }


def preprocess_split(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    *,
    task_category: str,
    all_raw_lab_columns: list[str],
) -> PreparedSplit:
    """Fit target and feature preprocessing on train; apply unchanged to test."""

    _require_task(task_category)
    train = train_raw.copy()
    test = test_raw.copy()
    audit = PreprocessingAudit(
        raw_train_rows=len(train),
        raw_test_rows=len(test),
        post_target_train_rows=len(train),
        post_target_test_rows=len(test),
    )
    if task_category == "regression":
        train, test, audit.regression_bounds = _fit_transform_regression_targets(
            train, test
        )
        audit.post_target_train_rows = len(train)
        audit.post_target_test_rows = len(test)

    label_column = LABEL_COLUMN[task_category]
    y_train = train[["labname", label_column]].reset_index(drop=True)
    y_test = test[["labname", label_column]].reset_index(drop=True)
    drop_columns = [
        "patientunitstayid",
        "labname",
        "labid",
        "abnorm",
        "labresult",
        "increased",
    ]
    x_train = train.drop(columns=drop_columns, errors="ignore").reset_index(drop=True)
    x_test = test.drop(columns=drop_columns, errors="ignore").reset_index(drop=True)
    x_train, x_test, feature_audit = _fit_transform_features(
        x_train,
        y_train,
        x_test,
        y_test,
        all_raw_lab_columns=all_raw_lab_columns,
    )
    audit.kept_lab_features = feature_audit["kept_lab_features"]
    audit.dropped_lab_features = feature_audit["dropped_lab_features"]
    audit.all_nan_train_features = feature_audit["all_nan_train_features"]
    return PreparedSplit(
        train=(x_train, y_train),
        test=(x_test, y_test),
        audit=audit,
    )


def task_arrays(
    prepared: PreparedSplit,
    *,
    task_name: str,
    task_category: str,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """Extract one lab task from a preprocessed multi-lab split."""

    x_train, y_train = prepared.train
    x_test, y_test = prepared.test
    train_mask = y_train["labname"].eq(task_name).values
    test_mask = y_test["labname"].eq(task_name).values
    x_train = x_train.loc[train_mask].reset_index(drop=True)
    x_test = x_test.loc[test_mask].reset_index(drop=True)
    label_column = LABEL_COLUMN[task_category]
    train_targets = y_train.loc[train_mask, label_column].to_numpy()
    test_targets = y_test.loc[test_mask, label_column].to_numpy()
    if len(x_train) == 0 or len(x_test) == 0:
        raise RuntimeError(f"Task {task_name!r} is absent from train or test.")

    if "vitalsigntimeseries" not in x_train.columns:
        return x_train.to_numpy(), x_test.to_numpy(), train_targets, test_targets

    train_time_series = np.stack(x_train["vitalsigntimeseries"].to_numpy())
    test_time_series = np.stack(x_test["vitalsigntimeseries"].to_numpy())
    train_lengths = x_train["timeserieslength"].to_numpy()
    test_lengths = x_test["timeserieslength"].to_numpy()
    tabular_columns = [
        column
        for column in x_train.columns
        if column not in {"vitalsigntimeseries", "timeserieslength"}
    ]
    if not tabular_columns:
        train_inputs = (train_time_series, train_lengths)
        test_inputs = (test_time_series, test_lengths)
    else:
        train_inputs = (
            train_time_series,
            train_lengths,
            x_train[tabular_columns].to_numpy(),
        )
        test_inputs = (
            test_time_series,
            test_lengths,
            x_test[tabular_columns].to_numpy(),
        )
    return train_inputs, test_inputs, train_targets, test_targets


def _weighted_sampler(targets: np.ndarray) -> WeightedRandomSampler:
    count_zero = int(np.sum(targets == 0))
    count_one = int(np.sum(targets == 1))
    if count_zero == 0 or count_one == 0:
        raise RuntimeError(
            "Classification training data must contain both classes for weighting."
        )
    weight = {0: 1000.0 / count_zero, 1: 1000.0 / count_one}
    sample_weights = torch.from_numpy(
        np.asarray([weight[int(target)] for target in targets])
    )
    return WeightedRandomSampler(sample_weights, len(sample_weights))


def _tensor_dataset(inputs: Any, targets: np.ndarray) -> TensorDataset:
    if isinstance(inputs, tuple):
        tensors = [torch.Tensor(item) for item in inputs]
    else:
        tensors = [torch.Tensor(inputs)]
    return TensorDataset(*tensors, torch.Tensor(targets))


def make_task_loaders(
    prepared: PreparedSplit,
    *,
    task_names: list[str],
    task_category: str,
    batch_size: int = 32,
) -> dict[str, tuple[DataLoader, DataLoader]]:
    """Create the historical per-task loaders after all preprocessing."""

    output: dict[str, tuple[DataLoader, DataLoader]] = {}
    for task_name in task_names:
        train_inputs, test_inputs, train_targets, test_targets = task_arrays(
            prepared,
            task_name=task_name,
            task_category=task_category,
        )
        train_dataset = _tensor_dataset(train_inputs, train_targets)
        test_dataset = _tensor_dataset(test_inputs, test_targets)
        if task_category.startswith("classification"):
            train_loader = DataLoader(
                train_dataset,
                sampler=_weighted_sampler(train_targets),
                drop_last=True,
                batch_size=int(batch_size),
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                drop_last=True,
                batch_size=int(batch_size),
            )
        test_loader = DataLoader(
            test_dataset,
            drop_last=False,
            batch_size=int(batch_size),
        )
        output[task_name] = (train_loader, test_loader)
    return output

