"""Run eight fixed baselines on one frozen holdout/seed combination."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from labpred.benchmarks import (
    build_deep_benchmark,
    evaluate_deep_benchmark,
    evaluate_tabular_benchmark,
    make_tabular_benchmarks,
    target_only_rnn_config,
    train_deep_benchmark,
)
from labpred.evaluation import primary_metric
from labpred.preprocessing import (
    DataPaths,
    build_feature_table,
    filter_kidney_subgroup,
    load_labels,
    make_task_loaders,
    merge_features_and_labels,
    preprocess_split,
    raw_lab_feature_columns,
    task_arrays,
)
from labpred.splitting import repeated_holdout_split
from labpred.transfer_inference import evaluate
from labpred.transfer_model import TransferRNN
from labpred.transfer_training import pretrain_source, set_reproducible_seed


def _bool(value: object) -> bool:
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected True/False, got {value!r}")
    return normalized == "true"


def _matrix_row(path: Path, index: int) -> pd.Series:
    frame = pd.read_csv(path)
    required = {
        "job_index",
        "task_category",
        "kidney_failure",
        "target",
        "replicate_seed",
        "split_seed",
        "training_seed",
        "test_fraction",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Baseline matrix is missing columns: {missing}")
    selected = frame.loc[frame["job_index"].astype(int).eq(int(index))]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one baseline row for job_index={index}.")
    row = selected.iloc[0]
    if float(row["test_fraction"]) != 0.20:
        raise RuntimeError("Seeded baselines require the frozen 80/20 split.")
    if int(row["replicate_seed"]) != int(row["training_seed"]):
        raise RuntimeError("replicate_seed must identify training_seed.")
    return row


def _aligned_tabular_partitions(
    tabular_all: pd.DataFrame,
    sequence_train: pd.DataFrame,
    sequence_test: pd.DataFrame,
    *,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    key_columns = ["patientunitstayid", "labid"]
    train_keys = sequence_train[key_columns].drop_duplicates()
    test_keys = sequence_test[key_columns].drop_duplicates()
    tabular = tabular_all.reset_index(drop=True).copy()
    train = tabular.merge(train_keys, how="inner", on=key_columns).reset_index(drop=True)
    test = tabular.merge(test_keys, how="inner", on=key_columns).reset_index(drop=True)
    if train.empty or test.empty:
        raise RuntimeError("Aligned tabular train or test partition is empty.")
    if set(train["patientunitstayid"]) & set(test["patientunitstayid"]):
        raise RuntimeError("ICU-stay leakage after tabular alignment.")

    sequence_keys = set(
        map(
            tuple,
            sequence_test.loc[
                sequence_test["labname"].eq(target), key_columns
            ].to_numpy(),
        )
    )
    tabular_keys = set(
        map(tuple, test.loc[test["labname"].eq(target), key_columns].to_numpy())
    )
    if tabular_keys - sequence_keys:
        raise RuntimeError("Tabular target records fall outside the canonical split.")
    if len(sequence_keys - tabular_keys) > 1:
        raise RuntimeError(
            "More than one canonical target record is unavailable in the "
            "tabular representation."
        )
    return train, test


def _write_split_membership(
    *,
    result_dir: Path,
    job_index: int,
    split_seed: int,
    training_seed: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[Path, str]:
    train_ids = pd.DataFrame(
        {"patientunitstayid": sorted(train["patientunitstayid"].unique())}
    )
    train_ids["membership"] = "train"
    test_ids = pd.DataFrame(
        {"patientunitstayid": sorted(test["patientunitstayid"].unique())}
    )
    test_ids["membership"] = "test"
    membership = pd.concat([train_ids, test_ids], ignore_index=True)
    path = result_dir / "private_splits" / (
        f"job{job_index:03d}_split{split_seed}_train{training_seed}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    membership.to_csv(path, index=False)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _append_result(
    rows: list[dict[str, object]],
    *,
    model: str,
    row: pd.Series,
    metric: str,
    value: float,
    n_train: int,
    n_test: int,
    runtime: float,
    hyperparameters: object,
    split_identifier: str,
    split_sha256: str,
) -> None:
    rows.append(
        {
            "job_index": int(row["job_index"]),
            "task_category": str(row["task_category"]),
            "kidney_failure": _bool(row["kidney_failure"]),
            "target": str(row["target"]),
            "model": model,
            "replicate_seed": int(row["replicate_seed"]),
            "split_seed": int(row["split_seed"]),
            "training_seed": int(row["training_seed"]),
            "test_fraction": float(row["test_fraction"]),
            "metric": metric,
            "value": float(value),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "runtime_seconds": float(runtime),
            "split_identifier": split_identifier,
            "split_sha256": split_sha256,
            "hyperparameters": json.dumps(
                hyperparameters, sort_keys=True, default=str
            ),
        }
    )


def run(args: argparse.Namespace) -> None:
    row = _matrix_row(args.matrix, args.index)
    task_category = str(row["task_category"])
    kidney_failure = _bool(row["kidney_failure"])
    target = str(row["target"])
    split_seed = int(row["split_seed"])
    training_seed = int(row["training_seed"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available.")

    output = args.result_dir / "runs" / (
        f"job{args.index:03d}_split{split_seed}_train{training_seed}.csv"
    )
    if output.exists() and not args.overwrite:
        existing = pd.read_csv(output)
        complete = (
            len(existing) == 8
            and existing["job_index"].astype(int).eq(int(args.index)).all()
            and existing["split_seed"].astype(int).eq(split_seed).all()
            and existing["training_seed"].astype(int).eq(training_seed).all()
        )
        if complete:
            print(f"SKIP completed baseline result: {output}")
            return
        raise RuntimeError(f"Existing baseline result is malformed: {output}")

    paths = DataPaths.from_directory(args.data_dir)
    paths.require_for_benchmarks()
    kidney_reference = load_labels(paths, "classification-abnorm")
    task_labels = (
        kidney_reference
        if task_category == "classification-abnorm"
        else load_labels(paths, task_category)
    )
    sequence_all = filter_kidney_subgroup(
        merge_features_and_labels(build_feature_table(paths), task_labels),
        kidney_failure=kidney_failure,
        reference_labels=kidney_reference,
    ).reset_index(drop=True)
    tabular_all = filter_kidney_subgroup(
        merge_features_and_labels(
            build_feature_table(paths, use_vital_time_series=False), task_labels
        ),
        kidney_failure=kidney_failure,
        reference_labels=kidney_reference,
    ).reset_index(drop=True)

    split = repeated_holdout_split(sequence_all, task_category, split_seed)
    split_path, split_sha256 = _write_split_membership(
        result_dir=args.result_dir,
        job_index=args.index,
        split_seed=split_seed,
        training_seed=training_seed,
        train=split.train,
        test=split.test,
    )
    split_identifier = str(split_path.relative_to(args.result_dir))
    tabular_train_raw, tabular_test_raw = _aligned_tabular_partitions(
        tabular_all, split.train, split.test, target=target
    )

    lab_columns = raw_lab_feature_columns(paths)
    sequence_prepared = preprocess_split(
        split.train,
        split.test,
        task_category=task_category,
        all_raw_lab_columns=lab_columns,
    )
    tabular_prepared = preprocess_split(
        tabular_train_raw,
        tabular_test_raw,
        task_category=task_category,
        all_raw_lab_columns=lab_columns,
    )
    train_loader, test_loader = make_task_loaders(
        sequence_prepared,
        task_names=[target],
        task_category=task_category,
    )[target]
    train_tensors = train_loader.dataset.tensors
    if len(train_tensors) != 4:
        raise RuntimeError("Expected sequence, lengths, tabular, and target tensors.")
    sequence_input_dim = int(train_tensors[0].shape[-1])
    tabular_input_dim = int(train_tensors[2].shape[-1])
    if sequence_input_dim != 25:
        raise RuntimeError(f"Expected 25 sequence inputs; got {sequence_input_dim}.")

    x_train, x_test, y_train, y_test = task_arrays(
        tabular_prepared, task_name=target, task_category=task_category
    )
    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)
    results: list[dict[str, object]] = []

    # 1. Same RNN family trained only on the target; no source pretraining.
    set_reproducible_seed(training_seed)
    rnn_config = target_only_rnn_config(
        task_category=task_category,
        kidney_failure=kidney_failure,
        target=target,
        outer_fold=0,
        regression_config_path=args.regression_configs,
    )
    rnn_config = {**rnn_config, "frozen_regression_config_outer_fold": 0}
    rnn = TransferRNN(
        rnn_input_dim=sequence_input_dim,
        rnn_hidden_dim=int(rnn_config["rnn_hidden_dim"]),
        rnn_num_layers=int(rnn_config["rnn_num_layers"]),
        fcn_hidden_dim=int(rnn_config["fcn_hidden_dim"]),
        tabular_input_dim=tabular_input_dim,
        task_category=task_category,
    )
    started = time.time()
    pretrain_source(
        rnn,
        train_loader,
        task_category=task_category,
        epochs=int(rnn_config["epochs"]),
        learning_rate=float(rnn_config["learning_rate"]),
        device=device,
    )
    performance = evaluate(
        rnn, test_loader, task_category=task_category, device=device
    )
    metric, value = primary_metric(task_category, performance)
    _append_result(
        results,
        model="rnn_no_transfer",
        row=row,
        metric=metric,
        value=value,
        n_train=len(train_loader.dataset),
        n_test=len(test_loader.dataset),
        runtime=time.time() - started,
        hyperparameters=rnn_config,
        split_identifier=split_identifier,
        split_sha256=split_sha256,
    )
    del rnn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2-3. CNN and Transformer from the later paper-era benchmark code.
    for model_name in ("cnn", "transformer"):
        set_reproducible_seed(training_seed)
        model = build_deep_benchmark(
            model_name,
            sequence_input_dim=sequence_input_dim,
            tabular_input_dim=tabular_input_dim,
            task_category=task_category,
        )
        started = time.time()
        train_deep_benchmark(
            model,
            train_loader,
            task_category=task_category,
            device=device,
            epochs=64,
            learning_rate=1e-3,
        )
        performance = evaluate_deep_benchmark(
            model, test_loader, task_category=task_category, device=device
        )
        metric = "AUC" if task_category.startswith("classification") else "MSE"
        _append_result(
            results,
            model=model_name,
            row=row,
            metric=metric,
            value=performance[metric.lower()],
            n_train=len(train_loader.dataset),
            n_test=len(test_loader.dataset),
            runtime=time.time() - started,
            hyperparameters={
                "epochs": 64,
                "learning_rate": 1e-3,
                "hidden_dim": 64,
            },
            split_identifier=split_identifier,
            split_sha256=split_sha256,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4-8. Fixed tabular estimators from the original baseline families.
    for model_name, model in make_tabular_benchmarks(
        task_category, training_seed
    ).items():
        started = time.time()
        performance = evaluate_tabular_benchmark(
            model,
            x_train,
            y_train,
            x_test,
            y_test,
            task_category=task_category,
        )
        metric = "AUC" if task_category.startswith("classification") else "MSE"
        _append_result(
            results,
            model=model_name,
            row=row,
            metric=metric,
            value=performance[metric.lower()],
            n_train=len(y_train),
            n_test=len(y_test),
            runtime=time.time() - started,
            hyperparameters=model.get_params(),
            split_identifier=split_identifier,
            split_sha256=split_sha256,
        )

    result_frame = pd.DataFrame(results)
    if len(result_frame) != 8:
        raise RuntimeError(f"Expected eight baseline rows; found {len(result_frame)}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    result_frame.to_csv(temporary, index=False)
    os.replace(temporary, output)
    print(result_frame[["model", "metric", "value", "n_train", "n_test"]])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--regression-configs", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
