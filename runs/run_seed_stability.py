"""Run one frozen 80/20 seed replicate for the proposed transfer model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from labpred.configuration import load_fixed_transfer_configs
from labpred.constants import SOURCES
from labpred.evaluation import (
    primary_metric,
    target_partition_diagnostics,
    write_single_result,
)
from labpred.preprocessing import (
    DataPaths,
    build_feature_table,
    filter_kidney_subgroup,
    load_labels,
    merge_features_and_labels,
    raw_lab_feature_columns,
)
from labpred.splitting import repeated_holdout_split
from labpred.transfer_experiment import run_source_to_target
from labpred.transfer_training import set_reproducible_seed


def _bool(value: object) -> bool:
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected True/False, got {value!r}")
    return normalized == "true"


def _load_matrix_row(matrix_path: Path, index: int) -> pd.Series:
    matrix = pd.read_csv(matrix_path)
    matched = matrix.loc[matrix["job_index"].eq(index)]
    if len(matched) != 1:
        raise RuntimeError(
            f"Expected one matrix row for job_index={index}; found {len(matched)}."
        )
    row = matched.iloc[0]
    if float(row["test_fraction"]) != 0.20:
        raise RuntimeError("This frozen design requires an 80/20 train/test split.")
    return row


def _write_split_membership(
    *,
    output_dir: Path,
    job_index: int,
    row: pd.Series,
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
    membership["job_index"] = job_index
    for column in (
        "task_category",
        "kidney_failure",
        "target",
        "data_seed_group",
        "training_seed_within_group",
        "replicate_seed",
        "split_seed",
        "source_sampling_seed",
        "training_seed",
    ):
        membership[column] = row[column]
    path = output_dir / "private_splits" / (
        f"job{job_index:03d}_seed{int(row['replicate_seed'])}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    membership.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def _write_audit(audit: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def run_job(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available.")

    row = _load_matrix_row(args.matrix, args.index)    
    
    task_category = str(row["task_category"])
    kidney_failure = _bool(row["kidney_failure"])
    target = str(row["target"])
    data_seed_group = int(row["data_seed_group"])
    training_seed_within_group = int(row["training_seed_within_group"])
    replicate_seed = int(row["replicate_seed"])
    split_seed = int(row["split_seed"])
    source_sampling_seed = int(row["source_sampling_seed"])
    training_seed = int(row["training_seed"])

    paths = DataPaths.from_directory(args.data_dir)
    paths.require_for_transfer()
    set_reproducible_seed(split_seed)
    features = build_feature_table(paths)
    kidney_reference = load_labels(paths, "classification-abnorm")
    task_labels = (
        kidney_reference
        if task_category == "classification-abnorm"
        else load_labels(paths, task_category)
    )
    full_frame = merge_features_and_labels(features, task_labels)
    full_frame = filter_kidney_subgroup(
        full_frame,
        kidney_failure=kidney_failure,
        reference_labels=kidney_reference,
    ).reset_index(drop=True)
    split = repeated_holdout_split(full_frame, task_category, split_seed)
    raw_diagnostics = {
        **target_partition_diagnostics(
            split.train,
            task_category=task_category,
            target=target,
            prefix="raw_train",
        ),
        **target_partition_diagnostics(
            split.test,
            task_category=task_category,
            target=target,
            prefix="raw_test",
        ),
    }
    if raw_diagnostics["raw_test_target_rows"] == 0:
        raise RuntimeError("Held-out data contains no target observations.")
    if task_category.startswith("classification") and (
        raw_diagnostics["raw_test_class0_n"] == 0
        or raw_diagnostics["raw_test_class1_n"] == 0
    ):
        raise RuntimeError("Held-out classification target lacks one class.")

    args.result_dir.mkdir(parents=True, exist_ok=True)
    split_path, split_sha256 = _write_split_membership(
        output_dir=args.result_dir,
        job_index=args.index,
        row=row,
        train=split.train,
        test=split.test,
    )
    configs, config_identifier = load_fixed_transfer_configs(
        task_category=task_category,
        kidney_failure=kidney_failure,
        target=target,
        frozen_classification_configs=args.frozen_classification_configs,
        frozen_regression_configs=args.frozen_regression_configs,
    )
    raw_lab_columns = raw_lab_feature_columns(paths)

    sources = (args.source,) if args.source else SOURCES
    for source in sources:
        output_path = args.result_dir / "runs" / (
            f"job{args.index:03d}_seed{replicate_seed}_{source}.csv"
        )
        if output_path.exists():
            existing = pd.read_csv(output_path)
            if len(existing) == 1 and int(existing.loc[0, "replicate_seed"]) == replicate_seed:
                print(f"SKIP completed result: {output_path}")
                continue
            raise RuntimeError(f"Existing result is malformed: {output_path}")

        config = configs[source]
        run_output = run_source_to_target(
            train_raw=split.train,
            test_raw=split.test,
            task_category=task_category,
            target=target,
            source=source,
            config=config,
            raw_lab_columns=raw_lab_columns,
            source_sampling_seed=source_sampling_seed,
            training_seed=training_seed,
            device=device,
        )
        metric, value = primary_metric(task_category, run_output.fields)

        audit_path = args.result_dir / "audits" / (
            f"job{args.index:03d}_seed{replicate_seed}_{source}.json"
        )
        _write_audit(run_output.preprocessing_audit, audit_path)
        result = {
            "job_index": args.index,
            "task_category": task_category,
            "kidney_failure": kidney_failure,
            "target": target,
            "source": source,
            "model": "transfer_rnn",
            "data_seed_group": data_seed_group,
            "training_seed_within_group": training_seed_within_group,
            "replicate_seed": replicate_seed,
            "split_seed": split_seed,
            "training_seed": training_seed,
            "source_sampling_seed": source_sampling_seed,
            "split_identifier": str(split_path.relative_to(args.result_dir)),
            "split_sha256": split_sha256,
            "test_fraction": 0.20,
            "metric": metric,
            "value": value,
            # Preserve the historical result column while also retaining the
            # richer raw_test_* diagnostics below.
            "raw_target_test_n": raw_diagnostics["raw_test_target_rows"],
            "train_stays": split.n_train_stays,
            "test_stays": split.n_test_stays,
            "fixed_config_identifier": config_identifier,
            "fixed_config_json": json.dumps(
                config.to_dict(), sort_keys=True, default=str
            ),
            "preprocessing_audit": str(audit_path.relative_to(args.result_dir)),
            **raw_diagnostics,
            **run_output.fields,            
        }
        write_single_result(result, output_path)
        print(pd.DataFrame([result]).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--frozen-classification-configs", type=Path, required=True)
    parser.add_argument("--frozen-regression-configs", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--source",
        choices=SOURCES,
        help="Run one source only instead of all four source labs.",
    )
    return parser


def main() -> None:
    run_job(build_parser().parse_args())


if __name__ == "__main__":
    main()

