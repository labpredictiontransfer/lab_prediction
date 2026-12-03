"""One auditable source-to-target transfer experiment.

This workflow composes preprocessing, model construction, training, and
inference. Each of those scientific components remains implemented and tested
in its own named module.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .configuration import TransferConfig
from .preprocessing import (
    make_task_loaders,
    preprocess_split,
    sample_source_task,
)
from .transfer_inference import evaluate
from .transfer_model import TransferRNN
from .transfer_training import (
    finetune_target,
    pretrain_source,
    set_reproducible_seed,
)


@dataclass
class TransferRunOutput:
    fields: dict[str, object]
    preprocessing_audit: dict[str, object]


def run_source_to_target(
    *,
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    task_category: str,
    target: str,
    source: str,
    config: TransferConfig,
    raw_lab_columns: list[str],
    source_sampling_seed: int,
    training_seed: int,
    device: str | torch.device,
) -> TransferRunOutput:
    """Train and evaluate one frozen source/target configuration."""

    set_reproducible_seed(training_seed)
    sampled_train = sample_source_task(
        train_raw,
        source=source,
        sample_size=config.num_large_samples,
        random_state=source_sampling_seed,
    )
    overlap = set(sampled_train["patientunitstayid"]) & set(
        test_raw["patientunitstayid"]
    )
    if overlap:
        raise RuntimeError("Held-out ICU stay entered source training data.")

    prepared = preprocess_split(
        sampled_train,
        test_raw,
        task_category=task_category,
        all_raw_lab_columns=raw_lab_columns,
    )
    loaders = make_task_loaders(
        prepared,
        task_names=[source, target],
        task_category=task_category,
    )
    source_train, _ = loaders[source]
    target_train, target_test = loaders[target]
    tabular_input_dim = prepared.train[0].drop(
        columns=["vitalsigntimeseries", "timeserieslength"], errors="ignore"
    ).shape[1]
    model = TransferRNN(
        rnn_input_dim=25,
        rnn_hidden_dim=config.rnn_hidden_dim,
        rnn_num_layers=config.rnn_num_layers,
        fcn_hidden_dim=config.fcn_hidden_dim,
        tabular_input_dim=tabular_input_dim,
        task_category=task_category,
    )

    started = time.time()
    pretrain_performance = pretrain_source(
        model,
        source_train,
        task_category=task_category,
        epochs=config.pretrain_epochs,
        learning_rate=config.learning_rate,
        device=device,
    )
    finetune_performance, finetune_mode = finetune_target(
        model,
        target_train,
        task_category=task_category,
        epochs=config.finetune_epochs,
        learning_rate=config.learning_rate,
        device=device,
    )
    test_performance = evaluate(
        model,
        target_test,
        task_category=task_category,
        device=device,
    )
    post_class_counts: dict[str, int] = {}
    if task_category.startswith("classification"):
        targets = target_test.dataset.tensors[-1].numpy().astype(int)
        post_class_counts = {
            "post_test_class0_n": int(np.sum(targets == 0)),
            "post_test_class1_n": int(np.sum(targets == 1)),
        }

    fields: dict[str, object] = {
        "n_train": len(target_train.dataset),
        "n_test": len(target_test.dataset),
        "source_train_n": len(source_train.dataset),
        "tabular_input_dim": tabular_input_dim,
        "finetune_mode": finetune_mode,
        "runtime_seconds": time.time() - started,
        **post_class_counts,
        **pretrain_performance,
        **finetune_performance,
        **test_performance,
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return TransferRunOutput(
        fields=fields,
        preprocessing_audit=prepared.audit.to_dict(),
    )

