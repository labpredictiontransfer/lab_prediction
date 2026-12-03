"""Training and fine-tuning for the proposed transfer model."""

from __future__ import annotations

import random
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

from .transfer_model import TransferRNN


def set_reproducible_seed(seed: int) -> None:
    """Set the same random sources controlled by the legacy runner."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _loss_function(task_category: str) -> nn.Module:
    return nn.BCELoss() if "classification" in task_category else nn.MSELoss()


def train_epochs(
    model: TransferRNN,
    loader: Iterable,
    *,
    task_category: str,
    epochs: int,
    learning_rate: float,
    device: str | torch.device,
    train_encoder: bool,
) -> dict[str, float]:
    """Fit one phase and return the historical last-epoch mean batch loss."""

    if train_encoder:
        model.unfreeze_all()
    else:
        model.freeze_encoder()

    model.to(device=device)
    model.train()
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(learning_rate),
    )
    loss_function = _loss_function(task_category)
    last_epoch_losses: list[np.ndarray] = []

    for _ in range(int(epochs)):
        last_epoch_losses = []
        for batch in loader:
            targets = batch[-1].to(device=device)
            inputs = [item.to(device=device) for item in batch[:-1]]
            optimizer.zero_grad()
            predictions = model(*inputs)
            loss = loss_function(predictions, targets)
            # Preserve the legacy float32 aggregation exactly; this value is
            # reported for provenance and does not drive optimization.
            last_epoch_losses.append(loss.detach().cpu().numpy())
            loss.backward()
            optimizer.step()

    if not last_epoch_losses:
        raise RuntimeError(
            "Training loader produced no batches. Check sample count and drop_last."
        )
    return {"train_loss": np.mean(last_epoch_losses)}


def pretrain_source(
    model: TransferRNN,
    loader: Iterable,
    *,
    task_category: str,
    epochs: int,
    learning_rate: float,
    device: str | torch.device,
) -> dict[str, float]:
    return train_epochs(
        model,
        loader,
        task_category=task_category,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
        train_encoder=True,
    )


def finetune_target(
    model: TransferRNN,
    loader: Iterable,
    *,
    task_category: str,
    epochs: int,
    learning_rate: float,
    device: str | torch.device,
) -> tuple[dict[str, float], str]:
    """Fine-tune the classifier layers while keeping the pretrained encoder frozen."""

    result = train_epochs(
        model,
        loader,
        task_category=task_category,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
        train_encoder=False,
    )
    mode = "classifier_layers_only"

    return ({f"finetune_{key}": value for key, value in result.items()}, mode)

