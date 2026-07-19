"""Shared PyTorch training primitives for the custom classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    macro_f1: float
    labels: list[int]
    predictions: list[int]


@dataclass
class EarlyStopping:
    """Stop after patience epochs without a meaningful validation improvement."""

    patience: int = 3
    min_delta: float = 0.0005
    best_score: float = float("-inf")
    stale_epochs: int = 0

    def update(self, score: float) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.stale_epochs = 0
            return True
        self.stale_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience


def run_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float = 1.0,
) -> EpochResult:
    """Run one train or validation epoch and collect metrics."""

    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    labels: list[int] = []
    predictions: list[int] = []
    context = torch.enable_grad() if is_training else torch.inference_mode()
    with context:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            output = model(input_ids, attention_mask)
            loss = criterion(output["logits"], targets)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            total_loss += loss.item() * targets.size(0)
            labels.extend(targets.detach().cpu().tolist())
            predictions.extend(output["logits"].argmax(dim=1).detach().cpu().tolist())

    examples = max(len(labels), 1)
    accuracy = (
        sum(truth == prediction for truth, prediction in zip(labels, predictions, strict=True))
        / examples
    )
    return EpochResult(
        loss=total_loss / examples,
        accuracy=accuracy,
        macro_f1=float(f1_score(labels, predictions, average="macro", zero_division=0)),
        labels=labels,
        predictions=predictions,
    )


def checkpoint_payload(
    model: nn.Module, model_config: dict[str, Any], epoch: int, metric: float
) -> dict[str, Any]:
    """Serialize the state needed to safely resume or deploy a custom model."""

    return {
        "epoch": epoch,
        "validation_macro_f1": metric,
        "model_config": model_config,
        "model_state_dict": model.state_dict(),
    }
