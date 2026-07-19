"""Consistent evaluation, confusion matrices, speed, and model-size reporting."""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .labels import EMOTION_LABELS


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, Any]:
    """Calculate accuracy, macro F1, and per-class precision/recall/F1."""

    true = list(y_true)
    predicted = list(y_pred)
    report = classification_report(
        true,
        predicted,
        labels=list(range(len(EMOTION_LABELS))),
        target_names=list(EMOTION_LABELS),
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": round(float(accuracy_score(true, predicted)), 6),
        "macro_f1": round(float(f1_score(true, predicted, average="macro", zero_division=0)), 6),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 6),
                "recall": round(float(report[label]["recall"]), 6),
                "f1": round(float(report[label]["f1-score"]), 6),
                "support": int(report[label]["support"]),
            }
            for label in EMOTION_LABELS
        },
    }


def save_confusion_matrix(
    y_true: Iterable[int], y_pred: Iterable[int], output: str | Path, title: str
) -> None:
    """Save a labeled, high-resolution confusion-matrix figure."""

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_LABELS))))
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_LABELS,
        yticklabels=EMOTION_LABELS,
        ax=axis,
    )
    axis.set_xlabel("Predicted emotion")
    axis.set_ylabel("Actual emotion")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def model_size_megabytes(model: torch.nn.Module) -> float:
    """Return parameter and buffer footprint in mebibytes."""

    bytes_used = sum(value.nelement() * value.element_size() for value in model.parameters())
    bytes_used += sum(value.nelement() * value.element_size() for value in model.buffers())
    return round(bytes_used / (1024**2), 3)


@torch.inference_mode()
def benchmark_sequence_inference(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    runs: int = 100,
) -> dict[str, float]:
    """Benchmark per-example latency after a short warm-up."""

    model.eval()
    for _ in range(10):
        model(input_ids, attention_mask)
    if input_ids.device.type == "cuda":
        torch.cuda.synchronize(input_ids.device)
    started = time.perf_counter()
    for _ in range(runs):
        model(input_ids, attention_mask)
    if input_ids.device.type == "cuda":
        torch.cuda.synchronize(input_ids.device)
    elapsed = time.perf_counter() - started
    return {
        "runs": float(runs),
        "milliseconds_per_example": round(1_000 * elapsed / (runs * input_ids.size(0)), 3),
    }


@torch.inference_mode()
def benchmark_transformer_inference(
    model: torch.nn.Module,
    encoded_inputs: dict[str, torch.Tensor],
    *,
    runs: int = 100,
) -> dict[str, float]:
    """Benchmark a batch of tokenized transformer inputs after a short warm-up."""

    model.eval()
    for _ in range(10):
        model(**encoded_inputs)
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(runs):
        model(**encoded_inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    batch_size = next(iter(encoded_inputs.values())).size(0)
    return {
        "runs": float(runs),
        "milliseconds_per_example": round(1_000 * elapsed / (runs * batch_size), 3),
    }
