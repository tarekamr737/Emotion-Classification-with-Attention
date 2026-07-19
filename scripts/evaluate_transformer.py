"""Evaluate an existing fine-tuned DistilBERT artifact consistently with custom models."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.config import configure_d_local_caches, detect_device
from emotion_classifier.data import load_processed_splits
from emotion_classifier.evaluation import (
    benchmark_transformer_inference,
    classification_metrics,
    model_size_megabytes,
    save_confusion_matrix,
)
from emotion_classifier.inference import TransformerPredictor


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--runs", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    configure_d_local_caches(args.root)
    artifact_dir = args.root / "artifacts" / "distilbert"
    predictor = TransformerPredictor.load(artifact_dir, detect_device())
    frame = load_processed_splits(args.root)["test"]
    dataset = list(zip(frame["text"].tolist(), frame["label_id"].tolist(), strict=True))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    predictions: list[int] = []
    labels: list[int] = []

    with torch.inference_mode():
        for texts, batch_labels in loader:
            encoded = predictor.tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=predictor.max_length,
            ).to(predictor.device)
            logits = predictor.model(**encoded).logits
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            labels.extend(batch_labels.tolist())

    metrics = classification_metrics(labels, predictions)
    encoded_sample = predictor.tokenizer(
        frame["text"].iloc[: min(args.batch_size, len(frame))].tolist(),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=predictor.max_length,
    ).to(predictor.device)
    metrics.update(
        {
            "model": "distilbert",
            "model_size_mib": model_size_megabytes(predictor.model),
            "inference": benchmark_transformer_inference(
                predictor.model, dict(encoded_sample), runs=args.runs
            ),
            "test_accuracy": None,
            "test_macro_f1": None,
        }
    )
    metrics["test_accuracy"] = metrics["accuracy"]
    metrics["test_macro_f1"] = metrics["macro_f1"]
    (artifact_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(
        labels,
        predictions,
        artifact_dir / "confusion_matrix.png",
        "DistilBERT test confusion matrix",
    )
    metadata_path = artifact_dir / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["test_metrics"] = metrics
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
