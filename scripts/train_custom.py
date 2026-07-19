"""Train one custom sequence classifier and save an inference-ready artifact."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.config import configure_d_local_caches, detect_device, set_reproducible_seed
from emotion_classifier.data import load_processed_splits
from emotion_classifier.datasets import SequenceDataset
from emotion_classifier.embeddings import build_embedding_matrix
from emotion_classifier.evaluation import (
    benchmark_sequence_inference,
    classification_metrics,
    model_size_megabytes,
    save_confusion_matrix,
)
from emotion_classifier.labels import ID_TO_LABEL, LABEL_TO_ID
from emotion_classifier.models import SequenceModelConfig, create_sequence_model
from emotion_classifier.training import EarlyStopping, checkpoint_payload, run_epoch
from emotion_classifier.vocabulary import build_vocabulary


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lstm", "gru", "bilstm_attention"], required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--glove-path", type=Path, help="Optional D:-local GloVe/FastText text-vector file"
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    paths = configure_d_local_caches(args.root)
    set_reproducible_seed(args.seed)
    device = torch.device(detect_device())
    splits = load_processed_splits(args.root)
    vocabulary = build_vocabulary(splits["train"]["text"])
    embedding_weights = None
    embedding_report: dict[str, float] = {"initialization": "random"}
    if args.glove_path:
        matrix, embedding_report = build_embedding_matrix(
            vocabulary, args.glove_path, embedding_dim=args.embedding_dim, seed=args.seed
        )
        embedding_weights = torch.tensor(matrix, dtype=torch.float32)

    config = SequenceModelConfig(
        model_name=args.model,
        vocabulary_size=vocabulary.size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    )
    model = create_sequence_model(config, embedding_weights).to(device)
    loaders = {
        split_name: DataLoader(
            SequenceDataset(frame, vocabulary, args.max_length),
            batch_size=args.batch_size,
            shuffle=split_name == "train",
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for split_name, frame in splits.items()
    }
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=args.patience)
    checkpoint_path = paths.checkpoints / f"{args.model}_best.pt"
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(model, loaders["train"], criterion, device, optimizer=optimizer)
        validation_result = run_epoch(model, loaders["validation"], criterion, device)
        scheduler.step(validation_result.macro_f1)
        row = {
            "epoch": epoch,
            "train_loss": train_result.loss,
            "train_macro_f1": train_result.macro_f1,
            "validation_loss": validation_result.loss,
            "validation_macro_f1": validation_result.macro_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row))
        if early_stopping.update(validation_result.macro_f1):
            torch.save(
                checkpoint_payload(model, config.to_dict(), epoch, validation_result.macro_f1),
                checkpoint_path,
            )
        if early_stopping.should_stop:
            print(f"Early stopping after epoch {epoch}.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_result = run_epoch(model, loaders["test"], criterion, device)
    artifact_dir = paths.artifacts / args.model
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, artifact_dir / "model.pt")
    vocabulary.save(artifact_dir / "vocabulary.json")
    (artifact_dir / "model_config.json").write_text(
        json.dumps({**config.to_dict(), "max_length": args.max_length}, indent=2), encoding="utf-8"
    )
    (artifact_dir / "label_mapping.json").write_text(
        json.dumps({"label_to_id": LABEL_TO_ID, "id_to_label": ID_TO_LABEL}, indent=2),
        encoding="utf-8",
    )
    (artifact_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    metrics = classification_metrics(test_result.labels, test_result.predictions)
    sample = next(iter(loaders["test"]))
    speed = benchmark_sequence_inference(
        model,
        sample["input_ids"].to(device),
        sample["attention_mask"].to(device),
    )
    metrics.update(
        {
            "model": args.model,
            "best_validation_macro_f1": checkpoint["validation_macro_f1"],
            "model_size_mib": model_size_megabytes(model),
            "inference": speed,
            "embedding": embedding_report,
        }
    )
    (artifact_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(
        test_result.labels,
        test_result.predictions,
        artifact_dir / "confusion_matrix.png",
        f"{args.model.upper()} test confusion matrix",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
