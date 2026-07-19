"""Fine-tune DistilBERT on the prepared six-class GoEmotions data."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.config import configure_d_local_caches, set_reproducible_seed
from emotion_classifier.data import load_processed_splits
from emotion_classifier.evaluation import model_size_megabytes
from emotion_classifier.labels import ID_TO_LABEL, LABEL_TO_ID


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def metric_function(prediction: object) -> dict[str, float]:
    logits, labels = prediction.predictions, prediction.label_ids
    predicted = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
    }


def main() -> None:
    args = arguments()
    paths = configure_d_local_caches(args.root)
    set_reproducible_seed(args.seed)
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    splits = load_processed_splits(args.root)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, cache_dir=str(paths.cache / "huggingface" / "hub")
    )

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[int]]:
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    encoded_splits = {
        name: Dataset.from_pandas(
            frame[["text", "label_id"]].rename(columns={"label_id": "labels"})
        ).map(tokenize, batched=True, remove_columns=["text"])
        for name, frame in splits.items()
    }
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        cache_dir=str(paths.cache / "huggingface" / "hub"),
    )
    run_dir = paths.checkpoints / "distilbert"
    training_args = TrainingArguments(
        output_dir=str(run_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=50,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_splits["train"],
        eval_dataset=encoded_splits["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=metric_function,
    )
    trainer.train()
    test_metrics = trainer.evaluate(encoded_splits["test"], metric_key_prefix="test")
    artifact_dir = paths.artifacts / "distilbert"
    trainer.save_model(artifact_dir)
    tokenizer.save_pretrained(artifact_dir)
    metadata = {
        "base_model": args.base_model,
        "max_length": args.max_length,
        "seed": args.seed,
        "label_to_id": LABEL_TO_ID,
        "id_to_label": ID_TO_LABEL,
        "test_metrics": test_metrics,
        "model_size_mib": model_size_megabytes(trainer.model),
    }
    (artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
