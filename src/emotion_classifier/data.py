"""GoEmotions acquisition, conservative label mapping, and split generation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_SEED, ProjectPaths, configure_d_local_caches
from .labels import LABEL_TO_ID, MAPPING_POLICY
from .text import clean_text


def _get_label_names(dataset_dict: Any) -> list[str]:
    """Read canonical raw label names from a loaded GoEmotions dataset."""

    sample_split = next(iter(dataset_dict.values()))
    labels_feature = sample_split.features["labels"]
    feature = getattr(labels_feature, "feature", labels_feature)
    names = getattr(feature, "names", None)
    if not names:
        raise ValueError("Could not resolve GoEmotions label names from the dataset schema.")
    return list(names)


def _map_examples(dataset_dict: Any) -> tuple[pd.DataFrame, dict[str, int]]:
    label_names = _get_label_names(dataset_dict)
    rejection_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for split_name, split in dataset_dict.items():
        for example in split:
            raw_ids = example["labels"]
            raw_names = [label_names[label_id] for label_id in raw_ids]
            supported = [label for label in raw_names if label in LABEL_TO_ID]
            if len(raw_names) != 1:
                rejection_counts["multi_label"] += 1
                continue
            if len(supported) != 1:
                rejection_counts["unsupported_label"] += 1
                continue

            text = clean_text(example["text"])
            if not text:
                rejection_counts["empty_text"] += 1
                continue
            label = supported[0]
            rows.append(
                {
                    "text": text,
                    "label": label,
                    "label_id": LABEL_TO_ID[label],
                    "source_split": split_name,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No usable examples remained after applying the label mapping policy.")
    duplicate_count = int(frame.duplicated(subset=["text"]).sum())
    rejection_counts["duplicate_text"] = duplicate_count
    frame = frame.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    return frame, dict(rejection_counts)


def _split_frame(frame: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    train_frame, held_out = train_test_split(
        frame,
        test_size=0.30,
        random_state=seed,
        stratify=frame["label_id"],
    )
    validation_frame, test_frame = train_test_split(
        held_out,
        test_size=0.50,
        random_state=seed,
        stratify=held_out["label_id"],
    )
    return {
        "train": train_frame.reset_index(drop=True),
        "validation": validation_frame.reset_index(drop=True),
        "test": test_frame.reset_index(drop=True),
    }


def _report(
    frame: pd.DataFrame, splits: dict[str, pd.DataFrame], rejections: dict[str, int]
) -> dict[str, Any]:
    return {
        "mapping_policy": MAPPING_POLICY,
        "retained_examples": int(len(frame)),
        "missing_texts": int(frame["text"].isna().sum()),
        "duplicate_texts_removed": int(rejections.pop("duplicate_text", 0)),
        "rejection_counts": rejections,
        "text_length": {
            "min": int(frame["text"].str.len().min()),
            "median": float(frame["text"].str.len().median()),
            "mean": round(float(frame["text"].str.len().mean()), 2),
            "p95": float(frame["text"].str.len().quantile(0.95)),
            "max": int(frame["text"].str.len().max()),
        },
        "class_distribution": {
            split_name: split_frame["label"].value_counts().sort_index().to_dict()
            for split_name, split_frame in splits.items()
        },
        "split_sizes": {
            split_name: int(len(split_frame)) for split_name, split_frame in splits.items()
        },
    }


def prepare_go_emotions(
    root: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """Download, filter, inspect, and persist the reproducible six-class dataset.

    The output lives at ``data/processed`` beneath ``root``. Existing persisted
    splits are reused by default, avoiding redundant network downloads.
    """

    paths = configure_d_local_caches(root)
    output_dir = paths.data / "processed"
    manifest_path = output_dir / "data_report.json"
    split_paths = {name: output_dir / f"{name}.parquet" for name in ("train", "validation", "test")}
    if not force and manifest_path.exists() and all(path.exists() for path in split_paths.values()):
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dataset = load_dataset(
        "google-research-datasets/go_emotions",
        "simplified",
        cache_dir=str(paths.cache / "huggingface" / "datasets"),
    )
    frame, rejections = _map_examples(raw_dataset)
    splits = _split_frame(frame, seed)
    report = _report(frame, splits, rejections)
    report.update(
        {
            "dataset": "google-research-datasets/go_emotions",
            "dataset_config": "simplified",
            "seed": seed,
            "storage": str(output_dir),
        }
    )
    for split_name, split_frame in splits.items():
        split_frame.to_parquet(split_paths[split_name], index=False)
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_processed_splits(root: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load the prepared splits, with a clear instruction if preparation is missing."""

    paths = ProjectPaths.from_root(root)
    output_dir = paths.data / "processed"
    paths_by_name = {
        name: output_dir / f"{name}.parquet" for name in ("train", "validation", "test")
    }
    missing = [str(path) for path in paths_by_name.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Prepared data is missing. Run `python scripts/prepare_data.py` first. Missing: "
            + ", ".join(missing)
        )
    return {name: pd.read_parquet(path) for name, path in paths_by_name.items()}
