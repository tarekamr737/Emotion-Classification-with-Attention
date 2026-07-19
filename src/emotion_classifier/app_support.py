"""Artifact discovery and data adapters used by the Streamlit interface."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import streamlit as st

from .inference import CustomPredictor, Prediction, TransformerPredictor
from .labels import EMOTION_LABELS

ModelKey = Literal["lstm", "gru", "bilstm_attention", "distilbert"]


@dataclass(frozen=True)
class ModelSpec:
    """The four architectures that belong to the first release."""

    key: ModelKey
    label: str
    architecture: str
    has_attention: bool
    embedding: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("lstm", "LSTM", "LSTM classifier", False, "GloVe or FastText"),
    ModelSpec("gru", "GRU", "GRU classifier", False, "GloVe or FastText"),
    ModelSpec(
        "bilstm_attention",
        "BiLSTM + Attention",
        "Bidirectional LSTM with additive attention",
        True,
        "GloVe or FastText",
    ),
    ModelSpec("distilbert", "DistilBERT", "Fine-tuned DistilBERT", False, "DistilBERT tokenizer"),
)
MODEL_BY_KEY = {spec.key: spec for spec in MODEL_SPECS}
MODEL_LABEL_TO_KEY = {spec.label: spec.key for spec in MODEL_SPECS}


def project_root() -> Path:
    """Resolve the workspace root even when Streamlit is started elsewhere."""

    return Path(__file__).resolve().parents[2]


def artifact_directory(model_key: ModelKey, root: Path | None = None) -> Path:
    return (root or project_root()) / "artifacts" / model_key


def is_artifact_available(model_key: ModelKey, root: Path | None = None) -> bool:
    """Return whether the files required for safe inference are present."""

    artifact_dir = artifact_directory(model_key, root)
    if model_key == "distilbert":
        required = ("config.json", "model_metadata.json")
    else:
        required = ("model.pt", "model_config.json", "vocabulary.json")
    return artifact_dir.is_dir() and all(
        (artifact_dir / filename).is_file() for filename in required
    )


def load_json(path: Path) -> object:
    """Load a JSON document, returning an empty dictionary when it is absent."""

    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_mapping(path: Path) -> dict[str, object]:
    """Load a JSON object and safely reject unexpected list/scalar payloads."""

    payload = load_json(path)
    return payload if isinstance(payload, dict) else {}


def model_details(model_key: ModelKey, root: Path | None = None) -> dict[str, object]:
    """Collect real model metadata without fabricating unavailable values."""

    artifact_dir = artifact_directory(model_key, root)
    spec = MODEL_BY_KEY[model_key]
    available = is_artifact_available(model_key, root)
    details: dict[str, object] = {
        "available": available,
        "architecture": spec.architecture,
        "embedding": spec.embedding,
        "artifact_directory": artifact_dir,
        "metrics": {},
        "history": [],
        "max_length": None,
        "trained_at": None,
    }
    if not available:
        return details

    if model_key == "distilbert":
        metadata = load_json_mapping(artifact_dir / "model_metadata.json")
        test_metrics = metadata.get("test_metrics", {})
        details.update(
            {
                "architecture": "Fine-tuned " + str(metadata.get("base_model", "DistilBERT")),
                "embedding": "DistilBERT tokenizer",
                "metrics": test_metrics if isinstance(test_metrics, dict) else {},
                "max_length": metadata.get("max_length"),
            }
        )
    else:
        config = load_json_mapping(artifact_dir / "model_config.json")
        details.update(
            {
                "metrics": load_json_mapping(artifact_dir / "test_metrics.json"),
                "history": load_json(artifact_dir / "training_history.json"),
                "max_length": config.get("max_length"),
            }
        )

    anchor_file = artifact_dir / "model.pt"
    if not anchor_file.is_file():
        anchor_file = artifact_dir / "config.json"
    if anchor_file.is_file():
        details["trained_at"] = (
            datetime.fromtimestamp(anchor_file.stat().st_mtime).date().isoformat()
        )
    return details


@st.cache_resource(show_spinner=False)
def load_predictor(
    model_key: ModelKey, artifact_dir_text: str
) -> CustomPredictor | TransformerPredictor:
    """Cache a loaded model once per Streamlit process and artifact location."""

    if model_key == "distilbert":
        return TransformerPredictor.load(artifact_dir_text)
    return CustomPredictor.load(artifact_dir_text)


def predict(model_key: ModelKey, text: str, root: Path | None = None) -> Prediction:
    """Predict from a checked artifact using the training-time preprocessing path."""

    artifact_dir = artifact_directory(model_key, root)
    if not is_artifact_available(model_key, root):
        raise FileNotFoundError(
            f"No inference-ready artifact is available for {MODEL_BY_KEY[model_key].label}."
        )
    return load_predictor(model_key, str(artifact_dir)).predict(text)


@st.cache_data(show_spinner=False)
def dataset_report(root_text: str) -> dict[str, object]:
    """Load the D:-resident preparation report for the About and metadata views."""

    return load_json_mapping(Path(root_text) / "data" / "processed" / "data_report.json")


def split_summary(report: dict[str, object]) -> str:
    """Format processed split counts for compact metadata display."""

    split_sizes = report.get("split_sizes", {})
    if not isinstance(split_sizes, dict):
        return "Not prepared"
    names = ("train", "validation", "test")
    if not all(name in split_sizes for name in names):
        return "Not prepared"
    return " / ".join(f"{int(split_sizes[name]):,}" for name in names)


def metrics_rows(root: Path | None = None) -> pd.DataFrame:
    """Create a comparison table from the metrics each trained model actually saved."""

    rows: list[dict[str, object]] = []
    for spec in MODEL_SPECS:
        details = model_details(spec.key, root)
        metrics = details["metrics"] if isinstance(details["metrics"], dict) else {}
        if spec.key == "distilbert":
            accuracy = metrics.get("test_accuracy")
            macro_f1 = metrics.get("test_macro_f1")
        else:
            accuracy = metrics.get("accuracy")
            macro_f1 = metrics.get("macro_f1")
        inference = (
            metrics.get("inference", {}) if isinstance(metrics.get("inference"), dict) else {}
        )
        rows.append(
            {
                "Model": spec.label,
                "Status": "Ready" if details["available"] else "Not trained",
                "Accuracy": accuracy,
                "Macro F1": macro_f1,
                "Latency (ms/example)": inference.get("milliseconds_per_example"),
                "Size (MiB)": metrics.get("model_size_mib"),
            }
        )
    return pd.DataFrame(rows)


def available_model_labels(root: Path | None = None) -> tuple[str, ...]:
    """Return trained model labels in visual navigation order."""

    return tuple(spec.label for spec in MODEL_SPECS if is_artifact_available(spec.key, root))


def labels_sentence() -> str:
    """Format the supported vocabulary without exposing implementation casing."""

    return ", ".join(label.title() for label in EMOTION_LABELS)
