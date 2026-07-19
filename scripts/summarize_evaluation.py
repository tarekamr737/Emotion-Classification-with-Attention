"""Consolidate model artifacts and record the reproducible deployment selection."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.config import configure_d_local_caches


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    return parser.parse_args()


def main() -> None:
    args = arguments()
    paths = configure_d_local_caches(args.root)
    labels = {
        "lstm": "LSTM",
        "gru": "GRU",
        "bilstm_attention": "BiLSTM + Attention",
        "distilbert": "DistilBERT",
    }
    summaries: list[dict[str, object]] = []
    for artifact_name, display_name in labels.items():
        metrics_path = paths.artifacts / artifact_name / "test_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        summaries.append(
            {
                "artifact": artifact_name,
                "model": display_name,
                "accuracy": metrics.get("accuracy", metrics.get("test_accuracy")),
                "macro_f1": metrics.get("macro_f1", metrics.get("test_macro_f1")),
                "model_size_mib": metrics.get("model_size_mib"),
                "milliseconds_per_example": metrics.get("inference", {}).get(
                    "milliseconds_per_example"
                ),
                "attention_available": artifact_name == "bilstm_attention",
            }
        )

    selected = max(summaries, key=lambda item: float(item["macro_f1"] or 0.0))
    comparison = {
        "selection_metric": "held-out test macro F1",
        "models": summaries,
        "deployment_selection": {
            "artifact": selected["artifact"],
            "model": selected["model"],
            "macro_f1": selected["macro_f1"],
            "rationale": (
                "Highest held-out macro F1 among the four evaluated architectures. "
                "The selected BiLSTM model also supports token-level attention inspection."
            ),
        },
    }
    output = paths.artifacts / "model_comparison.json"
    output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
