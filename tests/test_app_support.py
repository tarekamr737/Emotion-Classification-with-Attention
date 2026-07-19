from __future__ import annotations

import json
from pathlib import Path

from emotion_classifier.app_support import is_artifact_available, metrics_rows, model_details


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_custom_artifact_metadata_and_comparison_rows(tmp_path: Path) -> None:
    artifact = tmp_path / "artifacts" / "lstm"
    artifact.mkdir(parents=True)
    (artifact / "model.pt").write_bytes(b"checkpoint")
    _write_json(artifact / "vocabulary.json", {"token_to_id": {"<pad>": 0}})
    _write_json(
        artifact / "model_config.json",
        {"model_name": "lstm", "max_length": 64, "embedding_dim": 100},
    )
    _write_json(
        artifact / "test_metrics.json",
        {
            "accuracy": 0.5,
            "macro_f1": 0.4,
            "model_size_mib": 1.2,
            "inference": {"milliseconds_per_example": 3.5},
        },
    )
    _write_json(artifact / "training_history.json", [{"epoch": 1, "validation_macro_f1": 0.4}])

    assert is_artifact_available("lstm", tmp_path)
    details = model_details("lstm", tmp_path)
    assert details["available"] is True
    assert details["max_length"] == 64
    assert details["history"] == [{"epoch": 1, "validation_macro_f1": 0.4}]

    rows = metrics_rows(tmp_path)
    lstm = rows.loc[rows["Model"] == "LSTM"].iloc[0]
    assert lstm["Status"] == "Ready"
    assert lstm["Macro F1"] == 0.4
    assert lstm["Latency (ms/example)"] == 3.5
