"""Artifact loading and consistent prediction objects for the app and tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import detect_device
from .labels import EMOTION_LABELS, ID_TO_LABEL
from .models import SequenceModelConfig, create_sequence_model
from .text import tokenize_text, validate_inference_text
from .vocabulary import Vocabulary


@dataclass(frozen=True)
class Prediction:
    emotion: str
    confidence: float
    probabilities: dict[str, float]
    input_was_truncated: bool
    sequence_was_truncated: bool
    attention: list[tuple[str, float]] | None = None


class CustomPredictor:
    """Load a saved custom model artifact and expose one-text inference."""

    def __init__(
        self, model: torch.nn.Module, vocabulary: Vocabulary, max_length: int, device: torch.device
    ):
        self.model = model.eval()
        self.vocabulary = vocabulary
        self.max_length = max_length
        self.device = device

    @classmethod
    def load(
        cls, artifact_directory: str | Path, device_name: str | None = None
    ) -> CustomPredictor:
        artifact_dir = Path(artifact_directory)
        config_payload = json.loads(
            (artifact_dir / "model_config.json").read_text(encoding="utf-8")
        )
        max_length = int(config_payload.pop("max_length"))
        config = SequenceModelConfig(**config_payload)
        device = torch.device(device_name or detect_device())
        checkpoint = torch.load(artifact_dir / "model.pt", map_location=device, weights_only=False)
        model = create_sequence_model(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, Vocabulary.load(artifact_dir / "vocabulary.json"), max_length, device)

    @torch.inference_mode()
    def predict(self, text: str) -> Prediction:
        cleaned, input_was_truncated = validate_inference_text(text)
        original_tokens = tokenize_text(cleaned)
        ids, mask, visible_tokens = self.vocabulary.encode_text(cleaned, self.max_length)
        output = self.model(
            torch.tensor([ids], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )
        scores = torch.softmax(output["logits"], dim=1).squeeze(0).detach().cpu().tolist()
        probabilities = {
            label: float(score) for label, score in zip(EMOTION_LABELS, scores, strict=True)
        }
        top_index = int(torch.tensor(scores).argmax().item())
        attention: list[tuple[str, float]] | None = None
        if "attention_weights" in output:
            raw_attention = output["attention_weights"].squeeze(0).detach().cpu().tolist()
            attention = list(zip(visible_tokens, raw_attention[: len(visible_tokens)], strict=True))
        return Prediction(
            emotion=ID_TO_LABEL[top_index],
            confidence=probabilities[ID_TO_LABEL[top_index]],
            probabilities=probabilities,
            input_was_truncated=input_was_truncated,
            sequence_was_truncated=len(original_tokens) > self.max_length,
            attention=attention,
        )


class TransformerPredictor:
    """Load a fine-tuned DistilBERT artifact saved by ``train_transformer.py``."""

    def __init__(self, tokenizer: Any, model: Any, max_length: int, device: torch.device):
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.max_length = max_length
        self.device = device

    @classmethod
    def load(
        cls, artifact_directory: str | Path, device_name: str | None = None
    ) -> TransformerPredictor:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        artifact_dir = Path(artifact_directory)
        metadata = json.loads((artifact_dir / "model_metadata.json").read_text(encoding="utf-8"))
        device = torch.device(device_name or detect_device())
        tokenizer = AutoTokenizer.from_pretrained(artifact_dir)
        model = AutoModelForSequenceClassification.from_pretrained(artifact_dir).to(device)
        return cls(tokenizer, model, int(metadata["max_length"]), device)

    @torch.inference_mode()
    def predict(self, text: str) -> Prediction:
        cleaned, input_was_truncated = validate_inference_text(text)
        encoded = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        logits = self.model(**encoded).logits
        scores = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
        probabilities = {
            label: float(score) for label, score in zip(EMOTION_LABELS, scores, strict=True)
        }
        top_index = int(torch.tensor(scores).argmax().item())
        token_count = len(self.tokenizer.tokenize(cleaned))
        return Prediction(
            emotion=ID_TO_LABEL[top_index],
            confidence=probabilities[ID_TO_LABEL[top_index]],
            probabilities=probabilities,
            input_was_truncated=input_was_truncated,
            sequence_was_truncated=token_count > self.max_length - 2,
        )
