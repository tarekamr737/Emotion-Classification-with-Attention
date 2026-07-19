from __future__ import annotations

from types import SimpleNamespace

import torch

from emotion_classifier.inference import TransformerPredictor


class _TokenBatch(dict[str, torch.Tensor]):
    def to(self, _device: torch.device) -> _TokenBatch:
        return self


class _Tokenizer:
    def __call__(self, _text: str, **_kwargs: object) -> _TokenBatch:
        return _TokenBatch(
            {
                "input_ids": torch.tensor([[101, 2047, 102]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        )

    def tokenize(self, _text: str) -> list[str]:
        return ["new"]


class _TransformerModel:
    def eval(self) -> _TransformerModel:
        return self

    def __call__(self, **_kwargs: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=torch.tensor([[3.0, 1.0, 0.0, -1.0, -2.0, -3.0]]))


def test_transformer_predictor_returns_all_six_probabilities() -> None:
    predictor = TransformerPredictor(_Tokenizer(), _TransformerModel(), 8, torch.device("cpu"))

    prediction = predictor.predict("A new example.")

    assert prediction.emotion == "joy"
    assert len(prediction.probabilities) == 6
    assert abs(sum(prediction.probabilities.values()) - 1.0) < 1e-6
    assert prediction.attention is None
