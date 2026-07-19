"""PyTorch dataset adapters used by the custom sequence classifiers."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset

from .vocabulary import Vocabulary


class SequenceDataset(Dataset[dict[str, Any]]):
    """Encode a prepared dataframe for fixed-length sequence classification."""

    def __init__(self, frame: Any, vocabulary: Vocabulary, max_length: int) -> None:
        self.texts = frame["text"].tolist()
        self.labels = frame["label_id"].astype(int).tolist()
        self.vocabulary = vocabulary
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ids, mask, _ = self.vocabulary.encode_text(self.texts[index], self.max_length)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.bool),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }
