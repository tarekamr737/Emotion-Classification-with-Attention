"""Custom LSTM, GRU, and BiLSTM-with-attention classifiers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch
from torch import nn

ModelName = Literal["lstm", "gru", "bilstm_attention"]


@dataclass(frozen=True)
class SequenceModelConfig:
    model_name: ModelName
    vocabulary_size: int
    embedding_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.25
    num_labels: int = 6
    padding_idx: int = 0

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


class _SequenceClassifier(nn.Module):
    def __init__(
        self, config: SequenceModelConfig, embedding_weights: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocabulary_size,
            config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        if embedding_weights is not None:
            if embedding_weights.shape != self.embedding.weight.shape:
                raise ValueError("Embedding matrix shape does not match the model configuration.")
            self.embedding.weight.data.copy_(embedding_weights)
        self.embedding_dropout = nn.Dropout(config.dropout)

    def _lengths(self, attention_mask: torch.Tensor) -> torch.Tensor:
        return attention_mask.long().sum(dim=1).clamp(min=1).cpu()


class LSTMClassifier(_SequenceClassifier):
    def __init__(
        self, config: SequenceModelConfig, embedding_weights: torch.Tensor | None = None
    ) -> None:
        super().__init__(config, embedding_weights)
        self.encoder = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.num_labels)
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, self._lengths(attention_mask), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.encoder(packed)
        return {"logits": self.classifier(hidden[-1])}


class GRUClassifier(_SequenceClassifier):
    def __init__(
        self, config: SequenceModelConfig, embedding_weights: torch.Tensor | None = None
    ) -> None:
        super().__init__(config, embedding_weights)
        self.encoder = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.num_labels)
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, self._lengths(attention_mask), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        return {"logits": self.classifier(hidden[-1])}


class BiLSTMAttentionClassifier(_SequenceClassifier):
    """BiLSTM classifier with additive attention over non-padding tokens."""

    def __init__(
        self, config: SequenceModelConfig, embedding_weights: torch.Tensor | None = None
    ) -> None:
        super().__init__(config, embedding_weights)
        encoded_dim = config.hidden_dim * 2
        self.encoder = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.attention_projection = nn.Linear(encoded_dim, encoded_dim)
        self.attention_context = nn.Linear(encoded_dim, 1, bias=False)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(encoded_dim, config.num_labels)
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        embedded = self.embedding_dropout(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, self._lengths(attention_mask), batch_first=True, enforce_sorted=False
        )
        packed_outputs, _ = self.encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=input_ids.size(1)
        )
        scores = self.attention_context(torch.tanh(self.attention_projection(encoded))).squeeze(-1)
        scores = scores.masked_fill(~attention_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)
        return {"logits": self.classifier(pooled), "attention_weights": weights}


def create_sequence_model(
    config: SequenceModelConfig, embedding_weights: torch.Tensor | None = None
) -> _SequenceClassifier:
    """Instantiate a named custom classifier from its saved configuration."""

    constructors = {
        "lstm": LSTMClassifier,
        "gru": GRUClassifier,
        "bilstm_attention": BiLSTMAttentionClassifier,
    }
    try:
        return constructors[config.model_name](config, embedding_weights)
    except KeyError as error:
        raise ValueError(f"Unsupported model: {config.model_name}") from error
