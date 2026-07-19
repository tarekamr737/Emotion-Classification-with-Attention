"""Vocabulary construction and fixed-length sequence encoding."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .text import tokenize_text

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass(frozen=True)
class Vocabulary:
    token_to_id: dict[str, int]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def encode_tokens(self, tokens: Sequence[str], max_length: int) -> tuple[list[int], list[int]]:
        """Encode and right-pad tokens, returning ids and a 1/0 attention mask."""

        if max_length < 1:
            raise ValueError("max_length must be at least one")
        truncated = tokens[:max_length]
        ids = [self.token_to_id.get(token, self.unk_id) for token in truncated]
        mask = [1] * len(ids)
        pad_width = max_length - len(ids)
        ids.extend([self.pad_id] * pad_width)
        mask.extend([0] * pad_width)
        return ids, mask

    def encode_text(self, text: str, max_length: int) -> tuple[list[int], list[int], list[str]]:
        tokens = tokenize_text(text)[:max_length]
        ids, mask = self.encode_tokens(tokens, max_length)
        return ids, mask, tokens

    def save(self, destination: str | Path) -> None:
        Path(destination).write_text(
            json.dumps({"token_to_id": self.token_to_id}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, source: str | Path) -> Vocabulary:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
        return cls(
            token_to_id={str(key): int(value) for key, value in payload["token_to_id"].items()}
        )


def build_vocabulary(
    texts: Iterable[str], *, min_frequency: int = 2, max_size: int = 30_000
) -> Vocabulary:
    """Create a deterministic vocabulary from training text only."""

    if min_frequency < 1:
        raise ValueError("min_frequency must be at least one")
    counts = Counter(token for text in texts for token in tokenize_text(text))
    candidates = [
        token
        for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_frequency
    ][: max(0, max_size - 2)]
    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    token_to_id.update({token: index for index, token in enumerate(candidates, start=2)})
    return Vocabulary(token_to_id=token_to_id)
