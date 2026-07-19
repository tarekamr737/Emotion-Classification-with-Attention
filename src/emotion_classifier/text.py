"""Shared text cleaning and tokenization for sequence models and inference."""

from __future__ import annotations

import re
import unicodedata

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"[\w']+|[!?]", flags=re.UNICODE)


def clean_text(text: str) -> str:
    """Normalize text without discarding emotion-carrying ! and ? punctuation."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).strip()
    normalized = _URL_PATTERN.sub(" <url> ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized


def tokenize_text(text: str) -> list[str]:
    """Lowercase tokenizer that retains words, apostrophes, exclamation, and question marks."""

    return _TOKEN_PATTERN.findall(clean_text(text).lower())


def validate_inference_text(text: str, max_characters: int = 2_000) -> tuple[str, bool]:
    """Return sanitized text and whether the input had to be shortened."""

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Enter some text before requesting a prediction.")
    was_truncated = len(cleaned) > max_characters
    return cleaned[:max_characters], was_truncated
