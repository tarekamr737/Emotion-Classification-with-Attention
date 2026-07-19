"""Lightweight, file-based loading of pretrained GloVe-style embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .vocabulary import Vocabulary


def build_embedding_matrix(
    vocabulary: Vocabulary,
    glove_path: str | Path,
    *,
    embedding_dim: int,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build a matrix from a local GloVe/FastText text file without loading all vectors.

    Only vocabulary terms are retained in memory. The padding row is all zeros;
    unseen words receive deterministic small random values.
    """

    source = Path(glove_path)
    if not source.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {source}. "
            "Download it to D: or train with --random-embeddings."
        )
    generator = np.random.default_rng(seed)
    matrix = generator.normal(0.0, 0.05, size=(vocabulary.size, embedding_dim)).astype(np.float32)
    matrix[vocabulary.pad_id] = 0.0
    found = 0
    wanted = set(vocabulary.token_to_id)
    with source.open("r", encoding="utf-8", errors="ignore") as vectors:
        for line in vectors:
            parts = line.rstrip().split(" ")
            if len(parts) != embedding_dim + 1:
                continue
            token = parts[0]
            if token not in wanted:
                continue
            try:
                matrix[vocabulary.token_to_id[token]] = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            found += 1
    return matrix, {
        "embedding_dim": float(embedding_dim),
        "vocabulary_size": float(vocabulary.size),
        "covered_tokens": float(found),
        "coverage": round(found / max(vocabulary.size - 2, 1), 4),
    }
