"""Runtime configuration, reproducibility, and D:-local project paths."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SEED = 42


@dataclass(frozen=True)
class ProjectPaths:
    """All writable application data stays beneath the project root on D:."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def cache(self) -> Path:
        return self.root / ".cache"

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> ProjectPaths:
        resolved_root = Path(root or os.environ.get("EMOTION_PROJECT_ROOT", Path.cwd())).resolve()
        return cls(root=resolved_root)

    def ensure(self) -> None:
        for path in (self.data, self.artifacts, self.checkpoints, self.cache):
            path.mkdir(parents=True, exist_ok=True)


def configure_d_local_caches(root: str | Path | None = None) -> ProjectPaths:
    """Point package caches and temporary files into the D: project workspace.

    Call this before importing ``datasets`` or ``transformers`` in scripts. It
    prevents Hugging Face downloads and Python temporary artifacts from adding
    pressure to the C: drive.
    """

    paths = ProjectPaths.from_root(root)
    paths.ensure()
    hf_home = paths.cache / "huggingface"
    pip_cache = paths.cache / "pip"
    temp_dir = paths.cache / "tmp"
    for path in (hf_home, pip_cache, temp_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("PIP_CACHE_DIR", str(pip_cache))
    os.environ.setdefault("TEMP", str(temp_dir))
    os.environ.setdefault("TMP", str(temp_dir))
    return paths


def set_reproducible_seed(seed: int = DEFAULT_SEED) -> None:
    """Configure deterministic pseudo-random behavior where practical."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except RuntimeError:
            pass
    except ImportError:
        pass


def detect_device() -> str:
    """Return the best available PyTorch device without requiring GPU support."""

    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
