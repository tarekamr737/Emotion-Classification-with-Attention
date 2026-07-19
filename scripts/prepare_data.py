"""Prepare the conservative six-class GoEmotions data set on D:."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.data import prepare_go_emotions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="D: project root")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Rebuild prepared splits")
    args = parser.parse_args()
    report = prepare_go_emotions(args.root, seed=args.seed, force=args.force)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
