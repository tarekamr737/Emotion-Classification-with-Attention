"""Canonical labels and the conservative GoEmotions mapping policy."""

from __future__ import annotations

EMOTION_LABELS: tuple[str, ...] = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
)
LABEL_TO_ID = {label: index for index, label in enumerate(EMOTION_LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}

# GoEmotions exposes 28 labels. We train only on examples whose complete raw-label
# set contains exactly one of these target labels. This avoids manufacturing a
# single target for mixed-emotion or unsupported examples.
GO_EMOTIONS_TARGETS = frozenset(EMOTION_LABELS)

MAPPING_POLICY = {
    "policy": "single_supported_label_only",
    "included": list(EMOTION_LABELS),
    "excluded": "Examples with no supported label, multiple labels, or any additional raw label.",
    "rationale": (
        "GoEmotions is multi-label. Keeping only unambiguous, single-label examples makes a "
        "six-class softmax target defensible and reproducible."
    ),
}
