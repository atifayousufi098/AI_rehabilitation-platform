"""Label encoding for rehab exercise correctness classification."""
from __future__ import annotations

from typing import Dict, List, Optional

# Canonical label map: label string → class index
LABELS: Dict[str, int] = {
    "correct":   1,
    "incorrect": 0,
    # Aliases
    "good":      1,
    "bad":       0,
    "right":     1,
    "wrong":     0,
    "1":         1,
    "0":         0,
}

# Reverse map: class index → canonical name
LABEL_NAMES: Dict[int, str] = {0: "incorrect", 1: "correct"}

NUM_CLASSES = 2


def encode_label(label: str) -> int:
    """Encode a label string to class index. Raises KeyError if unknown."""
    key = str(label).lower().strip()
    if key not in LABELS:
        raise KeyError(f"Unknown label {label!r}. Valid: {list(LABELS)}")
    return LABELS[key]


def decode_label(index: int) -> str:
    """Decode class index to canonical label string."""
    if index not in LABEL_NAMES:
        raise KeyError(f"Unknown class index {index}. Valid: {list(LABEL_NAMES)}")
    return LABEL_NAMES[index]


def encode_batch(labels: List[str]) -> List[int]:
    return [encode_label(l) for l in labels]


def decode_batch(indices: List[int]) -> List[str]:
    return [decode_label(i) for i in indices]


class LabelEncoder:
    """Stateful encoder that can be fitted on observed label sets."""

    def __init__(self) -> None:
        self._label_to_idx: Dict[str, int] = dict(LABELS)
        self._idx_to_label: Dict[int, str] = dict(LABEL_NAMES)

    def fit(self, labels: List[str]) -> "LabelEncoder":
        unique = sorted(set(str(l).lower().strip() for l in labels))
        for i, label in enumerate(unique):
            if label not in self._label_to_idx:
                idx = max(self._idx_to_label.keys(), default=-1) + 1
                self._label_to_idx[label] = idx
                self._idx_to_label[idx] = label
        return self

    def transform(self, labels: List[str]) -> List[int]:
        return [self._label_to_idx[str(l).lower().strip()] for l in labels]

    def inverse_transform(self, indices: List[int]) -> List[str]:
        return [self._idx_to_label[i] for i in indices]

    @property
    def classes_(self) -> List[str]:
        return [self._idx_to_label[i] for i in sorted(self._idx_to_label)]

    @property
    def num_classes(self) -> int:
        return len(self._idx_to_label)
