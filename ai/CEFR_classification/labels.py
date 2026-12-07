"""Canonical CEFR labels used by every classifier.

If the project already has a labels.py, keep that file and make sure LABELS
uses the exact order expected by the datasets and all model implementations.
"""

LABELS: tuple[str, ...] = ("A1", "A2", "B1", "B2", "C1", "C2")
LABEL_TO_ID: dict[str, int] = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {index: label for label, index in LABEL_TO_ID.items()}
