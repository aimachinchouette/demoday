"""Canonical representation of CEFR source records."""

import re
import unicodedata

from dataclasses import dataclass
from hashlib import sha256


SCHEMA_VERSION = 1

CANONICAL_LABELS = (
    "A1", "A2", "B1", "B2", "C1", "C2"
)

INTERMEDIATE_LABELS = (
    "A1+", "A2+", "B1+", "B2+", "C1+"
)


@dataclass(frozen=True)
class CanonicalRecord:
    record_id: str
    source_id: str
    snapshot_sha256: str
    source_row: int
    granularity: str
    text: str | None
    text_sha256: str | None
    raw_label: str | None
    cefr_level: str | None
    label_kind: str
    title: str | None
    license: str | None
    quality_flags: tuple[str, ...]

    @property
    def canonical_candidate(self):
        """Structural eligibility, not permission to train."""
        return (
            self.label_kind == "canonical"
            and not self.quality_flags
        )


def optional_string(value):
    return value if isinstance(value, str) else None


def classify_label(label):

    if label in CANONICAL_LABELS:
        return label, "canonical"

    if label in INTERMEDIATE_LABELS:
        return None, "intermediate"

    return None, "unsupported"


def make_record_id(source_id, snapshot_sha256, row):

    identity = (
        f"{source_id}:{snapshot_sha256}:{row}"
    )

    return sha256(
        identity.encode("utf-8")
    ).hexdigest()


def canonicalize_record(raw, source, row):

    if type(row) is not int or row < 0:
        raise ValueError("Invalid source row.")

    source_id = source["id"]
    snapshot = source["snapshot_sha256"]
    granularity = source["granularity"]

    if granularity not in ("sentence", "document"):
        raise ValueError("Invalid granularity.")

    if not re.fullmatch(r"[a-f0-9]{64}", snapshot):
        raise ValueError("Invalid snapshot fingerprint.")

    flags = []

    if not isinstance(raw, dict):
        flags.append("invalid_record")
        raw = {}

    text = optional_string(raw.get("text"))
    text_hash = None

    if text is None:
        flags.append("missing_or_invalid_text")

    elif not text.strip():
        flags.append("empty_text")

    else:
        try:
            text_hash = sha256(
                text.encode("utf-8")
            ).hexdigest()

        except UnicodeEncodeError:
            flags.append("invalid_unicode")

        if not any(char.isalpha() for char in text):
            flags.append("no_alphabetic_content")

        if any(
            unicodedata.category(char) == "Cc"
            and char not in "\n\r\t"
            for char in text
        ):
            flags.append("unexpected_control_character")

    raw_label = optional_string(
        raw.get("cefr_level")
    )

    cefr_level, label_kind = classify_label(raw_label)

    if label_kind == "unsupported":
        flags.append("unsupported_label")

    expected_format = {
        "sentence": "sentence-level",
        "document": "document-level",
    }[granularity]

    if raw.get("format") != expected_format:
        flags.append("format_mismatch")

    if raw.get("lang") != "en":
        flags.append("language_mismatch")

    if raw.get("category") != "reference":
        flags.append("category_mismatch")

    observed = source.get("observed_metadata", {})

    expected_source = observed.get("source_name")

    if (
        expected_source is not None
        and raw.get("source_name") != expected_source
    ):
        flags.append("source_name_mismatch")

    license_value = optional_string(raw.get("license"))

    if not license_value or not license_value.strip():
        flags.append("missing_license_metadata")

    expected_license = observed.get("row_license")

    if (
        expected_license is not None
        and license_value != expected_license
    ):
        flags.append("license_metadata_mismatch")

    return CanonicalRecord(
        record_id=make_record_id(
            source_id, snapshot, row
        ),
        source_id=source_id,
        snapshot_sha256=snapshot,
        source_row=row,
        granularity=granularity,
        text=text,
        text_sha256=text_hash,
        raw_label=raw_label,
        cefr_level=cefr_level,
        label_kind=label_kind,
        title=optional_string(raw.get("title")),
        license=license_value,
        quality_flags=tuple(flags),
    )


def canonicalize_snapshot(records, source):
    """Preserve every source row, including invalid records."""

    return [
        canonicalize_record(raw, source, row)
        for row, raw in enumerate(records)
    ]
