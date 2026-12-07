"""Verified D01/F2 data access, consolidated from the original research modules."""

# Original research/datasets/loader.py
import json
import re

from hashlib import sha256
from pathlib import Path


class DatasetError(ValueError):
    """Dataset provenance, integrity or permission error."""


PERMISSIONS = {
    "audit": "audit_approved",
    "training": "training_approved",
}


def unique_json_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise DatasetError("Duplicate JSON object key.")

        result[key] = value

    return result


def reject_constant(value):
    raise DatasetError("Non-finite JSON constant.")


def decode_json(content):
    try:
        return json.loads(
            content.decode("utf-8-sig"),
            object_pairs_hook=unique_json_object,
            parse_constant=reject_constant,
        )
    except (UnicodeError, json.JSONDecodeError):
        raise DatasetError("Invalid UTF-8 JSON content.") from None


def load_catalogue(path):
    catalogue = decode_json(Path(path).read_bytes())

    if not isinstance(catalogue, dict):
        raise DatasetError("Invalid catalogue structure.")

    if (
        type(catalogue.get("schema_version")) is not int
        or catalogue["schema_version"] != 1
    ):
        raise DatasetError("Unsupported catalogue schema.")

    sources = catalogue.get("sources")

    if not isinstance(sources, list) or not sources:
        raise DatasetError("Catalogue contains no sources.")

    identifiers = set()

    for source in sources:

        if not isinstance(source, dict):
            raise DatasetError("Invalid source entry.")

        source_id = source.get("id")

        if not isinstance(source_id, str) or not source_id:
            raise DatasetError("Invalid source identifier.")

        if source_id in identifiers:
            raise DatasetError("Duplicate source identifier.")

        identifiers.add(source_id)

    return catalogue


def get_source(catalogue, source_id):

    matches = [
        source
        for source in catalogue["sources"]
        if source["id"] == source_id
    ]

    if len(matches) != 1:
        raise DatasetError("Unknown or ambiguous dataset source.")

    return matches[0]


def validate_snapshot_metadata(source):

    filename = source.get("filename")

    if (
        not isinstance(filename, str)
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json",
            filename,
        )
    ):
        raise DatasetError("Invalid dataset filename.")

    fingerprint = source.get("snapshot_sha256")

    if (
        not isinstance(fingerprint, str)
        or not re.fullmatch(r"[a-f0-9]{64}", fingerprint)
        or fingerprint != source.get("expected_sha256")
    ):
        raise DatasetError("Invalid snapshot fingerprint.")

    for field in ("snapshot_bytes", "expected_records"):

        value = source.get(field)

        if type(value) is not int or value <= 0:
            raise DatasetError(
                f"Invalid snapshot metadata: {field}"
            )

    verification = source.get("snapshot_verification")

    if (
        not isinstance(verification, dict)
        or verification.get("status") != "verified"
    ):
        raise DatasetError("Dataset snapshot is not verified.")


def load_snapshot(
    catalogue,
    source_id,
    raw_directory,
    *,
    purpose,
):
    """Load a verified snapshot without changing its records."""

    if purpose not in PERMISSIONS:
        raise DatasetError("Unsupported dataset usage purpose.")

    source = get_source(catalogue, source_id)

    permission = PERMISSIONS[purpose]

    if source.get(permission) is not True:
        raise DatasetError(
            f"Dataset is not approved for {purpose}."
        )

    validate_snapshot_metadata(source)

    root = Path(raw_directory).resolve()
    path = (root / source["filename"]).resolve()

    if path.parent != root:
        raise DatasetError("Dataset path escapes raw directory.")

    content = path.read_bytes()

    if len(content) != source["snapshot_bytes"]:
        raise DatasetError("Snapshot size mismatch.")

    if sha256(content).hexdigest() != source["snapshot_sha256"]:
        raise DatasetError("Snapshot SHA256 mismatch.")

    records = decode_json(content)

    if not isinstance(records, list):
        raise DatasetError("Dataset must contain a JSON list.")

    if len(records) != source["expected_records"]:
        raise DatasetError("Snapshot record count mismatch.")

    return records


# Original research/datasets/schema.py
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


# Original research/datasets/normalization.py
import unicodedata

from collections import Counter, defaultdict
from hashlib import sha256


NORMALIZATION_VERSION = "1.0.0"


def normalize_text(text):
    """Produce a comparison string without editing the source."""

    return " ".join(
        unicodedata.normalize("NFC", text).split()
    )


def normalized_fingerprint(text):

    return sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()


def analyze_normalized_duplicates(records):

    records = list(records)

    groups = defaultdict(list)
    case_groups = defaultdict(set)
    granularities = defaultdict(set)

    decisions = {}
    counts = Counter()

    for record in records:

        if record.quality_flags:
            decisions[record.record_id] = "structural_exclusion"
            continue

        normalized = normalize_text(record.text)

        fingerprint = normalized_fingerprint(record.text)

        key = (record.granularity, fingerprint)

        groups[key].append(record)

        case_groups[
            (record.granularity, normalized.casefold())
        ].add(fingerprint)

        granularities[fingerprint].add(record.granularity)

    for members in groups.values():

        labels = {
            record.raw_label
            for record in members
        }

        if len(members) > 1:

            counts["duplicate_groups"] += 1
            counts["records_in_duplicate_groups"] += len(members)

            if len({
                record.text_sha256
                for record in members
            }) > 1:

                counts["normalization_variant_groups"] += 1

            if len({
                record.source_id
                for record in members
            }) > 1:

                counts["cross_source_groups"] += 1

        if len(labels) > 1:

            counts["conflicting_groups"] += 1

            for record in members:
                decisions[record.record_id] = "label_conflict"

            continue

        if members[0].label_kind != "canonical":

            for record in members:
                decisions[record.record_id] = "intermediate_label"

            continue

        ordered = sorted(
            members,
            key=lambda record: record.record_id,
        )

        decisions[ordered[0].record_id] = "retain"

        for record in ordered[1:]:
            decisions[record.record_id] = "redundant_copy"

    retained = [
        record
        for record in records
        if decisions[record.record_id] == "retain"
    ]

    counts["case_variant_groups"] = sum(
        len(fingerprints) > 1
        for fingerprints in case_groups.values()
    )

    counts["cross_granularity_groups"] = sum(
        len(values) > 1
        for values in granularities.values()
    )

    dispositions = Counter(decisions.values())

    assert len(decisions) == len(records)
    assert sum(dispositions.values()) == len(records)

    report = {
        "normalization_version": NORMALIZATION_VERSION,
        "input_records": len(records),
        "retained_records": len(retained),
        "dispositions": dict(sorted(dispositions.items())),
        "duplicate_statistics": dict(sorted(counts.items())),
    }

    return retained, decisions, report


# Original research/datasets/frozen.py
from collections import Counter
from hashlib import sha256
from pathlib import Path



LOCK_PATH = Path(__file__).with_name("frozen_partition.json")
CATALOGUE_PATH = Path(__file__).with_name("catalogue.json")


def verify_digest(path, expected):

    actual = sha256(path.read_bytes()).hexdigest()

    if actual != expected:
        raise RuntimeError(f"Fingerprint mismatch: {path.name}")


def validate_membership(records, membership, retained_ids, lock):

    eligible = {
        record.record_id
        for record in records
        if not record.quality_flags
    }

    seen = set()
    retained = set()
    partitions = Counter()
    families = {}
    content_families = {}

    for row in membership:

        record_id = row["record_id"]
        partition = row["partition"]

        if record_id in seen:
            raise RuntimeError("Duplicate manifest record.")

        if record_id not in eligible:
            raise RuntimeError("Unknown or excluded record.")

        if partition not in lock["partition_counts"]:
            raise RuntimeError("Invalid partition.")

        if type(row["retained"]) is not bool:
            raise RuntimeError("Invalid retention flag.")

        seen.add(record_id)

        for lookup, key in (
            (families, row["family_id"]),
            (content_families, row["content_family_id"]),
        ):

            previous = lookup.setdefault(key, partition)

            if previous != partition:
                raise RuntimeError("Family crosses partitions.")

        if row["retained"]:

            retained.add(record_id)
            partitions[partition] += 1

    if seen != eligible:
        raise RuntimeError("Incomplete manifest.")

    if retained != set(retained_ids):
        raise RuntimeError("Retention mismatch.")

    if len(seen) != lock["eligible_original_records"]:
        raise RuntimeError("Original record count mismatch.")

    if len(retained) != lock["retained_records"]:
        raise RuntimeError("Retained record count mismatch.")

    if len(families) != lock["assigned_families"]:
        raise RuntimeError("Family count mismatch.")

    if dict(partitions) != lock["partition_counts"]:
        raise RuntimeError("Partition count mismatch.")


def load_frozen_partition(raw_dir, manifest_path, partition):

    if partition not in {"train", "validation"}:
        raise ValueError("Only development partitions are accessible.")

    lock = decode_json(LOCK_PATH.read_bytes())

    if (
        lock["status"] != "frozen"
        or lock["grouping_policy"] != "F2"
        or lock["partition_version"] != "1.1.0"
    ):
        raise RuntimeError("Unexpected frozen configuration.")

    verify_digest(
        CATALOGUE_PATH, lock["catalogue_sha256"]
    )

    verify_digest(
        manifest_path, lock["manifest_sha256"]
    )

    catalogue = load_catalogue(CATALOGUE_PATH)

    records = []

    for source in catalogue["sources"]:

        raw = load_snapshot(
            catalogue,
            source["id"],
            raw_dir,
            purpose="training",
        )

        records.extend(
            canonicalize_snapshot(raw, source)
        )

    retained, _, _ = analyze_normalized_duplicates(records)

    membership = decode_json(
        manifest_path.read_bytes()
    )["membership"]

    validate_membership(
        records,
        membership,
        {record.record_id for record in retained},
        lock,
    )

    training = {
        row["record_id"]: row["family_id"]
        for row in membership
        if row["retained"] and row["partition"] == partition
    }

    selected = [
        record for record in records
        if record.record_id in training
    ]

    return selected, training


def load_frozen_training(raw_dir, manifest_path):

    return load_frozen_partition(
        raw_dir, manifest_path, "train"
    )
