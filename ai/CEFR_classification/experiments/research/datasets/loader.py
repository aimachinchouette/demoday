"""Read-only loading of verified and authorized dataset snapshots."""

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
