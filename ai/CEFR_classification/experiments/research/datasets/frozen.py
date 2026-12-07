"""Verified access to the frozen CEFR dataset."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from research.datasets.loader import (
    decode_json,
    load_catalogue,
    load_snapshot,
)
from research.datasets.schema import canonicalize_snapshot
from research.datasets.normalization import (
    analyze_normalized_duplicates,
)


LOCK_PATH = Path("research/datasets/frozen_partition.json")
CATALOGUE_PATH = Path("research/datasets/catalogue.json")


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
