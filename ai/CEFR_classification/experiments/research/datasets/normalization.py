"""Conservative comparison normalization for CEFR datasets."""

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
