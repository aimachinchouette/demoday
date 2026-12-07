"""Deterministic grouped stratification across both granularities."""

from collections import Counter, defaultdict
from hashlib import sha256

PARTITION_VERSION = "1.1.0"
SEED = 42

RATIOS = {
    "train": 0.60,
    "validation": 0.20,
    "test": 0.20,
}

WEIGHTS = {
    "records": 1.00,
    "families": 0.50,
    "sources": 0.25,
    "redundancy": 1.00,
}


def stable_hash(value, seed):
    return sha256(
        f"{seed}:{value}".encode("utf-8")
    ).hexdigest()


def stratum(record):
    return f"{record.granularity}.{record.cefr_level}"


def build_vectors(records, membership):

    lookup = {
        record.record_id: record
        for record in records
    }

    vectors = defaultdict(Counter)
    seen = set()

    for row in membership:

        record_id = row["record_id"]
        family_id = row["family_id"]

        if record_id in seen:
            raise ValueError("Duplicate record membership.")

        seen.add(record_id)

        record = lookup[record_id]

        if record.quality_flags:
            raise ValueError("Structurally invalid family member.")

        if type(row["retained"]) is not bool:
            raise ValueError("Invalid retention flag.")

        vector = vectors[family_id]

        if not row["retained"]:
            continue

        if not record.canonical_candidate:
            raise ValueError("Invalid retained record.")

        key = stratum(record)

        vector[f"records.{key}"] += 1
        vector[f"families.{key}"] = 1

        vector[
            f"sources.{key}.{record.source_id}"
        ] += 1

    expected = {
        record.record_id
        for record in records
        if not record.quality_flags
    }

    if seen != expected:
        raise ValueError("Incomplete family membership.")

    for vector in vectors.values():

        for key, value in list(vector.items()):

            if key.startswith("records.") and value > 1:

                label = key.removeprefix("records.")

                vector[f"redundancy.{label}"] = value - 1

    return dict(vectors)


def assign_partitions(records, membership, seed=SEED):

    vectors = build_vectors(records, membership)

    totals = Counter()

    for vector in vectors.values():
        totals.update(vector)

    if not totals:
        raise ValueError("No retained records.")

    for key, count in totals.items():

        if key.startswith("families.") and count < 3:
            raise ValueError(
                f"Insufficient family support: {key}"
            )

    targets = {
        partition: {
            key: total * ratio
            for key, total in totals.items()
        }
        for partition, ratio in RATIOS.items()
    }

    current = {
        partition: Counter()
        for partition in RATIOS
    }

    def priority(item):

        family_id, vector = item

        shares = [
            value / totals[key]
            for key, value in sorted(vector.items())
            if key.startswith(("records.", "redundancy."))
        ]

        return (
            -max(shares, default=0),
            -sum(shares),
            stable_hash(family_id, seed),
        )

    ordered = sorted(
        vectors.items(),
        key=priority,
    )

    assignments = {}

    for family_id, vector in ordered:

        if not vector:

            # Families containing only excluded records
            # receive an assignment without changing
            # the canonical dataset distribution.

            bucket = int(
                stable_hash(family_id, seed)[:8], 16
            ) % 100

            partition = (
                "train" if bucket < 60
                else "validation" if bucket < 80
                else "test"
            )

        else:

            def cost(partition):

                delta = 0.0

                for key, value in sorted(vector.items()):

                    target = targets[partition][key]
                    before = current[partition][key]
                    after = before + value

                    weight = WEIGHTS[key.split(".", 1)[0]]

                    delta += weight * RATIOS[partition] * (
                        ((after - target) / target) ** 2
                        - ((before - target) / target) ** 2
                    )

                return (
                    delta,
                    stable_hash(
                        f"{family_id}:{partition}", seed
                    ),
                )

            partition = min(RATIOS, key=cost)

        assignments[family_id] = partition
        current[partition].update(vector)

    for partition in RATIOS:

        missing = [
            key
            for key in totals
            if key.startswith("records.")
            and current[partition][key] == 0
        ]

        if missing:
            raise RuntimeError(
                f"Missing CEFR strata in {partition}: {missing}"
            )

    for key, total in totals.items():

        if sum(
            current[p][key] for p in RATIOS
        ) != total:
            raise RuntimeError(
                f"Partition accounting mismatch: {key}"
            )

    return assignments


def build_partition_manifest(membership, assignments):

    families = {
        row["family_id"] for row in membership
    }

    if set(assignments) != families:
        raise ValueError("Incomplete family assignments.")

    if not set(assignments.values()) <= set(RATIOS):
        raise ValueError("Invalid partition assignment.")

    return [
        {
            **row,
            "partition": assignments[row["family_id"]],
        }
        for row in sorted(
            membership,
            key=lambda row: row["record_id"],
        )
    ]


def summarize_partitions(records, manifest):

    lookup = {
        record.record_id: record
        for record in records
    }

    result = {}

    for partition, ratio in RATIOS.items():

        members = [
            row for row in manifest
            if row["partition"] == partition
        ]

        retained = [
            row for row in members
            if row["retained"]
        ]

        labels = Counter()
        granularities = Counter()
        sources = Counter()
        family_support = defaultdict(set)

        for row in retained:

            record = lookup[row["record_id"]]

            key = stratum(record)

            labels[key] += 1
            granularities[record.granularity] += 1
            sources[f"{key}.{record.source_id}"] += 1

            family_support[key].add(row["family_id"])

        result[partition] = {
            "target_ratio": ratio,
            "original_records": len(members),
            "retained_records": len(retained),
            "families": len({
                row["family_id"] for row in members
            }),
            "retained_families": len({
                row["family_id"] for row in retained
            }),
            "by_granularity": dict(granularities),
            "by_stratum": dict(sorted(labels.items())),
            "by_source_and_stratum": dict(sorted(sources.items())),
            "within_class_redundancy": {
                key: labels[key] - len(family_support[key])
                for key in sorted(labels)
            },
            "family_support": {
                key: len(values)
                for key, values in sorted(family_support.items())
            },
        }

    return result
