"""Reproducible training-only class balancing."""

import random

from collections import Counter, defaultdict

from research.datasets.schema import CANONICAL_LABELS


BALANCING_VERSION = "1.0.0"

STRATEGIES = (
    "natural",
    "strict",
    "cap2",
    "cap4",
    "weighted",
    "oversample",
    "size_matched",
)

EXPERIMENT_IDS = {
    "natural": "D01",
    "strict": "D06",
    "cap2": "D07a",
    "cap4": "D07b",
    "weighted": "D08",
    "oversample": "D09",
    "size_matched": "D10",
}


def proportional_targets(counts, target_size):

    total = sum(counts.values())

    if not 0 < target_size <= total:
        raise ValueError("Invalid target size.")

    targets = {
        label: count * target_size // total
        for label, count in counts.items()
    }

    remaining = target_size - sum(targets.values())

    order = sorted(
        counts,
        key=lambda label: (
            -(counts[label] * target_size % total),
            label,
        ),
    )

    for label in order[:remaining]:
        targets[label] += 1

    return targets


def balance_records(records, strategy, seed=42):

    if strategy not in STRATEGIES:
        raise ValueError("Unknown balancing strategy.")

    records = sorted(
        records,
        key=lambda record: record.record_id,
    )

    if len({r.record_id for r in records}) != len(records):
        raise ValueError("Duplicate input records.")

    if len({r.granularity for r in records}) != 1:
        raise ValueError("Balance each granularity separately.")

    groups = defaultdict(list)

    for record in records:
        groups[record.cefr_level].append(record)

    if set(groups) != set(CANONICAL_LABELS):
        raise ValueError("Incomplete CEFR class coverage.")

    counts = {
        label: len(groups[label])
        for label in CANONICAL_LABELS
    }

    smallest = min(counts.values())
    largest = max(counts.values())

    rng = random.Random(seed)

    if strategy in {"natural", "weighted"}:

        selected = records.copy()

    elif strategy in {"strict", "cap2", "cap4", "size_matched"}:

        if strategy == "size_matched":

            targets = proportional_targets(
                counts,
                smallest * len(CANONICAL_LABELS),
            )

        else:

            multiplier = {
                "strict": 1,
                "cap2": 2,
                "cap4": 4,
            }[strategy]

            targets = {
                label: min(count, smallest * multiplier)
                for label, count in counts.items()
            }

        if min(targets.values()) < 1:
            raise ValueError("Balancing would eliminate a class.")

        selected = []

        for label in CANONICAL_LABELS:

            selected.extend(
                rng.sample(groups[label], targets[label])
            )

    elif strategy == "oversample":

        selected = []

        for label in CANONICAL_LABELS:

            group = groups[label]

            selected.extend(group)

            selected.extend(
                rng.choices(
                    group,
                    k=largest - len(group),
                )
            )

    return sorted(
        selected,
        key=lambda record: record.record_id,
    )


def summarize_balancing(original, selected, families, strategy):

    before = Counter(
        record.cefr_level for record in original
    )

    after = Counter(
        record.cefr_level for record in selected
    )

    multiplicities = Counter(
        record.record_id for record in selected
    )

    original_ids = {
        record.record_id for record in original
    }

    if not set(multiplicities) <= original_ids:
        raise RuntimeError("Unknown selected record.")

    return {
        "strategy": strategy,
        "balancing_version": BALANCING_VERSION,
        "input_records": len(original),
        "training_samples": len(selected),
        "unique_training_records": len(multiplicities),
        "excluded_unique_records": (
            len(original_ids) - len(multiplicities)
        ),
        "repeated_samples": (
            len(selected) - len(multiplicities)
        ),
        "unique_families": len({
            families[identifier]
            for identifier in multiplicities
        }),
        "before": dict(sorted(before.items())),
        "after": dict(sorted(after.items())),
        "source_distribution": dict(sorted(Counter(
            record.source_id for record in selected
        ).items())),
        "imbalance_ratio": (
            max(after.values()) / min(after.values())
        ),
        "class_weights": {
            label: len(selected) / (
                len(CANONICAL_LABELS) * after[label]
            ) if strategy == "weighted" else 1.0
            for label in CANONICAL_LABELS
        },
    }
