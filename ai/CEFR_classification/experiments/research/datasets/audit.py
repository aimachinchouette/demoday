"""D00: reproducible audit of the original CEFR datasets."""

import argparse
import re

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import mlflow

from research.datasets.loader import (
    load_catalogue,
    load_snapshot,
)
from research.datasets.schema import (
    CANONICAL_LABELS,
    INTERMEDIATE_LABELS,
    canonicalize_snapshot,
)
from research.runner import run_experiment


EXPERIMENT_NAME = "lingorank-cefr-reproduction"
RUN_NAME = "D00-original-dataset-audit"

LABELS = CANONICAL_LABELS + INTERMEDIATE_LABELS

WORD_PATTERN = re.compile(
    r"\b\w+(?:['-]\w+)*\b"
)


def label_bucket(record):
    if record.raw_label in LABELS:
        return record.raw_label
    return "unsupported"


def length_statistics(lengths):

    if not lengths:
        return {
            "count": 0,
            "minimum": None,
            "median": None,
            "mean": None,
            "maximum": None,
        }

    return {
        "count": len(lengths),
        "minimum": min(lengths),
        "median": median(lengths),
        "mean": mean(lengths),
        "maximum": max(lengths),
    }


def summarize_records(records):

    records = list(records)

    labels = Counter()
    label_kinds = Counter()
    quality_flags = Counter()
    lengths = defaultdict(list)

    for record in records:

        label = label_bucket(record)

        labels[label] += 1
        label_kinds[record.label_kind] += 1
        quality_flags.update(record.quality_flags)

        if (
            record.text is not None
            and record.text_sha256 is not None
        ):
            lengths[label].append(
                len(WORD_PATTERN.findall(record.text))
            )

    return {
        "records": len(records),
        "label_counts": {
            label: labels[label]
            for label in LABELS + ("unsupported",)
        },
        "label_kinds": dict(sorted(label_kinds.items())),
        "quality_flags": dict(sorted(quality_flags.items())),
        "structurally_flagged_records": sum(
            bool(record.quality_flags)
            for record in records
        ),
        "canonical_candidates": sum(
            record.canonical_candidate
            for record in records
        ),
        "word_length_by_label": {
            label: length_statistics(lengths[label])
            for label in LABELS + ("unsupported",)
        },
    }


def audit_exact_duplicates(records):

    groups = defaultdict(list)

    for record in records:

        if record.text_sha256 is not None:

            groups[record.text_sha256].append(record)

    duplicates = [
        members
        for members in groups.values()
        if len(members) > 1
    ]

    conflicting = []
    cross_source = []
    cross_granularity = []

    for members in duplicates:

        canonical_labels = {
            record.cefr_level
            for record in members
            if record.cefr_level is not None
        }

        if len(canonical_labels) > 1:
            conflicting.append(members)

        if len({
            record.source_id
            for record in members
        }) > 1:
            cross_source.append(members)

        if len({
            record.granularity
            for record in members
        }) > 1:
            cross_granularity.append(members)

    return {
        "unique_exact_texts": len(groups),
        "duplicate_groups": len(duplicates),
        "records_in_duplicate_groups": sum(
            len(members) for members in duplicates
        ),
        "redundant_exact_records": sum(
            len(members) - 1 for members in duplicates
        ),
        "conflicting_label_groups": len(conflicting),
        "records_in_conflicting_groups": sum(
            len(members) for members in conflicting
        ),
        "cross_source_duplicate_groups": len(cross_source),
        "cross_granularity_duplicate_groups": len(
            cross_granularity
        ),
    }


def build_audit(records):

    records = list(records)

    by_source = defaultdict(list)
    by_granularity = defaultdict(list)

    for record in records:

        by_source[record.source_id].append(record)
        by_granularity[record.granularity].append(record)

    return {
        "audit_version": "1.0.0",
        "word_count_method": "regex_word_approximation_v1",
        "duplicate_method": "exact_raw_text_sha256",
        "overall": summarize_records(records),
        "by_source": {
            source: summarize_records(items)
            for source, items in sorted(by_source.items())
        },
        "by_granularity": {
            granularity: summarize_records(items)
            for granularity, items
            in sorted(by_granularity.items())
        },
        "exact_duplicates": audit_exact_duplicates(records),
    }


def log_summary(prefix, summary):

    metrics = {
        f"{prefix}.records": summary["records"],
        f"{prefix}.canonical_candidates":
            summary["canonical_candidates"],
        f"{prefix}.structurally_flagged_records":
            summary["structurally_flagged_records"],
    }

    metrics.update({
        f"{prefix}.labels.{label.replace('+', '_plus')}":
            count
        for label, count in summary["label_counts"].items()
    })

    mlflow.log_metrics(metrics)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--catalogue",
        type=Path,
        default=Path("research/datasets/catalogue.json"),
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    catalogue = load_catalogue(args.catalogue)

    sources = catalogue["sources"]

    input_files = {
        "catalogue": args.catalogue,
    }

    for source in sources:

        input_files[source["id"]] = (
            args.raw_dir / source["filename"]
        )

    with run_experiment(
        EXPERIMENT_NAME,
        RUN_NAME,
        phases=("audit",),
        parameters={
            "catalogue_version":
                catalogue["catalogue_version"],
            "source_count": len(sources),
            "audit_version": "1.0.0",
            "cleaning": "none",
            "balancing": "none",
            "training": False,
        },
        input_files=input_files,
        measurement_methods={
            "cpu": "cpu_load_tdp_estimation",
            "gpu": "pynvml_sampled_power",
            "ram": "power_estimation_model",
            "verification": "previous_infrastructure_test",
        },
    ) as experiment:

        mlflow.set_tags({
            "research.stage": "dataset_audit",
            "research.experiment": "D00",
            "production_eligible": "false",
            "contains_raw_text_artifacts": "false",
        })

        with experiment.phase("audit"):

            records = []

            for source in sources:

                raw = load_snapshot(
                    catalogue,
                    source["id"],
                    args.raw_dir,
                    purpose="audit",
                )

                canonical = canonicalize_snapshot(
                    raw, source
                )

                records.extend(canonical)

                print(
                    "AUDITED:",
                    source["name"],
                    len(canonical),
                    "records",
                )

            report = build_audit(records)

        mlflow.log_dict(
            report,
            "dataset_audit/report.json",
        )

        log_summary("dataset", report["overall"])

        for source, summary in report["by_source"].items():
            log_summary(f"source.{source}", summary)

        for granularity, summary in (
            report["by_granularity"].items()
        ):
            log_summary(
                f"granularity.{granularity}", summary
            )

        mlflow.log_metrics({
            f"duplicates.{name}": count
            for name, count
            in report["exact_duplicates"].items()
        })

        print()
        print("ORIGINAL DATASET AUDIT")
        print("=" * 60)

        print("Total records:", len(records))

        print()
        print("CEFR DISTRIBUTION BY SOURCE")

        columns = (
            "source",
            *CANONICAL_LABELS,
            "intermediate",
            "unsupported",
        )

        print("\t".join(columns))

        for source, summary in (
            report["by_source"].items()
        ):

            counts = summary["label_counts"]

            values = [
                source,
                *[
                    str(counts[label])
                    for label in CANONICAL_LABELS
                ],
                str(sum(
                    counts[label]
                    for label in INTERMEDIATE_LABELS
                )),
                str(counts["unsupported"]),
            ]

            print("\t".join(values))

        print()
        print("QUALITY FLAGS")

        for flag, count in (
            report["overall"]["quality_flags"].items()
        ):
            print(flag, ":", count)

        print()
        print("EXACT DUPLICATE AUDIT")

        for name, count in (
            report["exact_duplicates"].items()
        ):
            print(name, ":", count)

        print()
        print("Structurally eligible canonical records:",
              report["overall"]["canonical_candidates"])

        print("No records removed.")
        print("No raw datasets modified.")
        print("No model training performed.")
        print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
