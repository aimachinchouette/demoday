"""Export frozen development sentences for private remote research."""

import argparse
import hashlib
import json
import subprocess

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from research.replay import source_client

from research.datasets.loader import (
    decode_json,
    load_catalogue,
)

from research.datasets.frozen import (
    LOCK_PATH,
    CATALOGUE_PATH,
    load_frozen_partition,
)

from research.datasets.partition_audit import (
    download_partition_artifacts,
)

from research.sentence_baseline import (
    CLEANING_RUN_ID,
    VARIANTS,
    LABELS,
    select_variant,
)


EXPORT_VERSION = "1.0.0"

REMOTE_SENTENCE_SOURCES = {
    "cefr_sp_en",
    "readme_en",
}


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, content):

    path.write_text(
        json.dumps(
            content,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def serialize_records(records, families):

    rows = []

    for record in sorted(
        records,
        key=lambda item: item.record_id,
    ):

        if record.granularity != "sentence":
            raise ValueError("Non-sentence record rejected.")

        if record.cefr_level not in LABELS:
            raise ValueError("Invalid CEFR label.")

        rows.append({
            "record_id": record.record_id,
            "family_id": families[record.record_id],
            "text": record.text,
            "cefr_level": record.cefr_level,
            "granularity": record.granularity,
        })

    identifiers = [
        row["record_id"] for row in rows
    ]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate record identifiers.")

    return rows


def validate_development(training, validation):

    train_ids = {
        row["record_id"] for row in training
    }

    val_ids = {
        row["record_id"] for row in validation
    }

    if train_ids & val_ids:
        raise RuntimeError("Record leakage detected.")

    train_families = {
        row["family_id"] for row in training
    }

    val_families = {
        row["family_id"] for row in validation
    }

    if train_families & val_families:
        raise RuntimeError("Family leakage detected.")

    for rows in (training, validation):

        if {
            row["cefr_level"] for row in rows
        } != set(LABELS):
            raise RuntimeError("Incomplete CEFR coverage.")


def write_partition(path, rows):

    with path.open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:

        for row in rows:

            stream.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )

    return {
        "filename": path.name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "records": len(rows),
        "class_distribution": dict(
            Counter(
                row["cefr_level"] for row in rows
            )
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir", type=Path, required=True
    )

    parser.add_argument(
        "--output-dir", type=Path, required=True
    )

    parser.add_argument(
        "--confirm-private-research",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.confirm_private_research:
        raise RuntimeError(
            "Explicit private remote research approval required."
        )

    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    if dirty:
        raise RuntimeError("Git repository must be clean.")

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    lock = decode_json(LOCK_PATH.read_bytes())

    catalogue = load_catalogue(CATALOGUE_PATH)

    partition_id = lock["selected_run_id"]

    client = source_client()

    partition_run = client.get_run(partition_id)

    cleaning_run = client.get_run(CLEANING_RUN_ID)

    for run in (partition_run, cleaning_run):

        if (
            run.info.status != "FINISHED"
            or run.data.tags.get("execution.complete") != "true"
        ):
            raise RuntimeError("Incomplete parent run.")

    if partition_run.data.tags.get(
        "partition_status"
    ) != "frozen":
        raise RuntimeError("Partition is not frozen.")

    if cleaning_run.data.tags.get(
        "research.experiment"
    ) != "D03":
        raise RuntimeError("Unexpected cleaning run.")

    if cleaning_run.data.params.get(
        "partition_run_id"
    ) != partition_id:
        raise RuntimeError("Cleaning partition mismatch.")

    sentence_sources = [
        source
        for source in catalogue["sources"]
        if source["granularity"] == "sentence"
    ]

    if {
        source["id"] for source in sentence_sources
    } != REMOTE_SENTENCE_SOURCES:
        raise RuntimeError("Unexpected sentence sources.")

    if not all(
        source["training_approved"]
        for source in sentence_sources
    ):
        raise RuntimeError("Training approval missing.")

    requested_artifacts = {
        "partition": (
            partition_id,
            lock["manifest_artifact"],
        )
    }

    for variant in VARIANTS:

        requested_artifacts[variant] = (
            CLEANING_RUN_ID,
            f"cleaning_variants/{variant}/manifest.json",
        )

    with TemporaryDirectory() as directory:

        paths = download_partition_artifacts(
            client,
            requested_artifacts,
            directory,
        )

        training, train_families = (
            load_frozen_partition(
                args.raw_dir,
                paths["partition"],
                "train",
            )
        )

        validation, val_families = (
            load_frozen_partition(
                args.raw_dir,
                paths["partition"],
                "validation",
            )
        )

        validation = serialize_records(
            [
                record for record in validation
                if record.granularity == "sentence"
            ],
            val_families,
        )

        if len(validation) != 2563:
            raise RuntimeError("Validation count mismatch.")

        selected_variants = {}

        for variant in VARIANTS:

            decisions = decode_json(
                paths[variant].read_bytes()
            )["decisions"]

            selected = select_variant(
                training,
                train_families,
                decisions,
            )

            rows = serialize_records(
                selected, train_families
            )

            expected = (
                cleaning_run.data.metrics[
                    f"{variant}.retained_records"
                ] - 471
            )

            if len(rows) != expected:
                raise RuntimeError(
                    f"Training count mismatch: {variant}"
                )

            validate_development(
                rows, validation
            )

            selected_variants[variant] = rows

        if len(selected_variants["D01"]) != 7694:
            raise RuntimeError("Unexpected D01 count.")

        output = args.output_dir

        output.mkdir(
            parents=True,
            exist_ok=False,
        )

        files = {
            "validation": write_partition(
                output / "validation.jsonl",
                validation,
            )
        }

        for variant, rows in selected_variants.items():

            files[variant] = write_partition(
                output / f"train_{variant}.jsonl",
                rows,
            )

        manifest = {
            "export_version": EXPORT_VERSION,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "git_commit": commit,
            "partition_run_id": partition_id,
            "partition_manifest_sha256":
                lock["manifest_sha256"],
            "catalogue_sha256":
                sha256_file(CATALOGUE_PATH),
            "cleaning_run_id": CLEANING_RUN_ID,
            "class_order": LABELS,
            "granularity": "sentence",
            "included_partitions": [
                "train", "validation"
            ],
            "test_included": False,
            "research_authorization": {
                "basis": "project_owner_confirmation",
                "scope": "private_remote_academic_research",
                "platform": "Kaggle",
                "public_redistribution": False,
                "deployment": False,
                "publisher_conditions_independently_resolved":
                    False,
            },
            "sources": [
                {
                    "id": source["id"],
                    "original_source":
                        source["original_source"],
                    "distribution_source":
                        source["distribution_source"],
                    "distribution_revision":
                        source["distribution_revision"],
                    "reported_license":
                        source["reported_license"],
                    "snapshot_sha256":
                        source["snapshot_sha256"],
                    "license_notes":
                        source["license_notes"],
                }
                for source in sentence_sources
            ],
            "files": files,
        }

        write_json(
            output / "manifest.json",
            manifest,
        )

        print("\nREMOTE DEVELOPMENT EXPORT")
        print("=" * 60)

        print(json.dumps(manifest, indent=2))

        print("\nExport directory:", output)
        print("Reserved test records exported: 0")
        print("Document records exported: 0")
        print("Export: SUCCESS")


if __name__ == "__main__":
    main()
