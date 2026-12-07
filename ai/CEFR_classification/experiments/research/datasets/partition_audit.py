"""D05: create candidate grouped evaluation partitions."""

import argparse
import json

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow.tracking import MlflowClient

from research.datasets.loader import (
    decode_json,
    load_catalogue,
    load_snapshot,
)
from research.datasets.schema import (
    canonicalize_snapshot,
    CANONICAL_LABELS,
)
from research.datasets.normalization import (
    normalize_text,
    analyze_normalized_duplicates,
)
from research.datasets.fuzzy_audit import (
    D01_RUN_ID,
    verify_parent_manifest,
)
from research.datasets.title_audit import (
    FAMILY_RUN_ID,
    coarsen_families,
)
from research.datasets.partitioning import (
    PARTITION_VERSION,
    SEED,
    RATIOS,
    WEIGHTS,
    assign_partitions,
    build_partition_manifest,
    summarize_partitions,
)
from research.datasets.audit import EXPERIMENT_NAME
from research.runner import run_experiment


TITLE_RUN_ID = "935bafb580384d74814c557d4c6eb94d"



def download_partition_artifacts(client, artifacts, directory):

    paths = {}

    for name, (run_id, artifact) in artifacts.items():

        destination = Path(directory) / name
        destination.mkdir(parents=True, exist_ok=False)

        downloaded = Path(client.download_artifacts(
            run_id,
            artifact,
            str(destination),
        )).resolve()

        if not downloaded.is_relative_to(destination.resolve()):
            raise RuntimeError(
                f"Unexpected artifact destination: {name}"
            )

        paths[name] = downloaded

    if len(set(paths.values())) != len(paths):
        raise RuntimeError("Artifact destination collision.")

    return paths


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()

    catalogue_path = Path("research/datasets/catalogue.json")
    catalogue = load_catalogue(catalogue_path)

    client = MlflowClient(
        tracking_uri="http://127.0.0.1:5001"
    )

    for run_id, tag in (
        (D01_RUN_ID, "D01"),
        (FAMILY_RUN_ID, "D05-families"),
        (TITLE_RUN_ID, "D05-title-grouping"),
    ):

        parent = client.get_run(run_id)

        if (
            parent.info.status != "FINISHED"
            or parent.data.tags.get("execution.complete") != "true"
            or parent.data.tags.get("research.experiment") != tag
        ):
            raise RuntimeError(f"Invalid parent run: {run_id}")

    artifacts = {
        "d01_manifest": (
            D01_RUN_ID,
            "dataset_cleaning/decision_manifest.json",
        ),
        "f1_membership": (
            FAMILY_RUN_ID,
            "family_audit/membership.json",
        ),
        "f2_membership": (
            TITLE_RUN_ID,
            "title_audit/membership.json",
        ),
    }

    with TemporaryDirectory() as directory:

        paths = download_partition_artifacts(
            client, artifacts, directory
        )

        inputs = {
            "catalogue": catalogue_path,
            **paths,
        }

        for source in catalogue["sources"]:
            inputs[source["id"]] = (
                args.raw_dir / source["filename"]
            )

        with run_experiment(
            EXPERIMENT_NAME,
            "D05-grouped-partition-candidate",
            phases=("partitioning",),
            parameters={
                "partition_version": PARTITION_VERSION,
                "catalogue_version": catalogue["catalogue_version"],
                "parent_d01_run_id": D01_RUN_ID,
                "parent_family_run_id": FAMILY_RUN_ID,
                "parent_title_run_id": TITLE_RUN_ID,
                "grouping_policy": "F2",
                "algorithm": "ratio_weighted_redundancy_aware_greedy",
                "seed": SEED,
                "train_ratio": RATIOS["train"],
                "validation_ratio": RATIOS["validation"],
                "test_ratio": RATIOS["test"],
                "record_weight": WEIGHTS["records"],
                "family_weight": WEIGHTS["families"],
                "source_weight": WEIGHTS["sources"],
                "redundancy_weight": WEIGHTS["redundancy"],
                "ratio_weighted_cost": True,
                "training": False,
                "balancing": False,
            },
            input_files=inputs,
        ) as experiment:

            mlflow.set_tags({
                "research.experiment": "D05-partitions",
                "research.stage": "dataset_partitioning",
                "production_eligible": "false",
                "contains_raw_text_artifacts": "false",
                "partition_status": "candidate",
            })

            with experiment.phase("partitioning"):

                records = []

                for source in catalogue["sources"]:

                    raw = load_snapshot(
                        catalogue,
                        source["id"],
                        args.raw_dir,
                        purpose="audit",
                    )

                    records.extend(
                        canonicalize_snapshot(raw, source)
                    )

                retained, decisions, _ = (
                    analyze_normalized_duplicates(records)
                )

                verify_parent_manifest(
                    records,
                    decisions,
                    decode_json(
                        paths["d01_manifest"].read_bytes()
                    ),
                )

                retained_ids = {
                    record.record_id for record in retained
                }

                f1 = decode_json(
                    paths["f1_membership"].read_bytes()
                )["membership"]

                f2 = decode_json(
                    paths["f2_membership"].read_bytes()
                )["membership"]

                titles = defaultdict(list)

                for record in records:

                    if (
                        not record.quality_flags
                        and record.granularity == "document"
                        and record.title
                    ):
                        key = (
                            record.source_id,
                            normalize_text(record.title).casefold(),
                        )

                        titles[key].append(record.record_id)

                title_groups = [
                    members for members in titles.values()
                    if len(members) > 1
                ]

                reconstructed = coarsen_families(
                    f1, title_groups
                )

                if reconstructed != f2:
                    raise RuntimeError(
                        "F2 membership reconstruction mismatch."
                    )

                if retained_ids != {
                    row["record_id"]
                    for row in f2
                    if row["retained"]
                }:
                    raise RuntimeError(
                        "D01 retained membership mismatch."
                    )

                parent = client.get_run(TITLE_RUN_ID)

                if len({
                    row["family_id"] for row in f2
                }) != parent.data.metrics["titles.families_after"]:
                    raise RuntimeError("F2 family count mismatch.")

                print("D01 and F2 verified.")
                print("Assigning families to partitions...")

                assignments = assign_partitions(
                    records, f2, SEED
                )

                manifest = build_partition_manifest(
                    f2, assignments
                )

                lookup = {
                    row["record_id"]: row["partition"]
                    for row in manifest
                }

                if len(lookup) != len(f2):
                    raise RuntimeError("Duplicate partition records.")

                content_partitions = defaultdict(set)
                family_partitions = defaultdict(set)

                for row in manifest:

                    content_partitions[
                        row["content_family_id"]
                    ].add(row["partition"])

                    family_partitions[
                        row["family_id"]
                    ].add(row["partition"])

                if any(
                    len(values) != 1
                    for values in content_partitions.values()
                ):
                    raise RuntimeError("F1 family crosses partitions.")

                if any(
                    len(values) != 1
                    for values in family_partitions.values()
                ):
                    raise RuntimeError("F2 family crosses partitions.")

                for members in title_groups:

                    if len({
                        lookup[record_id]
                        for record_id in members
                    }) != 1:
                        raise RuntimeError(
                            "Title group crosses partitions."
                        )

                summary = summarize_partitions(
                    records, manifest
                )

                expected_strata = {
                    f"{granularity}.{label}"
                    for granularity in ("sentence", "document")
                    for label in CANONICAL_LABELS
                }

                for partition, values in summary.items():

                    if set(values["by_stratum"]) != expected_strata:
                        raise RuntimeError(
                            f"Incomplete CEFR coverage: {partition}"
                        )

                if sum(
                    value["retained_records"]
                    for value in summary.values()
                ) != len(retained_ids):
                    raise RuntimeError("Retained count mismatch.")

                report = {
                    "partition_version": PARTITION_VERSION,
                    "seed": SEED,
                    "grouping_policy": "F2",
                    "status": "candidate",
                    "retained_records": len(retained_ids),
                    "original_family_members": len(manifest),
                    "assigned_families": len(assignments),
                    "cross_partition_f1_families": 0,
                    "cross_partition_f2_families": 0,
                    "cross_partition_title_groups": 0,
                    "all_cefr_strata_present": True,
                    "partitions": summary,
                }

            mlflow.log_dict(
                report,
                "partition_audit/report.json",
            )

            mlflow.log_dict(
                {"membership": manifest},
                "partition_audit/membership.json",
            )

            mlflow.log_dict(
                {"assignments": assignments},
                "partition_audit/family_assignments.json",
            )

            mlflow.log_metrics({
                "partitions.retained_records": len(retained_ids),
                "partitions.assigned_families": len(assignments),
                "partitions.cross_partition_f1_families": 0,
                "partitions.cross_partition_f2_families": 0,
                "partitions.cross_partition_title_groups": 0,
            })

            for partition, values in summary.items():

                for key in (
                    "retained_records",
                    "original_records",
                    "families",
                    "retained_families",
                ):
                    mlflow.log_metric(
                        f"partitions.{partition}.{key}",
                        values[key],
                    )

                for key, count in values["by_stratum"].items():

                    mlflow.log_metric(
                        f"partitions.{partition}.{key}.records",
                        count,
                    )

                    mlflow.log_metric(
                        f"partitions.{partition}.{key}.families",
                        values["family_support"][key],
                    )

                for key, count in (
                    values["by_source_and_stratum"].items()
                ):
                    mlflow.log_metric(
                        f"partitions.{partition}.{key}.source_records",
                        count,
                    )

            print()
            print("D05 GROUPED PARTITION CANDIDATE")
            print("=" * 60)
            print(json.dumps(report, indent=2))

            print()
            print("No records removed.")
            print("No balancing performed.")
            print("No model training performed.")
            print("Partitions not yet frozen.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
