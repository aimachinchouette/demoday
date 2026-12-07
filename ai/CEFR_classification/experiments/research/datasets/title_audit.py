"""Compare content families with title-constrained families."""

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
from research.datasets.schema import canonicalize_snapshot
from research.datasets.normalization import (
    normalize_text,
    analyze_normalized_duplicates,
)
from research.datasets.families import (
    UnionFind,
    family_identifier,
)
from research.datasets.audit import EXPERIMENT_NAME
from research.runner import run_experiment


FAMILY_RUN_ID = "30831fdda58e4df3b38ed3e0ed588acb"
TITLE_POLICY_VERSION = "1.0.0"


def coarsen_families(membership, title_groups):

    lookup = {
        row["record_id"]: row["family_id"]
        for row in membership
    }

    if len(lookup) != len(membership):
        raise ValueError("Duplicate record membership.")

    graph = UnionFind(set(lookup.values()))

    for members in title_groups:

        identifiers = sorted({
            lookup[record_id]
            for record_id in members
        })

        for identifier in identifiers[1:]:
            graph.union(identifiers[0], identifier)

    components = defaultdict(list)

    for record_id, family_id in lookup.items():
        components[graph.find(family_id)].append(record_id)

    updated = {}

    for members in components.values():

        identifier = family_identifier(members)

        for record_id in members:
            updated[record_id] = identifier

    return [
        {
            **row,
            "content_family_id": row["family_id"],
            "family_id": updated[row["record_id"]],
        }
        for row in sorted(
            membership,
            key=lambda row: row["record_id"],
        )
    ]


def summarize_membership(membership, records):

    lookup = {
        record.record_id: record
        for record in records
    }

    families = Counter()
    retained_families = Counter()
    label_records = Counter()
    label_families = defaultdict(set)

    for row in membership:

        family_id = row["family_id"]
        families[family_id] += 1

        if not row["retained"]:
            continue

        record = lookup[row["record_id"]]

        retained_families[family_id] += 1

        key = (
            record.granularity
            + "."
            + record.cefr_level
        )

        label_records[key] += 1
        label_families[key].add(family_id)

    return {
        "families": len(families),
        "retained_families": len(retained_families),
        "retained_records": sum(retained_families.values()),
        "largest_family": max(families.values(), default=0),
        "largest_retained_family":
            max(retained_families.values(), default=0),
        "label_support": {
            key: {
                "records": label_records[key],
                "families": len(label_families[key]),
            }
            for key in sorted(label_records)
        },
        "family_size_distribution": dict(
            sorted(Counter(families.values()).items())
        ),
    }


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()

    catalogue_path = Path("research/datasets/catalogue.json")
    catalogue = load_catalogue(catalogue_path)

    client = MlflowClient(
        tracking_uri="http://127.0.0.1:5001"
    )

    parent = client.get_run(FAMILY_RUN_ID)

    if (
        parent.info.status != "FINISHED"
        or parent.data.tags.get("execution.complete") != "true"
        or parent.data.tags.get("research.experiment") != "D05-families"
    ):
        raise RuntimeError("Invalid family construction run.")

    with TemporaryDirectory() as directory:

        paths = {
            name: Path(client.download_artifacts(
                FAMILY_RUN_ID,
                artifact,
                directory,
            ))
            for name, artifact in {
                "membership": "family_audit/membership.json",
                "titles": "family_audit/title_candidates.json",
            }.items()
        }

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
            "D05-title-grouping-sensitivity",
            phases=("title_grouping",),
            parameters={
                "parent_family_run_id": FAMILY_RUN_ID,
                "title_policy_version": TITLE_POLICY_VERSION,
                "title_scope": "same_source",
                "title_normalization": "NFC_whitespace_casefold",
                "automatic_removal": False,
                "training": False,
            },
            input_files=inputs,
        ) as experiment:

            mlflow.set_tags({
                "research.experiment": "D05-title-grouping",
                "production_eligible": "false",
                "contains_raw_text_artifacts": "false",
                "partitions_assigned": "false",
            })

            with experiment.phase("title_grouping"):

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

                membership = decode_json(
                    paths["membership"].read_bytes()
                )["membership"]

                original_titles = decode_json(
                    paths["titles"].read_bytes()
                )["groups"]

                lookup = {
                    row["record_id"]: row["family_id"]
                    for row in membership
                }

                eligible_ids = {
                    record.record_id
                    for record in records
                    if not record.quality_flags
                }

                if (
                    len(lookup) != len(membership)
                    or set(lookup) != eligible_ids
                ):
                    raise RuntimeError(
                        "Family membership mismatch."
                    )

                retained, _, _ = (
                    analyze_normalized_duplicates(records)
                )

                retained_ids = {
                    record.record_id
                    for record in retained
                }

                if retained_ids != {
                    row["record_id"]
                    for row in membership
                    if row["retained"]
                }:
                    raise RuntimeError(
                        "Retained membership mismatch."
                    )

                content_groups = defaultdict(list)

                for record_id, family_id in lookup.items():
                    content_groups[family_id].append(record_id)

                for family_id, members in content_groups.items():

                    if family_id != family_identifier(members):
                        raise RuntimeError(
                            "Invalid content family identifier."
                        )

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

                reconstructed = []
                by_source = Counter()
                title_groups = []

                for (source_id, _), members in titles.items():

                    family_ids = {
                        lookup[record_id]
                        for record_id in members
                    }

                    if len(family_ids) <= 1:
                        continue

                    title_groups.append(members)
                    by_source[source_id] += 1

                    reconstructed.append({
                        "record_ids": sorted(members),
                        "family_ids": sorted(family_ids),
                    })

                reconstructed.sort(
                    key=lambda group: group["record_ids"]
                )

                if reconstructed != original_titles:
                    raise RuntimeError(
                        "Title candidate manifest mismatch."
                    )

                updated = coarsen_families(
                    membership,
                    title_groups,
                )

                updated_lookup = {
                    row["record_id"]: row["family_id"]
                    for row in updated
                }

                for members in content_groups.values():

                    if len({
                        updated_lookup[i] for i in members
                    }) != 1:
                        raise RuntimeError(
                            "Original family was split."
                        )

                for members in title_groups:

                    if len({
                        updated_lookup[i] for i in members
                    }) != 1:
                        raise RuntimeError(
                            "Title grouping constraint violated."
                        )

                before = summarize_membership(
                    membership, records
                )

                after = summarize_membership(
                    updated, records
                )

                if before["retained_records"] != (
                    after["retained_records"]
                ):
                    raise RuntimeError(
                        "Unexpected record removal."
                    )

                if before["families"] != parent.data.metrics[
                    "families.families"
                ]:
                    raise RuntimeError(
                        "Parent family count mismatch."
                    )

                report = {
                    "title_groups_merged": len(title_groups),
                    "title_groups_by_source": dict(by_source),
                    "before": before,
                    "after": after,
                    "family_count_reduction":
                        before["families"] - after["families"],
                    "removed_records": 0,
                }

            mlflow.log_dict(
                report,
                "title_audit/report.json",
            )

            mlflow.log_dict(
                {"membership": updated},
                "title_audit/membership.json",
            )

            mlflow.log_metrics({
                "titles.groups_merged": len(title_groups),
                "titles.families_before": before["families"],
                "titles.families_after": after["families"],
                "titles.retained_families_after":
                    after["retained_families"],
                "titles.largest_family":
                    after["largest_family"],
                "titles.removed_records": 0,
            })

            for key in after["label_support"]:

                mlflow.log_metric(
                    f"titles.support.{key}.before",
                    before["label_support"][key]["families"],
                )

                mlflow.log_metric(
                    f"titles.support.{key}.after",
                    after["label_support"][key]["families"],
                )

            print("TITLE GROUPING RESULTS")
            print(json.dumps(report, indent=2))
            print("No records removed.")
            print("No partitions assigned.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
