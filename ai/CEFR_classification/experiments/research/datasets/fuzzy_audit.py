"""D02: MLflow-tracked fuzzy sentence similarity audit."""

import argparse
import json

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
    analyze_normalized_duplicates,
)
from research.datasets.fuzzy import (
    FUZZY_VERSION,
    MAX_EDITS,
    MIN_LENGTH,
    RELATIVE_EDIT_PERCENT,
    find_sentence_candidates,
)
from research.datasets.audit import EXPERIMENT_NAME
from research.runner import run_experiment


RUN_NAME = "D02-fuzzy-sentence-candidate-audit"
D01_RUN_ID = "10b50fe648b64a3fbfc6add0953e7e04"


def verify_parent_manifest(records, decisions, manifest):

    expected = [
        {
            "record_id": record.record_id,
            "source_id": record.source_id,
            "source_row": record.source_row,
            "disposition": decisions[record.record_id],
        }
        for record in sorted(
            records,
            key=lambda item: item.record_id,
        )
    ]

    if manifest != {"decisions": expected}:
        raise RuntimeError(
            "D01 decision manifest mismatch."
        )

    return len(expected)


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

    client = MlflowClient(
        tracking_uri="http://127.0.0.1:5001"
    )

    parent = client.get_run(D01_RUN_ID)

    if (
        parent.info.status != "FINISHED"
        or parent.data.tags.get("execution.complete") != "true"
        or parent.data.tags.get("research.experiment") != "D01"
    ):
        raise RuntimeError("D01 is not a valid completed run.")

    with TemporaryDirectory() as directory:

        manifest_path = Path(
            client.download_artifacts(
                D01_RUN_ID,
                "dataset_cleaning/decision_manifest.json",
                directory,
            )
        )

        input_files = {
            "catalogue": args.catalogue,
            "d01_manifest": manifest_path,
        }

        for source in sources:
            input_files[source["id"]] = (
                args.raw_dir / source["filename"]
            )

        with run_experiment(
            EXPERIMENT_NAME,
            RUN_NAME,
            phases=("fuzzy_audit",),
            parameters={
                "parent_d01_run_id": D01_RUN_ID,
                "catalogue_version":
                    catalogue["catalogue_version"],
                "fuzzy_version": FUZZY_VERSION,
                "max_edits": MAX_EDITS,
                "min_length": MIN_LENGTH,
                "relative_edit_percent":
                    RELATIVE_EDIT_PERCENT,
                "automatic_removal": False,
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
                "research.stage": "dataset_cleaning",
                "research.experiment": "D02",
                "production_eligible": "false",
                "contains_raw_text_artifacts": "false",
                "leakage_safe": "false",
            })

            with experiment.phase("fuzzy_audit"):

                records = []

                for source in sources:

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

                manifest = decode_json(
                    manifest_path.read_bytes()
                )

                verified = verify_parent_manifest(
                    records, decisions, manifest
                )

                if len(retained) != parent.data.metrics.get(
                    "cleaning.retain"
                ):
                    raise RuntimeError(
                        "D01 retained record count mismatch."
                    )

                sentences = [
                    record
                    for record in retained
                    if record.granularity == "sentence"
                ]

                print("D01 manifest verified:", verified)
                print("D01 retained records:", len(retained))
                print("Input sentences:", len(sentences))
                print("Detecting fuzzy candidates...")

                pairs, report = find_sentence_candidates(
                    sentences
                )

                if report["removed_records"] != 0:
                    raise RuntimeError(
                        "Unexpected record removal."
                    )

                report["d01_run_id"] = D01_RUN_ID
                report["d01_manifest_verified"] = True

            mlflow.log_dict(
                report,
                "fuzzy_audit/report.json",
            )

            mlflow.log_dict(
                {"pairs": pairs},
                "fuzzy_audit/candidate_pairs.json",
            )

            mlflow.log_metrics({
                f"fuzzy.{key}": value
                for key, value in report.items()
                if type(value) is int
            })

            mlflow.log_metrics({
                f"fuzzy.signals.{key}": value
                for key, value in report["signals"].items()
            })

            mlflow.log_metrics({
                f"fuzzy.edit_distance.{key}": value
                for key, value in report["edit_distances"].items()
            })

            mlflow.set_tag(
                "d01_manifest_verified", "true"
            )

            print()
            print("D02 FUZZY SENTENCE AUDIT")
            print("=" * 60)
            print(json.dumps(report, indent=2))
            print()
            print("No records removed.")
            print("No raw files modified.")
            print("No model training performed.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
