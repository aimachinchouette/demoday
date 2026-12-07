"""M5 token-length audit using the frozen training partition."""

import argparse
import json

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np

from research.replay import source_client
from transformers import AutoTokenizer

from research.datasets.audit import EXPERIMENT_NAME
from research.datasets.loader import decode_json, load_catalogue
from research.datasets.frozen import (
    LOCK_PATH,
    CATALOGUE_PATH,
    load_frozen_training,
)
from research.datasets.partition_audit import (
    download_partition_artifacts,
)
from research.runner import run_experiment


AUDIT_VERSION = "1.0.0"
CANDIDATE_LENGTHS = (32, 64, 128, 256, 512)


def summarize_lengths(lengths):

    values = np.asarray(lengths, dtype=np.int64)

    if values.size == 0:
        raise ValueError("Empty token-length distribution.")

    if np.any(values < 1):
        raise ValueError("Invalid token lengths.")

    return {
        "count": int(values.size),
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "truncation": {
            str(limit): {
                "count": int(np.sum(values > limit)),
                "percentage": float(
                    np.mean(values > limit) * 100
                ),
            }
            for limit in CANDIDATE_LENGTHS
        },
    }


def audit_records(records, tokenizer, batch_size=128):

    if batch_size < 1:
        raise ValueError("Invalid batch size.")

    lengths = []
    by_level = defaultdict(list)

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        encoded = tokenizer(
            [record.text for record in batch],
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )

        for record, tokens in zip(
            batch, encoded["input_ids"], strict=True
        ):
            length = len(tokens)

            lengths.append(length)
            by_level[record.cefr_level].append(length)

    return {
        "overall": summarize_lengths(lengths),
        "by_cefr": {
            level: summarize_lengths(values)
            for level, values in sorted(by_level.items())
        },
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir", type=Path, required=True
    )

    parser.add_argument(
        "--model-dir", type=Path, required=True
    )

    args = parser.parse_args()

    provenance_path = args.model_dir / "provenance.json"

    provenance = decode_json(
        provenance_path.read_bytes()
    )

    if (
        provenance["model_id"]
        != "distilbert/distilbert-base-uncased"
        or provenance["checkpoint_type"] != "pretrained_base"
        or provenance["revision"] != args.model_dir.name
    ):
        raise RuntimeError("Unexpected pretrained checkpoint.")

    lock = decode_json(LOCK_PATH.read_bytes())
    catalogue = load_catalogue(CATALOGUE_PATH)

    partition_id = lock["selected_run_id"]

    client = source_client()

    parent = client.get_run(partition_id)

    if (
        parent.info.status != "FINISHED"
        or parent.data.tags.get("execution.complete") != "true"
        or parent.data.tags.get("partition_status") != "frozen"
    ):
        raise RuntimeError("Invalid frozen partition run.")

    with TemporaryDirectory() as directory:

        paths = download_partition_artifacts(
            client,
            {
                "partition": (
                    partition_id,
                    lock["manifest_artifact"],
                ),
            },
            directory,
        )

        inputs = {
            "catalogue": CATALOGUE_PATH,
            "partition_lock": LOCK_PATH,
            "model_provenance": provenance_path,
            **paths,
        }

        for source in catalogue["sources"]:

            inputs[source["id"]] = (
                args.raw_dir / source["filename"]
            )

        for filename in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ):
            path = args.model_dir / filename

            if path.is_file():
                inputs[f"tokenizer_{filename}"] = path

        with run_experiment(
            EXPERIMENT_NAME,
            "M5-token-length-audit",
            phases=("preparation", "tokenization"),
            parameters={
                "audit_version": AUDIT_VERSION,
                "model_id": provenance["model_id"],
                "model_revision": provenance["revision"],
                "model_licence": provenance["licence"] or "unknown",
                "partition_run_id": partition_id,
                "dataset_variant": "D01",
                "partition": "train",
                "granularity": "sentence",
                "special_tokens": True,
                "truncation": False,
            },
            input_files=inputs,
            measurement_methods={
                "cpu": "cpu_load_tdp_estimation",
                "gpu": "pynvml_sampled_power",
                "ram": "power_estimation_model",
            },
        ) as experiment:

            mlflow.set_tags({
                "research.experiment": "M5",
                "research.stage": "token_length_audit",
                "production_eligible": "false",
                "local_research_only": "true",
                "test_evaluated": "false",
            })

            with experiment.phase("preparation"):

                training, _ = load_frozen_training(
                    args.raw_dir,
                    paths["partition"],
                )

                records = sorted(
                    (
                        record for record in training
                        if record.granularity == "sentence"
                    ),
                    key=lambda record: record.record_id,
                )

                if len(records) != 7694:
                    raise RuntimeError(
                        "Unexpected training count."
                    )

                tokenizer = AutoTokenizer.from_pretrained(
                    args.model_dir,
                    local_files_only=True,
                )

            with experiment.phase("tokenization"):

                report = audit_records(records, tokenizer)

            overall = report["overall"]

            for key, value in overall.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(
                        f"tokens.{key}", value
                    )

            for limit, result in overall["truncation"].items():

                mlflow.log_metric(
                    f"tokens.truncated_at_{limit}",
                    result["count"],
                )

                mlflow.log_metric(
                    f"tokens.truncation_pct_at_{limit}",
                    result["percentage"],
                )

            mlflow.log_dict(
                report,
                "transformer/token_length_audit.json",
            )

            print("\nM5 TOKEN-LENGTH AUDIT")
            print("=" * 60)
            print(json.dumps(report, indent=2))
            print("\nFrozen test set not evaluated.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
