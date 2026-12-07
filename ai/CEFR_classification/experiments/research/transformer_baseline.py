"""M5a: supervised CEFR classification using frozen transformer embeddings."""

import argparse
import json
import time
import warnings

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import numpy as np
import torch

from research.replay import source_client

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from research.datasets.audit import EXPERIMENT_NAME
from research.datasets.loader import decode_json, load_catalogue

from research.datasets.frozen import (
    LOCK_PATH,
    CATALOGUE_PATH,
    load_frozen_partition,
)

from research.datasets.partition_audit import (
    download_partition_artifacts,
)

from research.datasets.balancing import (
    BALANCING_VERSION,
    STRATEGIES,
    EXPERIMENT_IDS,
    balance_records,
    summarize_balancing,
)

from research.sentence_baseline import (
    CLEANING_RUN_ID,
    VARIANTS,
    LABELS,
    SEED,
    select_variant,
    evaluate_predictions,
)

from research.transformer_features import (
    TRANSFORMER_VERSION,
    DEFAULT_MAX_LENGTH,
    DEFAULT_BATCH_SIZE,
    FrozenTransformerEncoder,
    load_model_provenance,
    validate_configuration,
)

from research.tracking import file_fingerprint
from research.runner import run_experiment


MODEL_VERSION = "1.0.0"


def build_classifier(class_weight=None):

    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight=class_weight,
        random_state=SEED,
    )


def encode_records(records, encoder):
    """Reuse embeddings for repeated training records."""

    unique = {}
    identifiers = []

    for record in records:

        identifier = record.record_id

        if (
            identifier in unique
            and unique[identifier] != record.text
        ):
            raise RuntimeError(
                "Conflicting text for repeated record."
            )

        unique[identifier] = record.text
        identifiers.append(identifier)

    if not unique:
        raise ValueError("Empty record collection.")

    keys = list(unique)

    embeddings = encoder.encode([
        unique[key] for key in keys
    ])

    indices = {
        key: index for index, key in enumerate(keys)
    }

    result = embeddings[
        [indices[key] for key in identifiers]
    ]

    return result, len(unique)


def validate_probabilities(probabilities, classes, count):

    if list(classes) != LABELS:
        raise RuntimeError("Class order mismatch.")

    if probabilities.shape != (count, len(LABELS)):
        raise RuntimeError("Invalid probability dimensions.")

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite probabilities.")

    if np.any(probabilities < 0):
        raise RuntimeError("Negative probabilities.")

    if np.any(probabilities > 1):
        raise RuntimeError("Probabilities exceed one.")

    if not np.allclose(
        probabilities.sum(axis=1), 1.0
    ):
        raise RuntimeError("Invalid probability sums.")


def synchronize(device):

    if device == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device):

    if device == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats()


def memory_metrics(device):

    if device != "cuda":
        return {}

    synchronize(device)

    return {
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved() / 1024**2,
    }


def checkpoint_files(model_dir):

    files = {}

    required = (
        "provenance.json",
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "LICENSE",
    )

    for filename in required:

        path = model_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        files[filename] = path

    for filename in (
        "special_tokens_map.json",
        "README.md",
    ):

        path = model_dir / filename

        if path.is_file():
            files[filename] = path

    return files


def load_classifier(model_path, model_dir, device="cpu"):
    """Reload a trusted M5a artifact and its pinned encoder."""

    bundle = joblib.load(model_path)

    if bundle["model_version"] != MODEL_VERSION:
        raise RuntimeError("Unsupported model version.")

    model_dir = Path(model_dir)

    provenance = load_model_provenance(model_dir)

    configuration = bundle["encoder_configuration"]

    if (
        provenance["revision"]
        != configuration["model_revision"]
    ):
        raise RuntimeError("Checkpoint revision mismatch.")

    files = checkpoint_files(model_dir)

    fingerprints = {
        name: file_fingerprint(path)
        for name, path in files.items()
    }

    if fingerprints != bundle["checkpoint_fingerprints"]:
        raise RuntimeError("Checkpoint fingerprint mismatch.")

    encoder = FrozenTransformerEncoder(
        model_dir,
        device=device,
        max_length=configuration["max_length"],
        batch_size=configuration["batch_size"],
    )

    return encoder, bundle["classifier"]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir", type=Path, required=True
    )

    parser.add_argument(
        "--model-dir", type=Path, required=True
    )

    parser.add_argument(
        "--variant", choices=VARIANTS, default="D01"
    )

    parser.add_argument(
        "--balancing",
        choices=STRATEGIES,
        default="natural",
    )

    parser.add_argument(
        "--seed", type=int, default=SEED
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    args = parser.parse_args()

    validate_configuration(
        args.max_length, args.batch_size
    )

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

    provenance = load_model_provenance(
        args.model_dir
    )

    model_files = checkpoint_files(args.model_dir)

    fingerprints = {
        name: file_fingerprint(path)
        for name, path in model_files.items()
    }

    lock = decode_json(LOCK_PATH.read_bytes())
    catalogue = load_catalogue(CATALOGUE_PATH)

    partition_id = lock["selected_run_id"]

    client = source_client()

    cleaning_run = client.get_run(CLEANING_RUN_ID)
    partition_run = client.get_run(partition_id)

    for run in (cleaning_run, partition_run):

        if (
            run.info.status != "FINISHED"
            or run.data.tags.get("execution.complete") != "true"
        ):
            raise RuntimeError("Incomplete parent experiment.")

    if cleaning_run.data.tags.get(
        "research.experiment"
    ) != "D03":
        raise RuntimeError("Invalid cleaning experiment.")

    if cleaning_run.data.params.get(
        "partition_run_id"
    ) != partition_id:
        raise RuntimeError("Cleaning partition mismatch.")

    if partition_run.data.tags.get(
        "partition_status"
    ) != "frozen":
        raise RuntimeError("Partition is not frozen.")

    treatment = EXPERIMENT_IDS[args.balancing]

    class_weight = (
        "balanced"
        if args.balancing == "weighted"
        else None
    )

    classifier = build_classifier(class_weight)

    with TemporaryDirectory() as directory:

        paths = download_partition_artifacts(
            client,
            {
                "partition": (
                    partition_id,
                    lock["manifest_artifact"],
                ),
                "variant": (
                    CLEANING_RUN_ID,
                    f"cleaning_variants/{args.variant}/manifest.json",
                ),
            },
            directory,
        )

        inputs = {
            "catalogue": CATALOGUE_PATH,
            "partition_lock": LOCK_PATH,
            **paths,
        }

        for source in catalogue["sources"]:

            inputs[source["id"]] = (
                args.raw_dir / source["filename"]
            )

        for name, path in model_files.items():
            inputs[f"checkpoint_{name}"] = path

        with run_experiment(
            EXPERIMENT_NAME,
            (
                f"M5a-{args.variant}-{treatment}-"
                f"seed{args.seed}-{args.device}"
            ),
            phases=(
                "preparation",
                "model_loading",
                "training_embeddings",
                "training",
                "validation",
            ),
            parameters={
                "model_version": MODEL_VERSION,
                "transformer_version": TRANSFORMER_VERSION,
                "model_id": provenance["model_id"],
                "model_revision": provenance["revision"],
                "model_licence": provenance["licence"],
                "partition_run_id": partition_id,
                "cleaning_run_id": CLEANING_RUN_ID,
                "partition_manifest_sha256":
                    lock["manifest_sha256"],
                "dataset_variant": args.variant,
                "granularity": "sentence",
                "balancing": args.balancing,
                "balancing_version": BALANCING_VERSION,
                "balancing_experiment": treatment,
                "class_weight": class_weight or "none",
                "balancing_seed": args.seed,
                "seed": SEED,
                "encoder_device": args.device,
                "classifier_device": "cpu",
                "precision": "float32",
                "pooling": "attention_mask_mean",
                "padding": "dynamic",
                "max_length": args.max_length,
                "batch_size": args.batch_size,
                "encoder_frozen": True,
                "classifier": "logistic_regression",
                "solver": "lbfgs",
                "C": 1.0,
                "max_iter": 1000,
                "evaluation_partition": "validation",
                "validation_used_for_optimization": False,
            },
            input_files=inputs,
            measurement_methods={
                "cpu": "cpu_load_tdp_estimation",
                "gpu": "pynvml_sampled_power",
                "ram": "power_estimation_model",
            },
        ) as experiment:

            mlflow.set_tags({
                "research.experiment": "M5a",
                "research.stage": "model_training",
                "production_eligible": "false",
                "local_research_only": "true",
                "test_evaluated": "false",
            })

            with experiment.phase("preparation"):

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

                if set(train_families.values()) & set(
                    val_families.values()
                ):
                    raise RuntimeError("Family leakage detected.")

                decisions = decode_json(
                    paths["variant"].read_bytes()
                )["decisions"]

                original_training = select_variant(
                    training,
                    train_families,
                    decisions,
                )

                validation = sorted(
                    (
                        record for record in validation
                        if record.granularity == "sentence"
                    ),
                    key=lambda record: record.record_id,
                )

                expected_training = (
                    cleaning_run.data.metrics[
                        f"{args.variant}.retained_records"
                    ] - 471
                )

                if len(original_training) != expected_training:
                    raise RuntimeError("Training count mismatch.")

                if len(validation) != 2563:
                    raise RuntimeError("Validation count mismatch.")

                training = balance_records(
                    original_training,
                    args.balancing,
                    seed=args.seed,
                )

                balancing_report = summarize_balancing(
                    original_training,
                    training,
                    train_families,
                    args.balancing,
                )

                y_train = [
                    record.cefr_level for record in training
                ]

                y_val = [
                    record.cefr_level for record in validation
                ]

                if (
                    set(y_train) != set(LABELS)
                    or set(y_val) != set(LABELS)
                ):
                    raise RuntimeError("Incomplete class coverage.")

            with experiment.phase("model_loading"):

                reset_peak_memory(args.device)

                encoder = FrozenTransformerEncoder(
                    args.model_dir,
                    device=args.device,
                    max_length=args.max_length,
                    batch_size=args.batch_size,
                )

                synchronize(args.device)

                loading_memory = memory_metrics(
                    args.device
                )

                if encoder.trainable_parameter_count != 0:
                    raise RuntimeError("Encoder is not frozen.")

                configuration = encoder.configuration()

            if args.device == "cuda":

                mlflow.log_params({
                    "gpu": torch.cuda.get_device_name(0),
                    "cuda_runtime": torch.version.cuda,
                    "gpu_compute_capability": ".".join(
                        str(value)
                        for value in torch.cuda.get_device_capability()
                    ),
                })

            mlflow.log_dict(
                configuration,
                "transformer/encoder_configuration.json",
            )

            with experiment.phase("training_embeddings"):

                reset_peak_memory(args.device)

                started = time.perf_counter()

                x_train, unique_train = encode_records(
                    training, encoder
                )

                synchronize(args.device)

                embedding_seconds = (
                    time.perf_counter() - started
                )

                embedding_memory = memory_metrics(
                    args.device
                )

            with experiment.phase("training"):

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "error", ConvergenceWarning
                    )

                    classifier.fit(x_train, y_train)

            with experiment.phase("validation"):

                reset_peak_memory(args.device)

                started = time.perf_counter()

                x_val, unique_val = encode_records(
                    validation, encoder
                )

                synchronize(args.device)

                validation_embedding_seconds = (
                    time.perf_counter() - started
                )

                probabilities = classifier.predict_proba(
                    x_val
                )

                validate_probabilities(
                    probabilities,
                    classifier.classes_,
                    len(validation),
                )

                predicted = [
                    LABELS[index]
                    for index in probabilities.argmax(axis=1)
                ]

                metrics, per_class, matrix = (
                    evaluate_predictions(
                        y_val, predicted
                    )
                )

                validation_memory = memory_metrics(
                    args.device
                )

            majority_label = Counter(
                y_train
            ).most_common(1)[0][0]

            majority_metrics, _, _ = evaluate_predictions(
                y_val,
                [majority_label] * len(validation),
            )

            report = {
                "model_version": MODEL_VERSION,
                "variant": args.variant,
                "treatment": treatment,
                "balancing": balancing_report,
                "training_records": len(training),
                "unique_training_embeddings": unique_train,
                "validation_records": len(validation),
                "unique_validation_embeddings": unique_val,
                "training_distribution": dict(Counter(y_train)),
                "validation_distribution": dict(Counter(y_val)),
                "predicted_distribution": dict(Counter(predicted)),
                "encoder_configuration": configuration,
                "training_embedding_seconds": embedding_seconds,
                "validation_embedding_seconds":
                    validation_embedding_seconds,
                "training_embeddings_per_second":
                    unique_train / embedding_seconds,
                "validation_embeddings_per_second":
                    unique_val / validation_embedding_seconds,
                "memory": {
                    "model_loading": loading_memory,
                    "training_embeddings": embedding_memory,
                    "validation": validation_memory,
                },
                "metrics": metrics,
                "per_class": per_class,
                "majority_baseline": {
                    "label": majority_label,
                    "metrics": majority_metrics,
                },
                "confusion_matrix": {
                    "labels": LABELS,
                    "rows": "actual",
                    "columns": "predicted",
                    "values": matrix,
                },
            }

            predictions = [
                {
                    "record_id": record.record_id,
                    "family_id": val_families[
                        record.record_id
                    ],
                    "actual": actual,
                    "predicted": prediction,
                    "probabilities": row.tolist(),
                }
                for record, actual, prediction, row in zip(
                    validation,
                    y_val,
                    predicted,
                    probabilities,
                    strict=True,
                )
            ]

            multiplicities = Counter(
                record.record_id for record in training
            )

            sample_manifest = [
                {
                    "record_id": identifier,
                    "family_id": train_families[identifier],
                    "multiplicity": count,
                }
                for identifier, count in sorted(
                    multiplicities.items()
                )
            ]

            mlflow.log_metrics({
                f"validation.{key}": value
                for key, value in metrics.items()
            })

            mlflow.log_metrics({
                f"majority.{key}": value
                for key, value in majority_metrics.items()
            })

            for label, scores in per_class.items():

                for key, value in scores.items():

                    mlflow.log_metric(
                        f"validation.{label}.{key}",
                        value,
                    )

            mlflow.log_metrics({
                "dataset.training_records": len(training),
                "dataset.validation_records": len(validation),
                "dataset.unique_training_embeddings": unique_train,
                "model.feature_count": encoder.embedding_dimension,
                "model.encoder_parameters": encoder.parameter_count,
                "model.encoder_trainable_parameters":
                    encoder.trainable_parameter_count,
                "model.classifier_parameters":
                    classifier.coef_.size + classifier.intercept_.size,
                "transformer.training_embedding_seconds":
                    embedding_seconds,
                "transformer.validation_embedding_seconds":
                    validation_embedding_seconds,
                "transformer.training_embeddings_per_second":
                    unique_train / embedding_seconds,
                "transformer.validation_embeddings_per_second":
                    unique_val / validation_embedding_seconds,
            })

            for phase, measurements in report["memory"].items():

                for key, value in measurements.items():

                    mlflow.log_metric(
                        f"resources.{phase}.{key}",
                        value,
                    )

            for key, value in balancing_report.items():

                if type(value) in (int, float):

                    mlflow.log_metric(
                        f"balancing.{key}", value
                    )

            mlflow.log_dict(
                report,
                "transformer_baseline/report.json",
            )

            mlflow.log_dict(
                {
                    "class_order": LABELS,
                    "predictions": predictions,
                },
                "transformer_baseline/predictions.json",
            )

            mlflow.log_dict(
                balancing_report,
                "balancing/report.json",
            )

            mlflow.log_dict(
                {"samples": sample_manifest},
                "balancing/training_manifest.json",
            )

            model_path = (
                Path(directory)
                / "transformer_classifier.joblib"
            )

            joblib.dump(
                {
                    "model_version": MODEL_VERSION,
                    "encoder_configuration": configuration,
                    "checkpoint_fingerprints": fingerprints,
                    "classifier": classifier,
                },
                model_path,
                compress=3,
            )

            reloaded = joblib.load(model_path)

            np.testing.assert_allclose(
                reloaded["classifier"].predict_proba(x_val),
                probabilities,
                rtol=1e-10,
                atol=1e-12,
            )

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )

            mlflow.log_metric(
                "model.serialized_bytes",
                model_path.stat().st_size,
            )

            mlflow.log_metric(
                "model.checkpoint_bytes",
                model_files["model.safetensors"].stat().st_size,
            )

            mlflow.set_tag(
                "model.classifier_reload_verified",
                "true",
            )

            print("\nM5a TRANSFORMER SENTENCE CLASSIFIER")
            print("=" * 60)
            print(json.dumps(report, indent=2))
            print("\nFrozen test set not evaluated.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
