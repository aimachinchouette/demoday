"""M2: supervised whole-document CEFR classification."""

import argparse
import json
import warnings

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import numpy as np

from research.replay import source_client
from sklearn.exceptions import ConvergenceWarning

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
from research.linguistic_features import FEATURE_VERSION
from research.document_features import (
    DOCUMENT_FEATURE_VERSION,
    DOCUMENT_FEATURES,
    build_document_model,
)
from research.sentence_baseline import (
    LABELS,
    evaluate_predictions,
)
from research.runner import run_experiment


from research.hybrid_features import (
    HYBRID_VERSION,
    feature_names,
    fit_hybrid_model,
)


MODEL_VERSION = "1.2.0"


def document_records(records):

    return sorted(
        (
            record for record in records
            if record.granularity == "document"
        ),
        key=lambda record: record.record_id,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir", type=Path, required=True
    )

    parser.add_argument(
        "--algorithm",
        choices=("logistic", "histgb", "mlp"),
        required=True,
    )

    parser.add_argument(
        "--balancing",
        choices=("natural", "weighted"),
        default="natural",
    )

    parser.add_argument(
        "--mode",
        choices=("document", "sentence", "hybrid"),
        default="document",
    )

    args = parser.parse_args()

    model_experiment = {
        "document": "M2",
        "sentence": "M3a",
        "hybrid": "M3b",
    }[args.mode]

    if args.algorithm == "mlp":

        model_experiment = {
            "document": "M4a",
            "hybrid": "M4b",
            "sentence": "M4c",
        }[args.mode]

    names = (
        DOCUMENT_FEATURES
        if args.mode == "document"
        else feature_names(args.mode)
    )

    class_weight = (
        "balanced" if args.balancing == "weighted"
        else None
    )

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

    model = build_document_model(
        args.algorithm, class_weight
    )

    parameters = {
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "document_feature_version": DOCUMENT_FEATURE_VERSION,
        "dataset_variant": "D01",
        "partition_run_id": partition_id,
        "partition_manifest_sha256": lock["manifest_sha256"],
        "granularity": "document",
        "algorithm": args.algorithm,
        "balancing": args.balancing,
        "class_weight": class_weight or "none",
        "feature_count": len(names),
        "mode": args.mode,
        "hybrid_version": HYBRID_VERSION,
        "sentence_representation": (
            "none" if args.mode == "document"
            else "linguistic"
        ),
        "sentence_balancing": (
            "not_applicable" if args.mode == "document"
            else "natural"
        ),
        "sentence_cross_fitting": (
            "not_applicable" if args.mode == "document"
            else "exclude_document_family"
        ),
        "evaluation_partition": "validation",
        "seed": 42,
    }

    if args.algorithm == "mlp":

        from research.neural_classifier import NEURAL_VERSION

        parameters.update({
            "neural_version": NEURAL_VERSION,
            "device": "cpu",
            "torch_threads": 1,
            "optimizer": "AdamW",
            "activation": "ReLU",
            "loss": "cross_entropy",
            "validation_used_for_optimization": False,
        })

    parameters.update({
        f"classifier.{key}": str(value)
        for key, value in model.named_steps[
            "classifier"
        ].get_params().items()
    })

    with TemporaryDirectory() as directory:

        paths = download_partition_artifacts(
            client,
            {
                "partition": (
                    partition_id,
                    lock["manifest_artifact"],
                ),
                "lock": (
                    partition_id,
                    "partition_freeze/frozen_partition.json",
                ),
            },
            directory,
        )

        if paths["lock"].read_bytes() != LOCK_PATH.read_bytes():
            raise RuntimeError("Frozen configuration mismatch.")

        inputs = {
            "catalogue": CATALOGUE_PATH,
            "partition_lock": LOCK_PATH,
            **paths,
        }

        for source in catalogue["sources"]:

            inputs[source["id"]] = (
                args.raw_dir / source["filename"]
            )

        with run_experiment(
            EXPERIMENT_NAME,
            (
                f"{model_experiment}-D01-"
                f"{args.algorithm}-{args.balancing}"
            ),
            phases=("preparation", "training", "validation"),
            parameters=parameters,
            input_files=inputs,
            measurement_methods={
                "cpu": "cpu_load_tdp_estimation",
                "gpu": "pynvml_sampled_power",
                "ram": "power_estimation_model",
            },
        ) as experiment:

            mlflow.set_tags({
                "research.experiment": model_experiment,
                "research.stage": "model_training",
                "production_eligible": "false",
                "local_research_only": "true",
                "test_evaluated": "false",
            })

            with experiment.phase("preparation"):

                training, train_families = load_frozen_partition(
                    args.raw_dir,
                    paths["partition"],
                    "train",
                )

                validation, val_families = load_frozen_partition(
                    args.raw_dir,
                    paths["partition"],
                    "validation",
                )

                if set(train_families.values()) & set(
                    val_families.values()
                ):
                    raise RuntimeError("Family leakage detected.")

                sentence_training = [
                    record for record in training
                    if record.granularity == "sentence"
                ]

                if len(sentence_training) != 7694:
                    raise RuntimeError(
                        "Sentence training count mismatch."
                    )

                training = document_records(training)
                validation = document_records(validation)

                if len(training) != 471:
                    raise RuntimeError("Training count mismatch.")

                if len(validation) != 157:
                    raise RuntimeError("Validation count mismatch.")

                x_train = [r.text for r in training]
                y_train = [r.cefr_level for r in training]

                x_val = [r.text for r in validation]
                y_val = [r.cefr_level for r in validation]

                if (
                    set(y_train) != set(LABELS)
                    or set(y_val) != set(LABELS)
                ):
                    raise RuntimeError("Incomplete CEFR coverage.")

            hybrid_audit = None

            with experiment.phase("training"):

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "error", ConvergenceWarning
                    )

                    if args.mode == "document":

                        model.fit(x_train, y_train)

                    else:

                        model, hybrid_audit = fit_hybrid_model(
                            model,
                            training,
                            sentence_training,
                            train_families,
                            args.mode,
                        )

            with experiment.phase("validation"):

                probabilities = model.predict_proba(x_val)

                if (
                    list(model.classes_) != LABELS
                    or probabilities.shape != (157, 6)
                    or not np.isfinite(probabilities).all()
                    or not np.allclose(
                        probabilities.sum(axis=1), 1.0
                    )
                ):
                    raise RuntimeError("Invalid probabilities.")

                predicted = [
                    LABELS[index]
                    for index in probabilities.argmax(axis=1)
                ]

                metrics, per_class, matrix = evaluate_predictions(
                    y_val, predicted
                )

            majority_label = Counter(
                y_train
            ).most_common(1)[0][0]

            majority_metrics, _, _ = evaluate_predictions(
                y_val,
                [majority_label] * len(validation),
            )

            report = {
                "algorithm": args.algorithm,
                "balancing": args.balancing,
                "training_records": len(training),
                "validation_records": len(validation),
                "training_families": len({
                    train_families[r.record_id]
                    for r in training
                }),
                "validation_families": len({
                    val_families[r.record_id]
                    for r in validation
                }),
                "training_distribution": dict(Counter(y_train)),
                "validation_distribution": dict(Counter(y_val)),
                "predicted_distribution": dict(Counter(predicted)),
                "feature_names": list(names),
                "mode": args.mode,
                "hybrid_audit": (
                    None if hybrid_audit is None else {
                        key: value
                        for key, value in hybrid_audit.items()
                        if key != "sentence_training_manifest"
                    }
                ),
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
                    "family_id": val_families[record.record_id],
                    "actual": actual,
                    "predicted": prediction,
                    "probabilities": probability.tolist(),
                }
                for record, actual, prediction, probability in zip(
                    validation, y_val, predicted, probabilities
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

            mlflow.log_metrics({
                "dataset.training_records": len(training),
                "dataset.validation_records": len(validation),
                "dataset.training_families":
                    report["training_families"],
                "dataset.validation_families":
                    report["validation_families"],
                "model.feature_count": len(names),
            })

            for label, scores in per_class.items():

                for key, value in scores.items():

                    mlflow.log_metric(
                        f"validation.{label}.{key}",
                        value,
                    )

            mlflow.log_dict(
                report,
                "document_baseline/report.json",
            )

            mlflow.log_dict(
                {
                    "class_order": LABELS,
                    "predictions": predictions,
                },
                "document_baseline/predictions.json",
            )

            mlflow.log_dict(
                {
                    "records": [
                        {
                            "record_id": record.record_id,
                            "family_id": train_families[
                                record.record_id
                            ],
                        }
                        for record in training
                    ]
                },
                "document_baseline/training_manifest.json",
            )

            if hybrid_audit is not None:

                mlflow.log_dict(
                    hybrid_audit,
                    "hybrid/training_audit.json",
                )

                for key in (
                    "sentence_training_records",
                    "sentence_model_fits",
                    "family_excluded_models",
                    "family_excluded_documents",
                ):

                    mlflow.log_metric(
                        f"hybrid.{key}",
                        hybrid_audit[key],
                    )

            if args.algorithm == "mlp":

                classifier = model.named_steps["classifier"]

                history = classifier.loss_history_

                mlflow.log_dict(
                    {
                        "epochs": list(range(len(history))),
                        "training_loss": history,
                        "class_weights": classifier.class_weights_,
                        "parameter_count":
                            classifier.parameter_count_,
                    },
                    "neural/training_history.json",
                )

                for epoch, loss in enumerate(history):

                    mlflow.log_metric(
                        "neural.training_loss",
                        loss,
                        step=epoch,
                    )

                mlflow.log_metrics({
                    "neural.initial_loss": history[0],
                    "neural.final_loss": history[-1],
                    "neural.parameter_count":
                        classifier.parameter_count_,
                    "neural.epochs": classifier.n_iter_,
                })

            model_path = Path(directory) / "document_model.joblib"

            joblib.dump(model, model_path, compress=3)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )

            mlflow.log_metric(
                "model.serialized_bytes",
                model_path.stat().st_size,
            )

            print(f"\n{model_experiment} DOCUMENT CLASSIFIER")
            print("=" * 60)
            print(json.dumps(report, indent=2))
            print("\nFrozen test set not evaluated.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
