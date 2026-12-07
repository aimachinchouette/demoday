"""M1a: frozen-data TF-IDF sentence classification baseline."""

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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from research.datasets.audit import EXPERIMENT_NAME
from research.datasets.loader import decode_json, load_catalogue
from research.datasets.schema import CANONICAL_LABELS
from research.datasets.frozen import (
    LOCK_PATH,
    CATALOGUE_PATH,
    load_frozen_partition,
)
from research.datasets.partition_audit import (
    download_partition_artifacts,
)
from research.runner import run_experiment


from research.datasets.balancing import (
    BALANCING_VERSION,
    STRATEGIES,
    EXPERIMENT_IDS,
    balance_records,
    summarize_balancing,
)


from research.linguistic_features import (
    FEATURE_VERSION,
    build_feature_model,
)


MODEL_VERSION = "1.4.0"
CLEANING_RUN_ID = "41f7e750d01e44a2b0048cc696eca679"
VARIANTS = ("D01", "D03a", "D03b")
LABELS = list(CANONICAL_LABELS)
SEED = 42


def build_model(class_weight=None):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                token_pattern=r"(?u)\b\w+\b",
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                stop_words=None,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                class_weight=class_weight,
                random_state=SEED,
            ),
        ),
    ])


def family_sample_weights(records, families):

    identifiers = [record.record_id for record in records]

    if not identifiers:
        raise ValueError("Empty training dataset.")

    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Family weighting requires unique records.")

    counts = Counter(
        families[identifier] for identifier in identifiers
    )

    scale = len(identifiers) / len(counts)

    return np.array([
        scale / counts[families[identifier]]
        for identifier in identifiers
    ], dtype=float)


def fit_sentence_model(
    model, x_train, y_train,
    *, vocabulary_texts=None, sample_weights=None,
):

    fit_parameters = {}

    if sample_weights is not None:

        fit_parameters["sample_weight"] = sample_weights

    if vocabulary_texts is None:

        model.fit(
            x_train,
            y_train,
            **{
                f"classifier__{key}": value
                for key, value in fit_parameters.items()
            },
        )

    else:

        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]

        vectorizer.fit(vocabulary_texts)

        classifier.fit(
            vectorizer.transform(x_train),
            y_train,
            **fit_parameters,
        )

    return model


def select_variant(records, families, decisions):

    lookup = {
        record.record_id: record
        for record in records
    }

    manifest = {
        row["record_id"]: row
        for row in decisions
    }

    if (
        len(manifest) != len(decisions)
        or set(manifest) != set(lookup)
        or set(families) != set(lookup)
    ):
        raise RuntimeError("Training manifest mismatch.")

    retained = set()

    for identifier, row in manifest.items():

        record = lookup[identifier]

        if row["family_id"] != families[identifier]:
            raise RuntimeError("Family identifier mismatch.")

        disposition = row["disposition"]

        if disposition == "retain":

            if row["representative"] is not None:
                raise RuntimeError("Unexpected representative.")

            retained.add(identifier)

        elif disposition == "quarantine_label_conflict":

            if row["representative"] is not None:
                raise RuntimeError("Unexpected representative.")

        elif disposition == "redundant_copy":

            representative = row["representative"]

            if (
                representative not in lookup
                or representative == identifier
                or manifest[representative]["disposition"]
                    != "retain"
                or families[representative] != families[identifier]
                or lookup[representative].cefr_level
                    != record.cefr_level
                or lookup[representative].granularity
                    != record.granularity
            ):
                raise RuntimeError("Invalid representative.")

        else:
            raise RuntimeError("Unknown cleaning disposition.")

        if (
            record.granularity == "document"
            and disposition != "retain"
        ):
            raise RuntimeError("Document record modified.")

    return sorted(
        (
            record for record in records
            if record.record_id in retained
            and record.granularity == "sentence"
        ),
        key=lambda record: record.record_id,
    )


def evaluate_predictions(actual, predicted):

    if len(actual) != len(predicted) or not len(actual):
        raise ValueError("Invalid prediction count.")

    if not set(actual) <= set(LABELS):
        raise ValueError("Invalid reference labels.")

    if not set(predicted) <= set(LABELS):
        raise ValueError("Invalid predicted labels.")

    indices = {
        label: index
        for index, label in enumerate(LABELS)
    }

    true_indices = np.array([
        indices[label] for label in actual
    ])

    predicted_indices = np.array([
        indices[label] for label in predicted
    ])

    errors = predicted_indices - true_indices

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0,
        )
    )

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predicted)
        ),
        "macro_f1": float(
            f1_score(
                actual, predicted,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "ordinal_mae": float(
            np.mean(np.abs(errors))
        ),
        "within_one_level": float(
            np.mean(np.abs(errors) <= 1)
        ),
        "overestimation_rate": float(
            np.mean(errors > 0)
        ),
        "underestimation_rate": float(
            np.mean(errors < 0)
        ),
        "mean_signed_error": float(
            np.mean(errors)
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(
                actual,
                predicted,
                labels=LABELS,
                weights="quadratic",
            )
        ),
    }

    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }

    matrix = confusion_matrix(
        actual, predicted, labels=LABELS
    ).tolist()

    return metrics, per_class, matrix


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir", type=Path, required=True
    )

    parser.add_argument(
        "--variant", choices=VARIANTS, required=True
    )

    parser.add_argument(
        "--balancing",
        choices=STRATEGIES,
        default="natural",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--family-weighting",
        action="store_true",
    )

    parser.add_argument(
        "--unique-vocabulary",
        action="store_true",
    )

    parser.add_argument(
        "--representation",
        choices=("tfidf", "readability", "linguistic", "neural"),
        default="tfidf",
    )

    args = parser.parse_args()

    if args.unique_vocabulary and args.representation != "tfidf":
        parser.error("Unique vocabulary is specific to TF-IDF.")

    if args.representation == "neural" and args.family_weighting:
        parser.error("Neural family weighting is not implemented.")

    model_experiment = {
        "tfidf": "M1a",
        "readability": "M0",
        "linguistic": "M1b",
        "neural": "M4s",
    }[args.representation]

    model_configuration = {
        "representation": args.representation,
        "feature_version": FEATURE_VERSION,
    }

    if args.representation == "tfidf":

        model_configuration.update({
            "vectorizer": "tfidf",
            "lowercase": True,
            "ngram_range": "1,2",
            "min_df": 2,
            "sublinear_tf": True,
            "stop_words": "none",
            "classifier": "logistic_regression",
            "solver": "lbfgs",
            "C": 1.0,
            "max_iter": 1000,
        })

    elif args.representation == "readability":

        model_configuration.update({
            "classifier": "logistic_regression",
            "scaler": "standard",
            "solver": "lbfgs",
            "C": 1.0,
            "max_iter": 1000,
        })

    elif args.representation == "neural":

        from research.neural_classifier import NEURAL_VERSION

        model_configuration.update({
            "classifier": "pytorch_mlp",
            "neural_version": NEURAL_VERSION,
            "scaler": "standard",
            "hidden_size": 16,
            "activation": "ReLU",
            "optimizer": "AdamW",
            "loss": "cross_entropy",
            "learning_rate": 0.003,
            "weight_decay": 0.01,
            "epochs": 100,
            "batch_size": 32,
            "device": "cpu",
            "torch_threads": 1,
            "validation_used_for_optimization": False,
        })

    else:

        model_configuration.update({
            "classifier": "hist_gradient_boosting",
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "early_stopping": False,
        })

    if args.family_weighting and args.balancing != "natural":
        parser.error("Family weighting requires natural sampling.")

    if args.unique_vocabulary and args.balancing != "oversample":
        parser.error("Unique vocabulary requires oversampling.")

    treatment = (
        "D04-family-weighted" if args.family_weighting
        else "D09-fixed-tfidf" if args.unique_vocabulary
        else EXPERIMENT_IDS[args.balancing]
    )

    class_weight = (
        "balanced" if args.balancing == "weighted"
        else None
    )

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

    if cleaning_run.data.tags.get("research.experiment") != "D03":
        raise RuntimeError("Invalid cleaning experiment.")

    if cleaning_run.data.params.get("partition_run_id") != partition_id:
        raise RuntimeError("Cleaning partition mismatch.")

    if partition_run.data.tags.get("partition_status") != "frozen":
        raise RuntimeError("Partition is not frozen.")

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

        with run_experiment(
            EXPERIMENT_NAME,
            (
                f"{model_experiment}-{args.variant}-"
                f"{treatment}-"
                f"seed{args.seed}-{args.representation}"
            ),
            phases=("preparation", "training", "validation"),
            parameters={
                "model_version": MODEL_VERSION,
                "dataset_variant": args.variant,
                "cleaning_run_id": CLEANING_RUN_ID,
                "partition_run_id": partition_id,
                "partition_manifest_sha256": lock["manifest_sha256"],
                "granularity": "sentence",
                **model_configuration,
                "class_weight": class_weight or "none",
                "balancing": args.balancing,
                "balancing_version": BALANCING_VERSION,
                "balancing_experiment": treatment,
                "family_weighting": args.family_weighting,
                "tfidf_fit_scope": (
                    "unique_training_records"
                    if args.unique_vocabulary
                    else (
                        "sampled_training_records"
                        if args.representation == "tfidf"
                        else "not_applicable"
                    )
                ),
                "balancing_seed": args.seed,
                "seed": SEED,
                "evaluation_partition": "validation",
            },
            input_files=inputs,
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

                validation, validation_families = load_frozen_partition(
                    args.raw_dir,
                    paths["partition"],
                    "validation",
                )

                if set(train_families.values()) & set(
                    validation_families.values()
                ):
                    raise RuntimeError("Family leakage detected.")

                decisions = decode_json(
                    paths["variant"].read_bytes()
                )["decisions"]

                training = select_variant(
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

                expected_training = cleaning_run.data.metrics[
                    f"{args.variant}.retained_records"
                ] - 471

                if len(training) != expected_training:
                    raise RuntimeError("Training count mismatch.")

                if len(validation) != 2563:
                    raise RuntimeError("Validation count mismatch.")

                original_training = training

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

                sample_weights = None

                if args.family_weighting:

                    sample_weights = family_sample_weights(
                        training, train_families
                    )

                    weights_by_id = {
                        record.record_id: float(weight)
                        for record, weight in zip(
                            training, sample_weights
                        )
                    }

                    for row in sample_manifest:

                        row["sample_weight"] = weights_by_id[
                            row["record_id"]
                        ]

                    balancing_report.update({
                        "family_weighting": True,
                        "sample_weight_sum": float(
                            sample_weights.sum()
                        ),
                        "sample_weight_min": float(
                            sample_weights.min()
                        ),
                        "sample_weight_max": float(
                            sample_weights.max()
                        ),
                        "effective_sample_size": float(
                            sample_weights.sum() ** 2
                            / np.square(sample_weights).sum()
                        ),
                    })

                vocabulary_texts = (
                    [record.text for record in original_training]
                    if args.unique_vocabulary
                    else None
                )

                balancing_report["tfidf_fit_scope"] = (
                    "unique_training_records"
                    if args.unique_vocabulary
                    else (
                        "sampled_training_records"
                        if args.representation == "tfidf"
                        else "not_applicable"
                    )
                )

                x_train = [record.text for record in training]
                y_train = [record.cefr_level for record in training]

                x_validation = [
                    record.text for record in validation
                ]

                y_validation = [
                    record.cefr_level for record in validation
                ]

                if (
                    set(y_train) != set(LABELS)
                    or set(y_validation) != set(LABELS)
                ):
                    raise RuntimeError("Incomplete class coverage.")

            if args.representation == "tfidf":

                model = build_model(class_weight=class_weight)

            else:

                model = build_feature_model(
                    args.representation,
                    class_weight=class_weight,
                )

            with experiment.phase("training"):

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "error", ConvergenceWarning
                    )

                    fit_sentence_model(
                        model,
                        x_train,
                        y_train,
                        vocabulary_texts=vocabulary_texts,
                        sample_weights=sample_weights,
                    )

            with experiment.phase("validation"):

                probabilities = model.predict_proba(
                    x_validation
                )

                classes = list(model.classes_)

                if classes != LABELS:
                    raise RuntimeError("Class order mismatch.")

                if (
                    probabilities.shape != (
                        len(validation), len(LABELS)
                    )
                    or not np.isfinite(probabilities).all()
                    or not np.allclose(
                        probabilities.sum(axis=1), 1.0
                    )
                ):
                    raise RuntimeError("Invalid probabilities.")

                predicted = [
                    classes[index]
                    for index in probabilities.argmax(axis=1)
                ]

                metrics, per_class, matrix = (
                    evaluate_predictions(
                        y_validation, predicted
                    )
                )

            majority_label = Counter(
                y_train
            ).most_common(1)[0][0]

            majority_metrics, _, _ = evaluate_predictions(
                y_validation,
                [majority_label] * len(validation),
            )

            report = {
                "model_version": MODEL_VERSION,
                "variant": args.variant,
                "balancing": balancing_report,
                "treatment": treatment,
                "balancing_seed": args.seed,
                "training_records": len(training),
                "validation_records": len(validation),
                "training_distribution": dict(Counter(y_train)),
                "validation_distribution": dict(
                    Counter(y_validation)
                ),
                "predicted_distribution": dict(Counter(predicted)),
                "representation": args.representation,
                "vocabulary_size": (
                    len(model.named_steps["tfidf"].vocabulary_)
                    if args.representation == "tfidf"
                    else None
                ),
                "feature_count": (
                    len(model.named_steps["tfidf"].vocabulary_)
                    if args.representation == "tfidf"
                    else len(
                        model.named_steps["features"]
                        .get_feature_names_out()
                    )
                ),
                "feature_names": (
                    None
                    if args.representation == "tfidf"
                    else model.named_steps["features"]
                    .get_feature_names_out().tolist()
                ),
                "iterations": np.asarray(
                    model.named_steps["classifier"].n_iter_
                ).tolist(),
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
                    "family_id": validation_families[
                        record.record_id
                    ],
                    "actual": actual,
                    "predicted": prediction,
                    "probabilities": row.tolist(),
                }
                for record, actual, prediction, row in zip(
                    validation,
                    y_validation,
                    predicted,
                    probabilities,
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
                "model.feature_count": report["feature_count"],
            })

            if report["vocabulary_size"] is not None:

                mlflow.log_metric(
                    "model.vocabulary_size",
                    report["vocabulary_size"],
                )

            for label, scores in per_class.items():

                for key, value in scores.items():

                    mlflow.log_metric(
                        f"validation.{label}.{key}",
                        value,
                    )

            mlflow.log_dict(
                report,
                "sentence_baseline/report.json",
            )

            mlflow.log_dict(
                {
                    "class_order": LABELS,
                    "predictions": predictions,
                },
                "sentence_baseline/predictions.json",
            )

            mlflow.log_dict(
                balancing_report,
                "balancing/report.json",
            )

            mlflow.log_dict(
                {"samples": sample_manifest},
                "balancing/training_manifest.json",
            )

            for key, value in balancing_report.items():

                if type(value) in (int, float):
                    mlflow.log_metric(
                        f"balancing.{key}", value
                    )

            for label, count in balancing_report["after"].items():

                mlflow.log_metric(
                    f"balancing.{label}.samples", count
                )

            for label, weight in (
                balancing_report["class_weights"].items()
            ):

                mlflow.log_metric(
                    f"balancing.{label}.weight", weight
                )

            if args.representation == "neural":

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

            model_path = Path(directory) / "sentence_model.joblib"

            joblib.dump(model, model_path, compress=3)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model",
            )

            mlflow.log_metric(
                "model.serialized_bytes",
                model_path.stat().st_size,
            )

            print()
            print(f"{model_experiment} SENTENCE CLASSIFIER")
            print("=" * 60)
            print(json.dumps(report, indent=2))
            print()
            print("Frozen test set not evaluated.")
            print("MLflow run ID:", experiment.run_id)


if __name__ == "__main__":
    main()
