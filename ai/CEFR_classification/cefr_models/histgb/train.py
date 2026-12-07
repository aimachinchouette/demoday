"""Reproduce the selected M2 training and temperature calibration.

The original feature calculations, data checks and metric functions are retained.
This entry point is independent of the original research tracking server.
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score,
    confusion_matrix, f1_score, precision_recall_fscore_support, log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .document_features import DOCUMENT_FEATURES, build_document_model
from .prepare_data import (
    CANONICAL_LABELS, LOCK_PATH, CATALOGUE_PATH, decode_json,
    verify_digest, load_frozen_partition,
)

LABELS = list(CANONICAL_LABELS)
EPSILON = 1e-12
SEED = 42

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


def validate_probabilities(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    assert values.ndim == 2

    assert values.shape[1] == len(LABELS)

    assert np.isfinite(values).all()

    assert np.all(values >= 0)

    assert np.all(values <= 1)

    assert np.allclose(
        values.sum(axis=1),
        1.0,
    )

    return values


def log_probabilities(probabilities):

    return np.log(
        np.clip(
            probabilities,
            EPSILON,
            1.0,
        )
    )


def temperature_scale(probabilities, temperature):

    return softmax(
        log_probabilities(probabilities)
        / temperature,
        axis=1,
    )


def fit_temperature(probabilities, actual):

    def objective(log_temperature):

        temperature = float(
            np.exp(log_temperature)
        )

        calibrated = temperature_scale(
            probabilities,
            temperature,
        )

        return log_loss(
            actual,
            calibrated,
            labels=LABELS,
        )

    result = minimize_scalar(
        objective,
        bounds=(
            np.log(0.05),
            np.log(20.0),
        ),
        method="bounded",
        options={"xatol": 1e-8},
    )

    if not result.success:

        raise RuntimeError(
            "Temperature optimisation failed."
        )

    return float(np.exp(result.x))


def calibration_metrics(actual, probabilities):

    probabilities = validate_probabilities(
        probabilities
    )

    actual_indices = np.asarray([
        LABELS.index(label)
        for label in actual
    ])

    predicted_indices = (
        probabilities.argmax(axis=1)
    )

    predicted = [
        LABELS[index]
        for index in predicted_indices
    ]

    correct = (
        actual_indices == predicted_indices
    )

    confidence = probabilities.max(axis=1)

    one_hot = np.eye(
        len(LABELS)
    )[actual_indices]

    brier = float(
        np.mean(
            np.sum(
                (probabilities - one_hot) ** 2,
                axis=1,
            )
        )
    )

    metrics, per_class, matrix = (
        evaluate_predictions(
            list(actual),
            predicted,
        )
    )

    reliability = []

    for index in range(5):

        lower = index / 5

        upper = (index + 1) / 5

        mask = (
            (confidence >= lower)
            & (
                confidence <= upper
                if index == 4
                else confidence < upper
            )
        )

        count = int(mask.sum())

        if not count:
            continue

        mean_confidence = float(
            confidence[mask].mean()
        )

        accuracy = float(
            correct[mask].mean()
        )

        reliability.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "documents": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
            "calibration_gap": abs(
                mean_confidence - accuracy
            ),
        })

    ece = sum(
        row["documents"] / len(actual)
        * row["calibration_gap"]
        for row in reliability
    )

    metrics.update({
        "negative_log_likelihood": float(
            log_loss(
                actual,
                probabilities,
                labels=LABELS,
            )
        ),
        "multiclass_brier_score": brier,
        "expected_calibration_error_5_bins":
            float(ece),
        "mean_confidence":
            float(confidence.mean()),
        "confidence_accuracy_gap":
            float(
                confidence.mean()
                - correct.mean()
            ),
    })

    return (
        metrics,
        per_class,
        matrix,
        reliability,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fetch_membership(args):
    # The imported run has a different ID; use the frozen artifact fingerprint.
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=args.tracking_uri)
    lock = decode_json(LOCK_PATH.read_bytes())
    runs = client.search_runs(
        [args.experiment_id],
        filter_string="attributes.run_name = 'D05-grouped-partition-candidate'",
        max_results=100,
    )
    with TemporaryDirectory() as temp:
        for run in runs:
            if run.info.status != "FINISHED":
                continue
            try:
                destination = Path(temp) / run.info.run_id
                destination.mkdir()
                path = Path(client.download_artifacts(
                    run.info.run_id, lock["manifest_artifact"], str(destination)
                ))
            except Exception as exc:
                print(f"Could not read {run.info.run_id}: {exc}")
                continue
            if digest(path) == lock["manifest_sha256"]:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("xb") as stream:
                    stream.write(path.read_bytes())
                print(f"Verified membership: {args.output}; source run: {run.info.run_id}")
                return
    raise RuntimeError("Matching frozen membership artifact not found. Use an authorized original copy; do not regenerate a different split.")


def development_documents(raw_dir, membership):
    partitions = []
    for name, documents, sentences, expected_families in (
        ("train", 471, 7694, 196), ("validation", 157, 2563, 61)
    ):
        records, families = load_frozen_partition(raw_dir, membership, name)
        selected = sorted((r for r in records if r.granularity == "document"), key=lambda r: r.record_id)
        groups = [families[r.record_id] for r in selected]
        if (len(selected) != documents or len(set(groups)) != expected_families
                or sum(r.granularity == "sentence" for r in records) != sentences
                or set(r.cefr_level for r in selected) != set(LABELS)):
            raise RuntimeError(f"Unexpected {name} partition.")
        partitions.append((selected, groups, set(families.values())))
    if partitions[0][2] & partitions[1][2]:
        raise RuntimeError("Family leakage detected.")
    return partitions


def report(actual, probabilities):
    metrics, per_class, matrix, reliability = calibration_metrics(actual, probabilities)
    return {"metrics": metrics, "per_class": per_class,
            "confusion_matrix": {"labels": LABELS, "rows": "actual", "columns": "predicted", "values": matrix},
            "reliability": reliability}


def train(args):
    (training, train_groups, _), (validation, val_groups, _) = development_documents(args.raw_dir, args.membership)
    x_train = [r.text for r in training]
    y_train = [r.cefr_level for r in training]
    x_val = [r.text for r in validation]
    y_val = np.asarray([r.cefr_level for r in validation])
    model = build_document_model("histgb", class_weight="balanced")
    with threadpool_limits(limits=2):
        model.fit(x_train, y_train)
        if list(model.classes_) != LABELS:
            raise RuntimeError("Unexpected class order.")
        probabilities = validate_probabilities(model.predict_proba(x_val))
        # Estimate calibration quality out of fold; final fit uses validation only.
        oof = np.full_like(probabilities, np.nan)
        assigned = np.zeros(len(y_val), dtype=int)
        folds = []
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        groups = np.asarray(val_groups)
        for fit, evaluate in splitter.split(probabilities, y_val, groups):
            if set(groups[fit]) & set(groups[evaluate]) or set(y_val[fit]) != set(LABELS):
                raise RuntimeError("Invalid calibration fold.")
            t = fit_temperature(probabilities[fit], y_val[fit])
            oof[evaluate] = temperature_scale(probabilities[evaluate], t)
            assigned[evaluate] += 1
            folds.append({"temperature": t, "fit_documents": len(fit), "evaluation_documents": len(evaluate)})
        if not np.all(assigned == 1) or not np.array_equal(oof.argmax(axis=1), probabilities.argmax(axis=1)):
            raise RuntimeError("Invalid out-of-fold calibration.")
        temperature = fit_temperature(probabilities, y_val)
    args.output.mkdir(parents=True, exist_ok=False)
    model_path = args.output / "document_model.joblib"
    joblib.dump(model, model_path, compress=3)
    calibrator_path = args.output / "temperature_calibrator.json"
    write_json(calibrator_path, {"version": "1.0.0", "method": "temperature_scaling",
        "temperature": temperature, "epsilon": EPSILON, "class_order": LABELS,
        "fit_partition": "validation", "fit_documents": len(validation), "production_approved": False})
    majority = Counter(y_train).most_common(1)[0][0]
    majority_metrics, _, _ = evaluate_predictions(y_val.tolist(), [majority] * len(y_val))
    summary = {"training_documents": len(training), "validation_documents": len(validation),
        "training_distribution": dict(Counter(y_train)), "feature_names": list(DOCUMENT_FEATURES),
        "classifier_parameters": model.named_steps["classifier"].get_params(),
        "validation_raw": report(y_val, probabilities), "validation_calibrated_oof": report(y_val, oof),
        "calibration_folds": folds, "temperature": temperature, "majority_baseline": majority_metrics,
        "reserved_test_evaluated": False, "membership_sha256": digest(args.membership),
        "catalogue_sha256": digest(CATALOGUE_PATH), "model_sha256": digest(model_path),
        "calibrator_sha256": digest(calibrator_path),
        "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")}}
    write_json(args.output / "training_report.json", summary)
    print(json.dumps({"validation": summary["validation_raw"]["metrics"],
                      "temperature": temperature, "output": str(args.output)}, indent=2))
    if args.tracking_uri:
        import mlflow
        mlflow.set_tracking_uri(args.tracking_uri)
        with mlflow.start_run(experiment_id=args.experiment_id, run_name="M2-HistGB-reproduction"):
            mlflow.log_params({"algorithm": "histgb", "balancing": "weighted", "seed": SEED,
                "training_documents": 471, "validation_documents": 157, "partition": "F2-v1.1.0",
                "membership_sha256": summary["membership_sha256"], "temperature": temperature})
            mlflow.set_tags({"evaluation_type": "development_reproduction", "test_evaluated": "false"})
            for key in ("validation_raw", "validation_calibrated_oof"):
                mlflow.log_metrics({f"{key}.{k}": v for k, v in summary[key]["metrics"].items()})
            # Report only: no restricted raw data or new model binaries uploaded.
            mlflow.log_artifact(str(args.output / "training_report.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-membership")
    fetch.add_argument("--tracking-uri", required=True)
    fetch.add_argument("--experiment-id", default="5")
    fetch.add_argument("--output", type=Path, required=True)
    fetch.set_defaults(action=fetch_membership)
    fit = commands.add_parser("train")
    fit.add_argument("--raw-dir", type=Path, required=True)
    fit.add_argument("--membership", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--tracking-uri", help="Optional MLflow report logging; omitted by default.")
    fit.add_argument("--experiment-id", default="5")
    fit.set_defaults(action=train)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
