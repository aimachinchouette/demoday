"""M5c: family-safe transformer hybrid document classification."""

import argparse
import gc
import hashlib
import json
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from research.document_features import (
    build_document_model,
)

from research.sentence_baseline import (
    LABELS,
    evaluate_predictions,
)

from threadpoolctl import threadpool_limits


SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 8

CONFIGURATIONS = (
    "M5c-D01-natural",
    "M5c-D03a-weighted",
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda item: (
                item.tolist()
                if isinstance(item, np.ndarray)
                else item.item()
            ),
        ),
        encoding="utf-8",
    )


def load_documents(directory, manifest, partition):

    metadata = manifest["files"][partition]

    path = directory / metadata["filename"]

    if sha256_file(path) != metadata["sha256"]:
        raise RuntimeError("Document fingerprint mismatch.")

    with path.open("r", encoding="utf-8") as stream:

        rows = [
            json.loads(line)
            for line in stream
            if line.strip()
        ]

    if len(rows) != metadata["records"]:
        raise RuntimeError("Document count mismatch.")

    if len({r["record_id"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate document identifiers.")

    if any(r["granularity"] != "document" for r in rows):
        raise RuntimeError("Unexpected record granularity.")

    if {r["cefr_level"] for r in rows} != set(LABELS):
        raise RuntimeError("Incomplete CEFR coverage.")

    return rows


def segment_sentences(text):

    from research.document_features import split_document

    sentences = split_document(text)

    if not sentences:
        raise ValueError("Document contains no sentences.")

    return sentences


def aggregate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != len(LABELS)
        or not len(probabilities)
    ):
        raise RuntimeError("Invalid sentence probabilities.")

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite probabilities.")

    if not np.allclose(
        probabilities.sum(axis=1), 1.0
    ):
        raise RuntimeError("Invalid probability sums.")

    levels = np.arange(len(LABELS))

    expected_levels = probabilities @ levels

    predicted = probabilities.argmax(axis=1)

    distribution = np.bincount(
        predicted,
        minlength=len(LABELS),
    ) / len(predicted)

    confidence = probabilities.max(axis=1)

    entropy = -np.sum(
        probabilities
        * np.log(
            np.clip(probabilities, 1e-12, 1.0)
        ),
        axis=1,
    )

    return np.concatenate([
        probabilities.mean(axis=0),
        probabilities.std(axis=0),
        probabilities.min(axis=0),
        probabilities.max(axis=0),
        distribution,
        [
            expected_levels.mean(),
            expected_levels.std(),
            expected_levels.min(),
            expected_levels.max(),
            np.median(expected_levels),
            np.percentile(expected_levels, 25),
            np.percentile(expected_levels, 75),
            np.percentile(expected_levels, 90),
            confidence.mean(),
            confidence.std(),
            entropy.mean(),
            entropy.std(),
        ],
    ])


def probability_feature_names():

    names = []

    for statistic in (
        "mean",
        "std",
        "min",
        "max",
        "predicted_fraction",
    ):

        names.extend([
            f"sentence_{statistic}_{label}"
            for label in LABELS
        ])

    names.extend([
        "expected_level_mean",
        "expected_level_std",
        "expected_level_min",
        "expected_level_max",
        "expected_level_median",
        "expected_level_p25",
        "expected_level_p75",
        "expected_level_p90",
        "confidence_mean",
        "confidence_std",
        "entropy_mean",
        "entropy_std",
    ])

    return names


class SentenceEvaluator:

    def __init__(
        self,
        checkpoint,
        device="cuda",
        batch_size=BATCH_SIZE,
    ):

        self.device = torch.device(device)

        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                checkpoint,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
        )

        labels = [
            self.model.config.id2label[index]
            for index in range(len(LABELS))
        ]

        if labels != LABELS:
            raise RuntimeError("Checkpoint label order mismatch.")

        self.model.requires_grad_(False)

        self.model.to(
            device=self.device,
            dtype=torch.float32,
        )

        self.model.eval()

    def predict_probabilities(self, sentences):

        batches = []

        with torch.inference_mode():

            for start in range(
                0, len(sentences), self.batch_size
            ):

                texts = sentences[
                    start:start + self.batch_size
                ]

                inputs = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )

                inputs = {
                    key: value.to(self.device)
                    for key, value in inputs.items()
                }

                logits = self.model(**inputs).logits

                probabilities = torch.softmax(
                    logits.float(),
                    dim=1,
                )

                batches.append(
                    probabilities.cpu().numpy()
                )

        return np.concatenate(
            batches,
            axis=0,
        )

    def document_features(self, documents):

        sentence_groups = [
            segment_sentences(row["text"])
            for row in documents
        ]

        sentences = [
            sentence
            for group in sentence_groups
            for sentence in group
        ]

        print(
            "Extracting probabilities for",
            len(sentences),
            "sentences.",
            flush=True,
        )

        probability_batches = []

        chunk_size = 256

        for start in range(
            0, len(sentences), chunk_size
        ):

            probability_batches.append(
                self.predict_probabilities(
                    sentences[
                        start:start + chunk_size
                    ]
                )
            )

            completed = min(
                start + chunk_size,
                len(sentences),
            )

            print(
                f"Processed {completed}/{len(sentences)} sentences",
                flush=True,
            )

        probabilities = np.concatenate(
            probability_batches,
            axis=0,
        )

        features = []

        offset = 0

        for group in sentence_groups:

            end = offset + len(group)

            features.append(
                aggregate_probabilities(
                    probabilities[offset:end]
                )
            )

            offset = end

        if offset != len(probabilities):
            raise RuntimeError("Sentence accounting mismatch.")

        return np.asarray(
            features,
            dtype=np.float64,
        )


def build_classifier(algorithm, balancing):

    weight = (
        "balanced"
        if balancing == "weighted"
        else None
    )

    if algorithm == "logistic":

        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=weight,
                    random_state=SEED,
                ),
            ),
        ])

    if algorithm == "histgb":

        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            class_weight=weight,
            random_state=SEED,
            early_stopping=False,
        )

    raise ValueError("Unknown algorithm.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--documents",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--encoders",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    document_manifest = read_json(
        args.documents / "document_manifest.json"
    )

    sentence_manifest = read_json(
        args.encoders / "sentence_dataset_manifest.json"
    )

    if document_manifest["test_included"]:
        raise RuntimeError("Test data must remain reserved.")

    if sentence_manifest["test_included"]:
        raise RuntimeError("Unexpected sentence test data.")

    if (
        document_manifest["partition_manifest_sha256"]
        != sentence_manifest["partition_manifest_sha256"]
    ):
        raise RuntimeError("Frozen partition mismatch.")

    training = load_documents(
        args.documents,
        document_manifest,
        "train",
    )

    validation = load_documents(
        args.documents,
        document_manifest,
        "validation",
    )

    assert len(training) == 471
    assert len(validation) == 157

    assert not (
        {r["family_id"] for r in training}
        & {r["family_id"] for r in validation}
    )

    expected_families = read_json(
        args.encoders / "document_families.json"
    )

    for partition, rows in (
        ("train", training),
        ("validation", validation),
    ):

        actual = {
            (r["record_id"], r["family_id"])
            for r in rows
        }

        expected = {
            (r["record_id"], r["family_id"])
            for r in expected_families[partition]
        }

        if actual != expected:
            raise RuntimeError(
                "Document family membership mismatch."
            )

    y_train = [
        row["cefr_level"]
        for row in training
    ]

    y_val = [
        row["cefr_level"]
        for row in validation
    ]

    print("Extracting existing linguistic document features.")

    document_pipeline = build_document_model(
        "logistic",
        None,
    )

    # Reuse the feature extraction steps of the existing
    # document pipeline without fitting its classifier.
    feature_step = document_pipeline.named_steps["features"]

    x_train_document = np.asarray(
        feature_step.fit_transform([
            row["text"] for row in training
        ]),
        dtype=np.float64,
    )

    x_val_document = np.asarray(
        feature_step.transform([
            row["text"] for row in validation
        ]),
        dtype=np.float64,
    )

    linguistic_names = list(
        feature_step.get_feature_names_out()
    )

    results = []

    for configuration in CONFIGURATIONS:

        print("\n" + "=" * 70)
        print(configuration)
        print("=" * 70)

        source = args.encoders / configuration

        checkpoint = source / "sentence_model"

        source_report = read_json(
            source / "sentence_model_report.json"
        )

        plan = source_report["exclusion_plan"]

        if plan["excluded_sentences"] > 0:

            if not source_report["retrained"]:
                raise RuntimeError(
                    "Family-excluded model was not retrained."
                )

        configuration_dir = (
            args.output / configuration
        )

        configuration_dir.mkdir(exist_ok=True)

        started = time.perf_counter()

        evaluator = SentenceEvaluator(
            checkpoint,
            device=args.device,
            batch_size=args.batch_size,
        )

        if args.device == "cuda":

            torch.cuda.reset_peak_memory_stats()

        x_train_sentence = (
            evaluator.document_features(training)
        )

        x_val_sentence = (
            evaluator.document_features(validation)
        )

        if args.device == "cuda":

            torch.cuda.synchronize()

            peak_memory = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

        else:

            peak_memory = None

        extraction_seconds = (
            time.perf_counter() - started
        )

        del evaluator

        gc.collect()

        if args.device == "cuda":
            torch.cuda.empty_cache()

        np.savez_compressed(
            configuration_dir / "document_features.npz",
            x_train_document=x_train_document,
            x_val_document=x_val_document,
            x_train_sentence=x_train_sentence,
            x_val_sentence=x_val_sentence,
        )

        feature_sets = {
            "sentence": (
                x_train_sentence,
                x_val_sentence,
                probability_feature_names(),
            ),
            "hybrid": (
                np.concatenate([
                    x_train_document,
                    x_train_sentence,
                ], axis=1),
                np.concatenate([
                    x_val_document,
                    x_val_sentence,
                ], axis=1),
                linguistic_names
                + probability_feature_names(),
            ),
        }

        for representation, (
            x_train, x_val, feature_names
        ) in feature_sets.items():

            assert np.isfinite(x_train).all()
            assert np.isfinite(x_val).all()

            assert x_train.shape == (
                len(training), len(feature_names)
            )

            assert x_val.shape == (
                len(validation), len(feature_names)
            )

            for algorithm in ("logistic", "histgb"):

                for balancing in ("natural", "weighted"):

                    name = (
                        f"{configuration}-"
                        f"{representation}-"
                        f"{algorithm}-{balancing}"
                    )

                    model = build_classifier(
                        algorithm,
                        balancing,
                    )

                    started = time.perf_counter()

                    with threadpool_limits(limits=2):

                        model.fit(x_train, y_train)

                        probabilities = (
                            model.predict_proba(x_val)
                        )

                    elapsed = (
                        time.perf_counter() - started
                    )

                    assert list(model.classes_) == LABELS

                    assert np.isfinite(
                        probabilities
                    ).all()

                    assert np.allclose(
                        probabilities.sum(axis=1),
                        1.0,
                    )

                    predicted = [
                        LABELS[index]
                        for index in probabilities.argmax(axis=1)
                    ]

                    metrics, per_class, matrix = (
                        evaluate_predictions(
                            y_val,
                            predicted,
                        )
                    )

                    run_dir = args.output / name

                    run_dir.mkdir(exist_ok=True)

                    joblib.dump({
                        "classifier": model,
                        "representation": representation,
                        "feature_names": feature_names,
                        "document_feature_extractor": feature_step,
                        "sentence_model_configuration":
                            configuration,
                        "class_order": LABELS,
                        "max_length": MAX_LENGTH,
                    }, run_dir / "classifier.joblib")

                    report = {
                        "experiment": name,
                        "configuration": configuration,
                        "representation": representation,
                        "algorithm": algorithm,
                        "balancing": balancing,
                        "training_records": len(training),
                        "validation_records": len(validation),
                        "feature_count": len(feature_names),
                        "feature_names": feature_names,
                        "metrics": metrics,
                        "per_class": per_class,
                        "confusion_matrix": matrix,
                        "sentence_model_report": source_report,
                        "partition_run_id":
                            document_manifest["partition_run_id"],
                        "test_evaluated": False,
                        "training_seconds": elapsed,
                        "shared_feature_extraction_seconds":
                            extraction_seconds,
                        "peak_allocated_gpu_mib":
                            peak_memory,
                    }

                    write_json(
                        run_dir / "report.json",
                        report,
                    )

                    predictions = pd.DataFrame({
                        "record_id": [
                            row["record_id"]
                            for row in validation
                        ],
                        "family_id": [
                            row["family_id"]
                            for row in validation
                        ],
                        "actual": y_val,
                        "predicted": predicted,
                    })

                    for index, label in enumerate(LABELS):

                        predictions[f"prob_{label}"] = (
                            probabilities[:, index]
                        )

                    predictions.to_csv(
                        run_dir / "predictions.csv",
                        index=False,
                    )

                    results.append({
                        "experiment": name,
                        "representation": representation,
                        **metrics,
                        "training_seconds": elapsed,
                    })

                    print(
                        name,
                        "| Macro F1:",
                        round(metrics["macro_f1"], 4),
                        "| Ordinal MAE:",
                        round(metrics["ordinal_mae"], 4),
                        flush=True,
                    )

                    pd.DataFrame(results).to_csv(
                        args.output / "m5c_summary.csv",
                        index=False,
                    )

    summary = pd.DataFrame(results).sort_values(
        "macro_f1",
        ascending=False,
    )

    summary.to_csv(
        args.output / "m5c_summary.csv",
        index=False,
    )

    print("\nM5c DOCUMENT CLASSIFICATION RESULTS")
    print("=" * 70)

    print(summary[[
        "experiment",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "ordinal_mae",
        "within_one_level",
        "quadratic_weighted_kappa",
    ]].to_string(index=False))

    print("\nM5c training complete.")
    print("Reserved test set not evaluated.")
    print("Results:", args.output)


if __name__ == "__main__":
    main()
