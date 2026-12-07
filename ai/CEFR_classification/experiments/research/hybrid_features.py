"""Family-controlled sentence aggregation for article classification."""

from collections import defaultdict

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from research.datasets.schema import CANONICAL_LABELS
from research.document_features import (
    DOCUMENT_FEATURES,
    extract_document_features,
    split_document,
)
from research.linguistic_features import build_feature_model


HYBRID_VERSION = "1.0.0"

LABELS = list(CANONICAL_LABELS)

AGGREGATE_FEATURES = tuple(
    f"sentence_mean_probability_{label}"
    for label in LABELS
) + (
    "sentence_expected_level_mean",
    "sentence_expected_level_std",
    "sentence_expected_level_median",
    "sentence_expected_level_p90",
    "sentence_expected_level_max",
    "sentence_high_difficulty_ratio",
    "sentence_mean_confidence",
    "sentence_longest_high_difficulty_run",
)


def aggregate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != len(LABELS)
        or len(probabilities) == 0
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(
            probabilities.sum(axis=1), 1.0
        )
    ):
        raise ValueError("Invalid sentence probabilities.")

    expected = probabilities @ np.arange(
        len(LABELS), dtype=float
    )

    difficult = expected >= 3.0

    longest = 0
    current = 0

    for value in difficult:

        current = current + 1 if value else 0
        longest = max(longest, current)

    result = {
        f"sentence_mean_probability_{label}":
            float(probabilities[:, index].mean())
        for index, label in enumerate(LABELS)
    }

    result.update({
        "sentence_expected_level_mean":
            float(expected.mean()),
        "sentence_expected_level_std":
            float(expected.std()),
        "sentence_expected_level_median":
            float(np.median(expected)),
        "sentence_expected_level_p90":
            float(np.percentile(expected, 90)),
        "sentence_expected_level_max":
            float(expected.max()),
        "sentence_high_difficulty_ratio":
            float(difficult.mean()),
        "sentence_mean_confidence":
            float(probabilities.max(axis=1).mean()),
        "sentence_longest_high_difficulty_run":
            longest,
    })

    return result


def feature_names(mode):

    if mode == "sentence":
        return AGGREGATE_FEATURES

    if mode == "hybrid":
        return DOCUMENT_FEATURES + AGGREGATE_FEATURES

    raise ValueError("Unknown hybrid feature mode.")


class HybridFeatures(TransformerMixin, BaseEstimator):

    def __init__(self, sentence_model, mode="hybrid"):

        self.sentence_model = sentence_model
        self.mode = mode

    def get_feature_names_out(self, input_features=None):

        return np.array(
            feature_names(self.mode), dtype=object
        )

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        if list(self.sentence_model.classes_) != LABELS:
            raise RuntimeError("Sentence class order mismatch.")

        names = self.get_feature_names_out()
        rows = []

        for text in X:

            sentences = split_document(text)

            probabilities = self.sentence_model.predict_proba(
                sentences
            )

            features = aggregate_probabilities(
                probabilities
            )

            if self.mode == "hybrid":

                features.update(
                    extract_document_features(text)
                )

            rows.append([
                features[name] for name in names
            ])

        matrix = np.asarray(
            rows, dtype=float
        ).reshape(-1, len(names))

        if not np.isfinite(matrix).all():
            raise RuntimeError("Non-finite hybrid features.")

        return matrix


def family_exclusion_plan(
    documents, sentences, families
):

    sentence_families = {
        families[record.record_id]
        for record in sentences
    }

    groups = defaultdict(list)

    for index, document in enumerate(documents):

        family = families[document.record_id]

        excluded = (
            family if family in sentence_families
            else None
        )

        groups[excluded].append(index)

    return dict(groups)


def train_sentence_model(records):

    if set(
        record.cefr_level for record in records
    ) != set(LABELS):
        raise RuntimeError(
            "Incomplete sentence class coverage."
        )

    model = build_feature_model(
        "linguistic",
        class_weight=None,
    )

    model.fit(
        [record.text for record in records],
        [record.cefr_level for record in records],
    )

    return model


def fit_hybrid_model(
    document_model,
    documents,
    sentences,
    families,
    mode,
):

    sentences = sorted(
        sentences,
        key=lambda record: record.record_id,
    )

    if len({
        record.record_id for record in sentences
    }) != len(sentences):
        raise RuntimeError("Duplicate training sentence.")

    plan = family_exclusion_plan(
        documents, sentences, families
    )

    full_model = train_sentence_model(sentences)

    names = feature_names(mode)

    matrix = np.empty(
        (len(documents), len(names)),
        dtype=float,
    )

    assigned = set()
    exclusions = []

    for excluded_family, indices in plan.items():

        if excluded_family is None:

            sentence_model = full_model

        else:

            eligible = [
                record for record in sentences
                if families[record.record_id]
                != excluded_family
            ]

            if len(eligible) == len(sentences):
                raise RuntimeError(
                    "Expected sentence exclusion missing."
                )

            sentence_model = train_sentence_model(
                eligible
            )

            exclusions.append({
                "excluded_family": excluded_family,
                "training_documents": len(indices),
                "sentence_records_excluded":
                    len(sentences) - len(eligible),
                "sentence_records_used": len(eligible),
                "excluded_record_ids": [
                    record.record_id for record in sentences
                    if families[record.record_id]
                    == excluded_family
                ],
            })

        transformer = HybridFeatures(
            sentence_model, mode
        )

        matrix[indices] = transformer.transform([
            documents[index].text
            for index in indices
        ])

        if assigned.intersection(indices):
            raise RuntimeError("Repeated document assignment.")

        assigned.update(indices)

    if assigned != set(range(len(documents))):
        raise RuntimeError("Incomplete document feature matrix.")

    head = Pipeline(document_model.steps[1:])

    head.fit(
        matrix,
        [record.cefr_level for record in documents],
    )

    model = Pipeline([
        ("features", HybridFeatures(full_model, mode)),
        *head.steps,
    ])

    audit = {
        "hybrid_version": HYBRID_VERSION,
        "mode": mode,
        "sentence_training_records": len(sentences),
        "document_training_records": len(documents),
        "sentence_model_fits": 1 + len(exclusions),
        "family_excluded_models": len(exclusions),
        "family_excluded_documents": sum(
            row["training_documents"]
            for row in exclusions
        ),
        "exclusions": exclusions,
        "sentence_training_manifest": [
            {
                "record_id": record.record_id,
                "family_id": families[record.record_id],
            }
            for record in sentences
        ],
    }

    return model, audit
