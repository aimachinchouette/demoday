"""Deterministic whole-document difficulty features."""

import re
import unicodedata

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from research.linguistic_features import (
    WORD_PATTERN,
    LINGUISTIC_FEATURES,
    extract_sentence_features,
)


DOCUMENT_FEATURE_VERSION = "1.0.0"

SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+|\n\s*\n"
)

DOCUMENT_FEATURES = LINGUISTIC_FEATURES + (
    "sentence_count",
    "mean_sentence_words",
    "sentence_length_std",
    "maximum_sentence_words",
    "p90_sentence_words",
    "long_sentence_ratio",
)


def split_document(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Invalid document.")

    text = unicodedata.normalize("NFC", text)

    sentences = [
        part.strip()
        for part in SENTENCE_BOUNDARY.split(text)
        if WORD_PATTERN.search(part)
    ]

    if not sentences:
        raise ValueError("Document contains no words.")

    return sentences


def extract_document_features(text):

    sentences = split_document(text)

    features = extract_sentence_features(text)

    sentence_lengths = np.array([
        len(WORD_PATTERN.findall(sentence))
        for sentence in sentences
    ], dtype=float)

    sentence_count = len(sentences)
    mean_words = features["word_count"] / sentence_count
    mean_syllables = features["syllables_per_word"]

    features["flesch_reading_ease"] = (
        206.835
        - 1.015 * mean_words
        - 84.6 * mean_syllables
    )

    features["flesch_kincaid_grade"] = (
        0.39 * mean_words
        + 11.8 * mean_syllables
        - 15.59
    )

    features.update({
        "sentence_count": sentence_count,
        "mean_sentence_words": mean_words,
        "sentence_length_std": float(sentence_lengths.std()),
        "maximum_sentence_words": float(sentence_lengths.max()),
        "p90_sentence_words": float(
            np.percentile(sentence_lengths, 90)
        ),
        "long_sentence_ratio": float(
            np.mean(sentence_lengths >= 20)
        ),
    })

    return features


class DocumentFeatures(TransformerMixin, BaseEstimator):

    def get_feature_names_out(self, input_features=None):

        return np.array(DOCUMENT_FEATURES, dtype=object)

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        rows = []

        for text in X:

            features = extract_document_features(text)

            rows.append([
                features[name]
                for name in DOCUMENT_FEATURES
            ])

        matrix = np.asarray(
            rows, dtype=float
        ).reshape(-1, len(DOCUMENT_FEATURES))

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite document features.")

        return matrix


def build_document_model(algorithm, class_weight=None):

    if algorithm == "mlp":

        from research.neural_classifier import (
            TorchMLPClassifier,
        )

        return Pipeline([
            ("features", DocumentFeatures()),
            ("scaler", StandardScaler()),
            ("classifier", TorchMLPClassifier(
                class_weight=class_weight,
            )),
        ])

    if algorithm == "logistic":

        return Pipeline([
            ("features", DocumentFeatures()),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                class_weight=class_weight,
                random_state=42,
            )),
        ])

    if algorithm == "histgb":

        return Pipeline([
            ("features", DocumentFeatures()),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.1,
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=1.0,
                early_stopping=False,
                class_weight=class_weight,
                random_state=42,
            )),
        ])

    raise ValueError("Unknown document classifier.")
