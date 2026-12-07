"""Deterministic English sentence difficulty features."""

import re
import unicodedata

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_VERSION = "1.0.0"

WORD_PATTERN = re.compile(
    r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*"
)

VOWEL_PATTERN = re.compile(r"[aeiouy]+")

CONNECTIVES = frozenset(
    "and or but so yet however therefore moreover "
    "furthermore nevertheless consequently thus".split()
)

SUBORDINATORS = frozenset(
    "although because since unless whereas while "
    "whenever wherever whether if though until".split()
)

PRONOUNS = frozenset(
    "i you he she it we they me him her us them "
    "my your his its our their".split()
)

MODALS = frozenset(
    "can could may might must shall should will would".split()
)

SUFFIXES = (
    "tion", "sion", "ment", "ness",
    "ity", "ism", "able", "ible",
)

READABILITY_FEATURES = (
    "word_count",
    "mean_word_length",
    "syllables_per_word",
    "polysyllabic_word_ratio",
    "flesch_reading_ease",
    "flesch_kincaid_grade",
)

LINGUISTIC_FEATURES = READABILITY_FEATURES + (
    "character_count",
    "word_length_std",
    "maximum_word_length",
    "long_word_ratio",
    "unique_word_count",
    "type_token_ratio",
    "hapax_ratio",
    "connective_ratio",
    "subordinator_ratio",
    "pronoun_ratio",
    "modal_ratio",
    "suffix_ratio",
    "comma_count",
    "semicolon_count",
    "colon_count",
    "parenthesis_count",
    "quotation_count",
    "question_mark_count",
    "exclamation_mark_count",
    "digit_ratio",
)


def estimate_syllables(word):

    word = word.lower()

    count = len(VOWEL_PATTERN.findall(word))

    if word.endswith("e") and not word.endswith("le"):
        count -= 1

    return max(1, count)


def extract_sentence_features(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Invalid sentence text.")

    text = unicodedata.normalize("NFC", text)

    words = WORD_PATTERN.findall(text.lower())

    if not words:
        raise ValueError("Sentence contains no words.")

    n = len(words)

    lengths = np.array([
        len(word) for word in words
    ], dtype=float)

    syllables = np.array([
        estimate_syllables(word) for word in words
    ], dtype=float)

    unique = set(words)

    counts = {
        word: 0 for word in unique
    }

    for word in words:
        counts[word] += 1

    mean_syllables = float(syllables.mean())

    # Each input is treated as one sentence.
    flesch = 206.835 - 1.015 * n - 84.6 * mean_syllables

    grade = 0.39 * n + 11.8 * mean_syllables - 15.59

    return {
        "word_count": n,
        "mean_word_length": float(lengths.mean()),
        "syllables_per_word": mean_syllables,
        "polysyllabic_word_ratio":
            float(np.mean(syllables >= 3)),
        "flesch_reading_ease": flesch,
        "flesch_kincaid_grade": grade,
        "character_count": len(text),
        "word_length_std": float(lengths.std()),
        "maximum_word_length": float(lengths.max()),
        "long_word_ratio": float(np.mean(lengths >= 7)),
        "unique_word_count": len(unique),
        "type_token_ratio": len(unique) / n,
        "hapax_ratio":
            sum(value == 1 for value in counts.values()) / n,
        "connective_ratio":
            sum(word in CONNECTIVES for word in words) / n,
        "subordinator_ratio":
            sum(word in SUBORDINATORS for word in words) / n,
        "pronoun_ratio":
            sum(word in PRONOUNS for word in words) / n,
        "modal_ratio":
            sum(word in MODALS for word in words) / n,
        "suffix_ratio":
            sum(word.endswith(SUFFIXES) for word in words) / n,
        "comma_count": text.count(","),
        "semicolon_count": text.count(";"),
        "colon_count": text.count(":"),
        "parenthesis_count": text.count("(") + text.count(")"),
        "quotation_count":
            sum(text.count(char) for char in '"\u201c\u201d'),
        "question_mark_count": text.count("?"),
        "exclamation_mark_count": text.count("!"),
        "digit_ratio":
            sum(char.isdigit() for char in text) / len(text),
    }


class SentenceFeatures(TransformerMixin, BaseEstimator):

    def __init__(self, feature_set="linguistic"):
        self.feature_set = feature_set

    def get_feature_names_out(self, input_features=None):

        if self.feature_set == "readability":
            names = READABILITY_FEATURES

        elif self.feature_set == "linguistic":
            names = LINGUISTIC_FEATURES

        else:
            raise ValueError("Unknown feature set.")

        return np.array(names, dtype=object)

    def fit(self, X, y=None):

        self.get_feature_names_out()

        return self

    def transform(self, X):

        names = self.get_feature_names_out()
        rows = []

        for text in X:

            features = extract_sentence_features(text)

            rows.append([
                features[name] for name in names
            ])

        matrix = np.asarray(
            rows, dtype=float
        ).reshape(-1, len(names))

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite linguistic features.")

        return matrix


def build_feature_model(representation, class_weight=None):

    if representation == "readability":

        return Pipeline([
            ("features", SentenceFeatures("readability")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ])

    if representation == "neural":

        from research.neural_classifier import (
            TorchMLPClassifier,
        )

        return Pipeline([
            ("features", SentenceFeatures("linguistic")),
            ("scaler", StandardScaler()),
            ("classifier", TorchMLPClassifier(
                class_weight=class_weight,
            )),
        ])

    if representation == "linguistic":

        return Pipeline([
            ("features", SentenceFeatures("linguistic")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.1,
                    max_iter=100,
                    max_leaf_nodes=15,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    early_stopping=False,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ])

    raise ValueError("Unknown representation.")
