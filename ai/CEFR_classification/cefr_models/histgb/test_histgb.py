"""Regression tests for document difficulty modelling."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from .document_features import (
    DOCUMENT_FEATURES,
    DocumentFeatures,
    build_document_model,
    extract_document_features,
    split_document,
)


class DocumentFeatureTests(unittest.TestCase):

    def test_sentence_segmentation(self):

        result = split_document(
            "The cat sleeps. The dog runs!"
        )

        self.assertEqual(len(result), 2)

    def test_document_readability(self):

        result = extract_document_features(
            "The cat sat. The dog ran."
        )

        self.assertEqual(result["sentence_count"], 2)
        self.assertEqual(result["word_count"], 6)
        self.assertEqual(result["mean_sentence_words"], 3)

        self.assertAlmostEqual(
            result["flesch_reading_ease"],
            206.835 - 1.015 * 3 - 84.6,
        )

    def test_sentence_length_distribution(self):

        result = extract_document_features(
            "I run. The dog runs very fast."
        )

        self.assertEqual(result["sentence_count"], 2)
        self.assertEqual(result["maximum_sentence_words"], 5)
        self.assertEqual(result["mean_sentence_words"], 3.5)

        self.assertAlmostEqual(
            result["sentence_length_std"], 1.5
        )

    def test_feature_matrix(self):

        transformer = DocumentFeatures()

        texts = [
            "The cat sleeps.",
            "The dog runs. The cat sleeps.",
        ]

        matrix = transformer.fit_transform(texts)

        self.assertEqual(
            matrix.shape, (2, len(DOCUMENT_FEATURES))
        )

        self.assertEqual(len(DOCUMENT_FEATURES), 32)

        self.assertTrue(np.isfinite(matrix).all())

        np.testing.assert_array_equal(
            matrix, transformer.transform(texts)
        )

    def test_invalid_document(self):

        for value in ("", "123", None):

            with self.assertRaises(ValueError):

                extract_document_features(value)

    def test_training_and_reload(self):

        texts = (
            ["The cat sleeps. The dog runs."] * 30
            + [
                "Although the circumstances were "
                "unfavourable, we nevertheless proceeded. "
                "Consequently, complications emerged."
            ] * 30
        )

        labels = ["A1"] * 30 + ["C1"] * 30

        for algorithm in ("histgb",):

            with self.subTest(algorithm=algorithm):

                model = build_document_model(
                    algorithm, class_weight="balanced"
                )

                model.fit(texts, labels)

                before = model.predict_proba(
                    ["The dog sleeps. The cat runs."]
                )

                self.assertEqual(before.shape, (1, 2))

                with TemporaryDirectory() as directory:

                    path = Path(directory) / "model.joblib"

                    joblib.dump(model, path)

                    restored = joblib.load(path)

                    after = restored.predict_proba(
                        ["The dog sleeps. The cat runs."]
                    )

                    np.testing.assert_allclose(before, after)


class HandoverTests(unittest.TestCase):
    def test_calibration(self):
        from .train import fit_temperature, temperature_scale, validate_probabilities
        p = np.full((6, 6), 0.06)
        np.fill_diagonal(p, 0.70)
        labels = ["A1", "A2", "B1", "B2", "C1", "C2"]
        t = fit_temperature(p, labels)
        calibrated = validate_probabilities(temperature_scale(p, t))
        np.testing.assert_array_equal(p.argmax(axis=1), calibrated.argmax(axis=1))

    def test_catalogue_integrity(self):
        from .prepare_data import LOCK_PATH, CATALOGUE_PATH, decode_json, verify_digest
        lock = decode_json(LOCK_PATH.read_bytes())
        verify_digest(CATALOGUE_PATH, lock["catalogue_sha256"])
        self.assertEqual(lock["grouping_policy"], "F2")

    def test_reserved_partition_not_accessible(self):
        from .prepare_data import load_frozen_partition
        with self.assertRaises(ValueError):
            load_frozen_partition(None, None, "test")
