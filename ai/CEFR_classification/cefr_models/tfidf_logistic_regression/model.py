from pathlib import Path

import joblib
from labels import LABELS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..base import BaseModel


class TfidfLogisticRegression(BaseModel):
    """Classifieur CEFR utilisant TF-IDF + une régression logistique."""

    def __init__(
        self,
        max_iter: int = 1000,
        C: float = 1.0,
        ngram_range: tuple[int, int] | list[int] = (1, 1),
    ):
        # YAML represents tuples as lists; sklearn expects a tuple here.
        ngram_range = tuple(ngram_range)
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=ngram_range)),
                ("classifier", LogisticRegression(max_iter=max_iter, C=C)),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.pipeline.fit(texts, labels)

    def predict(self, texts: list[str]) -> list[str]:
        predictions = self.pipeline.predict(texts)
        return predictions.tolist()

    def save(self, output_dir: Path) -> None:
        """Sauvegarde le pipeline entraîné dans le répertoire indiqué."""
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, output_dir / "model.joblib")

    @classmethod
    def load(cls, model_dir: Path) -> "TfidfLogisticRegression":
        """Recharge le pipeline TF-IDF sauvegardé."""
        model = cls()
        model.pipeline = joblib.load(model_dir / "model.joblib")
        return model

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        """Retourne les probabilités dans l'ordre canonique des labels CEFR."""
        probabilities = self.pipeline.predict_proba(texts)
        model_classes = self.pipeline.named_steps["classifier"].classes_
        class_indices = {label: index for index, label in enumerate(model_classes)}

        return [
            [
                float(row[class_indices[label]]) if label in class_indices else 0.0
                for label in LABELS
            ]
            for row in probabilities
        ]
