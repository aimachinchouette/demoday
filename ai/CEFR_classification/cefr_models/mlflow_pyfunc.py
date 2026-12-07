from pathlib import Path
from typing import Any

import mlflow.pyfunc
import pandas as pd

from labels import LABELS
from .factory import load_model


class CEFRPyFuncModel(mlflow.pyfunc.PythonModel):
    """Expose un modèle CEFR avec un format d'entrée et de sortie commun."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None

    def load_context(
        self,
        context: mlflow.pyfunc.PythonModelContext,
    ) -> None:
        """Recharge le modèle depuis les artefacts MLflow."""
        model_dir = Path(context.artifacts["model_dir"])
        self.model = load_model(self.model_name, model_dir)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Convertit les textes en prédictions et probabilités tabulaires."""
        texts = model_input["text"].astype(str).tolist()

        predictions = self.model.predict(texts)
        probabilities = self.model.predict_proba(texts)

        output = {"cefr_level": predictions}

        for index, label in enumerate(LABELS):
            output[f"probability_{label}"] = [
                row[index] for row in probabilities
            ]

        return pd.DataFrame(output)
