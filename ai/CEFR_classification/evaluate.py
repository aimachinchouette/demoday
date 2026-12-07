import argparse
import os
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
import yaml
from codecarbon import EmissionsTracker
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, precision_score

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np

from labels import LABELS
from cefr_models.base import BaseModel
from cefr_models.factory import create_model as create_model_from_config

PROJECT_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path) -> dict:
    """Charge la configuration YAML d'évaluation."""
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_test_dataset(evaluation_config: dict) -> pd.DataFrame:
    """Charge le CSV de test indiqué dans la configuration."""
    test_path = PROJECT_DIR / evaluation_config["datasets"]["test"]
    return pd.read_csv(test_path)


def load_evaluation_model(evaluation_config: dict):
    """Charge un modèle du Registry, ou le crée pour une évaluation directe."""
    model_config = evaluation_config["model"]
    if "registry_name" in model_config:
        model_uri = (
            f"models:/{model_config['registry_name']}/{model_config['version']}"
        )
        return mlflow.pyfunc.load_model(model_uri)

    return create_model_from_config(
        model_config["name"],
        model_config["config"],
    )


def predict_with_carbon(
    model,
    test_df: pd.DataFrame,
) -> tuple[list[str], float]:
    """Prédit les niveaux et mesure les émissions de l'inférence."""
    tracker = EmissionsTracker(
        project_name="cefr-classification-evaluation",
        tracking_mode="process",
        output_methods=[],
    )

    tracker.start()
    try:
        if isinstance(model, BaseModel):
            predictions = model.predict(test_df["text"].astype(str).tolist())
        else:
            output = model.predict(test_df[["text"]])
            predictions = output["cefr_level"].tolist()
    finally:
        emissions_kg = tracker.stop()

    return predictions, emissions_kg


def get_evaluation_metrics(
    true_labels: list[str],
    predictions: list[str],
) -> tuple[dict[str, float], list[list[int]]]:
    """Calcule les métriques de classification."""
    metrics = {
        "test_accuracy": accuracy_score(true_labels, predictions),
        "test_f1_macro": f1_score(
            true_labels,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),
        "test_recall": recall_score(
            true_labels,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),

        "precision_score": precision_score(
            true_labels,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        ),
    }

    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=LABELS,
    )

    return metrics, matrix.tolist()


def log_evaluation_results(
    evaluation_config: dict,
    config_path: Path,
    metrics: dict[str, float],
    matrix: list[list[int]],
    emissions_kg: float,
) -> None:
    """Enregistre les résultats et la configuration dans le run MLflow."""
    model_config = evaluation_config["model"]
    params = {"test_dataset": evaluation_config["datasets"]["test"]}
    if "registry_name" in model_config:
        params.update(
            {
                "registry_model_name": model_config["registry_name"],
                "registry_model_version": str(model_config["version"]),
            }
        )
    else:
        params["model_name"] = model_config["name"]
        params.update(
            {
                f"model_config_{key}": value
                for key, value in model_config["config"].items()
            }
        )
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.log_metric("test_emissions_kg", emissions_kg)
    mlflow.log_dict(
        {
            "labels": LABELS,
            "matrix": matrix,
        },
        "confusion_matrix.json",
    )

    log_confusion_matrix(matrix)

    mlflow.log_artifact(
        str(config_path),
        artifact_path="configuration",
    )

def run_evaluation(
    evaluation_config: dict,
    config_path: Path,
) -> None:
    """Charge le modèle, l'évalue et journalise un run MLflow."""
    model_config = evaluation_config["model"]
    if "registry_name" in model_config:
        model_identifier = (
            f"{model_config['registry_name']}-v{model_config['version']}"
        )
    else:
        model_identifier = (
            f"{model_config['name']}-{model_config['config'].get('model_name', '')}"
        ).rstrip("-")
    run_name = f"evaluate-{model_identifier}"

    with mlflow.start_run(run_name=run_name):
        test_df = load_test_dataset(evaluation_config)
        model = load_evaluation_model(evaluation_config)
        predictions, emissions_kg = predict_with_carbon(model, test_df)
        metrics, matrix = get_evaluation_metrics(
            test_df["cefr_level"].tolist(),
            predictions,
        )

        log_evaluation_results(
            evaluation_config,
            config_path,
            metrics,
            matrix,
            emissions_kg,
        )

        print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
        print(f"Test F1 macro: {metrics['test_f1_macro']:.4f}")
        print(f"Evaluation emissions: {emissions_kg:.8f} kg CO2e")

def log_confusion_matrix(matrix: list[list[int]]) -> None:
    """Génère et enregistre la matrice de confusion dans MLflow."""

    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("Matrice de confusion - Classification CECRL")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")

    fig.tight_layout()

    mlflow.log_figure(fig, "confusion_matrix.png")

    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args()

    config_path = args.config_path.resolve()
    evaluation_config = load_config(config_path)

    load_dotenv(PROJECT_DIR.parent / ".env")
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("CEFR_classification")

    run_evaluation(evaluation_config, config_path)

if __name__ == "__main__":
    main()
