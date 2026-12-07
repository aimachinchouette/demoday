import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc
import pandas as pd
import yaml
from codecarbon import EmissionsTracker
from dotenv import load_dotenv
from labels import LABELS
from mlflow.models import infer_signature
from cefr_models.factory import create_model as create_model_from_config
from cefr_models.mlflow_pyfunc import CEFRPyFuncModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, precision_score

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path) -> dict:
    """Charge la configuration YAML."""
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_datasets(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les CSV train et validation indiqués dans la configuration."""
    train_path = PROJECT_DIR / config["datasets"]["train"]
    validation_path = PROJECT_DIR / config["datasets"]["validation"]

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    return train_df, validation_df


def create_model(config: dict):
    """Crée le modèle choisi dans la configuration."""
    return create_model_from_config(
        config["model"]["name"],
        config["model"]["config"],
    )


def train_model(model, train_df: pd.DataFrame) -> None:
    """Entraîne le modèle sur le dataset train."""
    model.fit(
        train_df["text"].tolist(),
        train_df["cefr_level"].tolist(),
    )


def train_model_with_carbon(
    model,
    train_df: pd.DataFrame,
) -> float:
    """Mesure les émissions CodeCarbon pendant l'entraînement."""
    tracker = EmissionsTracker(
        project_name="cefr-classification-training",
        tracking_mode="process",
        output_methods=[],
    )

    tracker.start()
    try:
        train_model(model, train_df)
    finally:
        emissions_kg = tracker.stop()

    return emissions_kg


def get_validation_metrics(
    model,
    validation_df: pd.DataFrame,
) -> tuple[dict[str, float], list[list[int]]]:
    """Calcule les métriques et la matrice de confusion sur validation."""
    texts = validation_df["text"].tolist()
    true_labels = validation_df["cefr_level"].tolist()
    predictions = model.predict(texts)

    metrics = {
        "validation_accuracy": accuracy_score(true_labels, predictions),
        "validation_f1_macro": f1_score(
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


def log_model_to_mlflow(
    model,
    model_name: str,
    registry_config: dict,
) -> None:
    """Journalise le modèle PyFunc et l'enregistre si demandé."""
    registered_model_name = None

    if registry_config.get("register", False):
        registered_model_name = registry_config["model_name"]

    input_example = pd.DataFrame(
        {"text": ["This is an example text for CEFR classification."]}
    )
    texts = input_example["text"].tolist()

    output_example = {"cefr_level": model.predict(texts)}
    probabilities = model.predict_proba(texts)

    for index, label in enumerate(LABELS):
        output_example[f"probability_{label}"] = [
            row[index] for row in probabilities
        ]

    output_example = pd.DataFrame(output_example)
    signature = infer_signature(input_example, output_example)

    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        model_dir = temporary_path / "model_files"
        model.save(model_dir)
        code_paths = _stage_mlflow_code(temporary_path / "model_code")

        mlflow.pyfunc.log_model(
            name="model",
            python_model=CEFRPyFuncModel(model_name),
            artifacts={"model_dir": str(model_dir)},
            code_paths=code_paths,
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )


def _stage_mlflow_code(destination: Path) -> list[str]:
    """Stage Python sources and adjacent YAML configs/results for MLflow."""
    source_package = PROJECT_DIR / "cefr_models"
    staged_package = destination / "cefr_models"
    included_suffixes = {".py", ".yaml", ".yml"}
    for source_file in source_package.rglob("*"):
        if not source_file.is_file() or source_file.suffix not in included_suffixes:
            continue
        relative_path = source_file.relative_to(source_package)
        staged_file = staged_package / relative_path
        staged_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, staged_file)

    staged_labels = destination / "labels.py"
    shutil.copy2(PROJECT_DIR / "labels.py", staged_labels)
    return [str(staged_package), str(staged_labels)]


def log_carbon_metrics(emissions_kg: float) -> None:
    """Enregistre les émissions carbone dans le run MLflow actif."""
    mlflow.log_metric("training_emissions_kg", emissions_kg)


def log_validation_metrics(
    metrics: dict[str, float],
    confusion_matrix_values: list[list[int]],
) -> None:
    """Enregistre les métriques et la matrice dans le run MLflow."""
    mlflow.log_metrics(metrics)
    mlflow.log_dict(
        {
            "labels": LABELS,
            "matrix": confusion_matrix_values,
        },
        "confusion_matrix.json",
    )
    log_confusion_matrix(confusion_matrix_values)


def log_training_config(config_path: Path) -> None:
    """Ajoute le fichier de configuration au run MLflow."""
    mlflow.log_artifact(
        str(config_path),
        artifact_path="configuration",
    )


def log_cross_validation_artifacts(training_config: dict) -> None:
    """Ajoute au run de training les fichiers CV explicitement configurés."""
    cross_validation = training_config.get("cross_validation")
    if cross_validation is None:
        return
    if not isinstance(cross_validation, dict):
        raise ValueError("cross_validation doit être un objet YAML.")

    for key in ("grid_search_config", "result_file"):
        configured_path = cross_validation.get(key)
        if not configured_path:
            raise ValueError(f"cross_validation.{key} doit être renseigné.")

        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_DIR / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Artefact de cross-validation introuvable : {path}"
            )
        mlflow.log_artifact(str(path), artifact_path="cross_validation")


def run_training(training_config: dict, config_path: Path) -> None:
    """Exécute et journalise un entraînement dans MLflow."""
    model_name = training_config["model"]["name"]
    registry_config = training_config.get("registry", {})
    register_model = registry_config.get("register", False)

    with mlflow.start_run(run_name=f"training-{model_name}"):
        mlflow.log_param("model_name", model_name)
        model_params = training_config["model"]["config"].copy()
        # `model_name` already identifies the classifier above. For MiniLM,
        # the same config key identifies the pretrained encoder instead.
        if "model_name" in model_params:
            model_params["config_model_name"] = model_params.pop("model_name")
        mlflow.log_params(model_params)
        mlflow.log_param("registry_register", register_model)
        if register_model:
            mlflow.log_param(
                "registry_model_name",
                registry_config["model_name"],
            )
        mlflow.log_param("train_dataset", training_config["datasets"]["train"])
        mlflow.log_param(
            "validation_dataset",
            training_config["datasets"]["validation"],
        )
        log_training_config(config_path)
        log_cross_validation_artifacts(training_config)

        train_df, validation_df = load_datasets(training_config)
        model = create_model(training_config)

        emissions_kg = train_model_with_carbon(model, train_df)
        log_carbon_metrics(emissions_kg)

        metrics, matrix = get_validation_metrics(model, validation_df)
        log_validation_metrics(metrics, matrix)
        log_model_to_mlflow(
            model,
            model_name,
            registry_config,
        )

        print(f"Validation accuracy: {metrics['validation_accuracy']:.4f}")
        print(f"Validation F1 macro: {metrics['validation_f1_macro']:.4f}")
        print(f"Training emissions: {emissions_kg:.8f} kg CO2e")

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args()

    load_dotenv(PROJECT_DIR.parent / ".env")

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("CEFR_classification")

    training_config = load_config(args.config_path)
    run_training(training_config, args.config_path)


if __name__ == "__main__":
    main()
