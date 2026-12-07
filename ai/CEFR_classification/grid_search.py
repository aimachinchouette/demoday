"""Tune TF-IDF classifier hyperparameters with stratified cross-validation."""

import argparse
from collections import Counter
import os
from pathlib import Path

import pandas as pd
import yaml
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)

from cefr_models.factory import create_model

PROJECT_DIR = Path(__file__).resolve().parent


class MiniLMGridSearchEstimator(ClassifierMixin, BaseEstimator):
    """Scikit-learn adapter for the project's custom MiniLM classifier."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 8,
        max_length: int = 256,
        epochs: int = 1,
        learning_rate: float = 2e-5,
        seed: int = 42,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, texts, labels):
        model_config = {
            "model_name": self.model_name,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
        }
        self.model_ = create_model("minilm_torch", model_config)
        self.model_.fit(list(texts), list(labels))
        self.classes_ = np.unique(labels)
        return self

    def predict(self, texts):
        if not hasattr(self, "model_"):
            raise RuntimeError("L'estimateur MiniLM doit être entraîné avant predict.")
        return np.asarray(self.model_.predict(list(texts)))


def load_config(config_path: Path) -> dict:
    """Load the grid-search YAML configuration."""
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Le fichier de configuration doit contenir un objet YAML.")
    return config


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path.resolve()


def _load_training_data(config: dict) -> tuple[list[str], list[str], Path]:
    dataset_path = config.get("datasets", {}).get("train")
    if not dataset_path:
        raise ValueError("La configuration doit préciser datasets.train.")

    path = _resolve_project_path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset d'entraînement introuvable : {path}")

    dataframe = pd.read_csv(path)
    required_columns = {"text", "cefr_level"}
    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Colonnes manquantes dans le dataset : "
            + ", ".join(sorted(missing_columns))
        )
    if dataframe[["text", "cefr_level"]].isna().any().any():
        raise ValueError("Le dataset contient des textes ou labels manquants.")

    return (
        dataframe["text"].astype(str).tolist(),
        dataframe["cefr_level"].astype(str).tolist(),
        path,
    )


def _normalize_param_grid(param_grid: dict | list[dict]) -> dict | list[dict]:
    """Convert YAML lists to tuples for sklearn parameters that require tuples."""
    grids = [param_grid] if isinstance(param_grid, dict) else param_grid
    normalized_grids = []
    for grid in grids:
        normalized = dict(grid)
        for parameter, values in grid.items():
            if parameter.endswith("ngram_range"):
                normalized[parameter] = [
                    tuple(value) if isinstance(value, list) else value
                    for value in values
                ]
        normalized_grids.append(normalized)
    return normalized_grids[0] if isinstance(param_grid, dict) else normalized_grids


def _yaml_compatible(value):
    if isinstance(value, tuple):
        return [_yaml_compatible(item) for item in value]
    if isinstance(value, list):
        return [_yaml_compatible(item) for item in value]
    if isinstance(value, dict):
        return {key: _yaml_compatible(item) for key, item in value.items()}
    if hasattr(value, "item"):
        return value.item()
    return value


def _limit_training_data(
    texts: list[str],
    labels: list[str],
    max_samples: int | None,
    n_splits: int,
    random_state: int | None,
) -> tuple[list[str], list[str]]:
    if max_samples is None:
        return texts, labels
    if isinstance(max_samples, bool) or not isinstance(max_samples, int):
        raise ValueError("cross_validation.max_samples doit être un entier.")
    if max_samples > len(texts):
        raise ValueError(
            f"cross_validation.max_samples ({max_samples}) dépasse "
            f"la taille du dataset ({len(texts)})."
        )
    if max_samples == len(texts):
        return texts, labels
    if max_samples < n_splits * len(set(labels)):
        raise ValueError(
            "cross_validation.max_samples est trop petit pour conserver "
            "au moins un exemple par classe et par fold."
        )

    sampled_texts, _, sampled_labels, _ = train_test_split(
        texts,
        labels,
        train_size=max_samples,
        random_state=random_state,
        stratify=labels,
    )
    return list(sampled_texts), list(sampled_labels)


def _save_best_params(
    output_path: Path,
    config_path: Path | None,
    dataset_path: Path,
    model_name: str,
    n_splits: int,
    scoring: str,
    sample_count: int,
    best_params: dict,
    mean_score: float,
    std_score: float,
) -> None:
    protected_paths = {dataset_path.resolve()}
    if config_path is not None:
        protected_paths.add(config_path.resolve())
    if output_path.resolve() in protected_paths:
        raise ValueError("Le fichier de sortie ne peut pas écraser la configuration ou le dataset.")

    result = {
        "model": model_name,
        "dataset": Path(
            os.path.relpath(dataset_path.resolve(), PROJECT_DIR.resolve())
        ).as_posix(),
        "cross_validation": {
            "n_splits": n_splits,
            "scoring": scoring,
            "sample_count": sample_count,
        },
        "best_score": {
            "mean": mean_score,
            "std": std_score,
        },
        "best_params": _yaml_compatible(best_params),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(result, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Meilleurs paramètres enregistrés dans : {output_path}")


def run_grid_search(config: dict, config_path: Path | None = None):
    """Run GridSearchCV and return the fitted search object (without refitting)."""
    model_config = config.get("model", {})
    if not isinstance(model_config, dict):
        raise ValueError("model doit être un objet YAML.")
    model_name = model_config.get("name")
    if model_name not in {"tfidf_logistic_regression", "minilm_torch"}:
        raise ValueError(
            "GridSearchCV est actuellement configuré pour "
            "'tfidf_logistic_regression' et 'minilm_torch'."
        )

    model_params = model_config.get("config", {})
    if not isinstance(model_params, dict):
        raise ValueError("model.config doit être un objet YAML.")

    cv_config = config.get("cross_validation", {})
    if not isinstance(cv_config, dict):
        raise ValueError("cross_validation doit être un objet YAML.")
    default_splits = 3 if model_name == "minilm_torch" else 5
    n_splits = cv_config.get("n_splits", default_splits)
    shuffle = cv_config.get("shuffle", True)
    random_state = cv_config.get("random_state", 42)
    scoring = cv_config.get("scoring", "f1_macro")
    n_jobs = cv_config.get("n_jobs", 1)
    param_grid = config.get("param_grid")
    output_config = config.get("output", {})

    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("cross_validation.n_splits doit être un entier supérieur à 1.")
    if not isinstance(shuffle, bool):
        raise ValueError("cross_validation.shuffle doit être un booléen.")
    if not isinstance(scoring, str) or not scoring:
        raise ValueError("cross_validation.scoring doit être une métrique scikit-learn.")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0:
        raise ValueError("cross_validation.n_jobs doit être un entier non nul.")
    if model_name == "minilm_torch" and n_jobs != 1:
        raise ValueError(
            "Pour MiniLM, cross_validation.n_jobs doit rester à 1 "
            "afin d'éviter les entraînements concurrents en mémoire."
        )
    if not isinstance(param_grid, (dict, list)) or not param_grid:
        raise ValueError("param_grid doit être une grille non vide.")
    if not isinstance(output_config, dict):
        raise ValueError("output doit être un objet YAML.")
    output_file = output_config.get("best_params_file")
    if output_file is not None and not isinstance(output_file, str):
        raise ValueError("output.best_params_file doit être un chemin texte.")
    param_grid = _normalize_param_grid(param_grid)

    max_samples = cv_config.get("max_samples")
    texts, labels, dataset_path = _load_training_data(config)
    texts, labels = _limit_training_data(
        texts,
        labels,
        max_samples=max_samples,
        n_splits=n_splits,
        random_state=random_state,
    )
    class_counts = Counter(labels)
    too_small_classes = {
        label: count for label, count in class_counts.items() if count < n_splits
    }
    if too_small_classes:
        details = ", ".join(
            f"{label}: {count}" for label, count in sorted(too_small_classes.items())
        )
        raise ValueError(
            f"Chaque classe doit contenir au moins {n_splits} exemples "
            f"pour la CV stratifiée ({details})."
        )

    if model_name == "tfidf_logistic_regression":
        # Search the sklearn Pipeline inside the project wrapper.
        estimator = create_model(model_name, model_params).pipeline
    else:
        estimator = MiniLMGridSearchEstimator(**model_params)

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=splitter,
        n_jobs=n_jobs,
        refit=False,
        return_train_score=False,
        error_score="raise",
    )
    n_candidates = len(list(ParameterGrid(param_grid)))
    print(
        f"Recherche : {n_candidates} combinaison(s) × {n_splits} folds "
        f"= {n_candidates * n_splits} fits, sur {len(texts)} exemples."
    )
    search.fit(texts, labels)

    best_index = search.best_index_
    mean_score = search.cv_results_["mean_test_score"][best_index]
    std_score = search.cv_results_["std_test_score"][best_index]
    print(f"Meilleurs paramètres ({n_splits} folds, {scoring}) :")
    for name, value in sorted(search.best_params_.items()):
        print(f"  {name}: {value!r}")
    print(f"Score CV moyen : {mean_score:.4f} ± {std_score:.4f}")
    if output_file:
        _save_best_params(
            output_path=_resolve_project_path(output_file),
            config_path=config_path,
            dataset_path=dataset_path,
            model_name=model_name,
            n_splits=n_splits,
            scoring=scoring,
            sample_count=len(texts),
            best_params=search.best_params_,
            mean_score=float(mean_score),
            std_score=float(std_score),
        )
    return search


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recherche d'hyperparamètres par GridSearchCV."
    )
    parser.add_argument(
        "config_path",
        type=Path,
        help="Chemin du fichier YAML de recherche.",
    )
    args = parser.parse_args()
    config_path = args.config_path.resolve()
    config = load_config(config_path)
    run_grid_search(config, config_path=config_path)


if __name__ == "__main__":
    main()
