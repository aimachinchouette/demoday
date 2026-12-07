import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.base import clone, is_classifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grid_search
from grid_search import run_grid_search
from cefr_models.factory import create_model
import train


def test_grid_search_prints_best_parameters_without_refit(tmp_path, capsys):
    dataset = tmp_path / "train.csv"
    best_params_file = tmp_path / "results" / "best_params.yaml"
    pd.DataFrame(
        {
            "text": [
                "basic simple words about cats",
                "easy short sentence about a dog",
                "simple words about a sunny day",
                "basic sentence about a small house",
                "advanced analysis of economic policy",
                "complex discussion of scientific evidence",
                "detailed explanation of social structures",
                "nuanced argument about historical change",
            ],
            "cefr_level": ["A1", "A1", "A1", "A1", "B2", "B2", "B2", "B2"],
        }
    ).to_csv(dataset, index=False)

    search = run_grid_search(
        {
            "model": {
                "name": "tfidf_logistic_regression",
                "config": {"max_iter": 100},
            },
            "datasets": {"train": str(dataset)},
            "cross_validation": {
                "n_splits": 2,
                "shuffle": True,
                "random_state": 42,
                "scoring": "f1_macro",
                "n_jobs": 1,
            },
            "param_grid": {
                "classifier__C": [0.5, 1.0],
                "tfidf__ngram_range": [[1, 1], [1, 2]],
            },
            "output": {"best_params_file": str(best_params_file)},
        }
    )

    output = capsys.readouterr().out
    saved_results = yaml.safe_load(best_params_file.read_text(encoding="utf-8"))
    assert search.refit is False
    assert "Meilleurs paramètres" in output
    assert "classifier__C" in output
    assert "Score CV moyen" in output
    assert "Meilleurs paramètres enregistrés dans" in output
    assert saved_results["model"] == "tfidf_logistic_regression"
    assert not Path(saved_results["dataset"]).is_absolute()
    assert saved_results["best_params"]["tfidf__ngram_range"] in ([1, 1], [1, 2])
    assert "mean" in saved_results["best_score"]


def test_tfidf_factory_applies_best_params_from_training_config():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "training_configurations"
        / "tfidf_baseline.yaml"
    )
    training_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = create_model(
        training_config["model"]["name"],
        training_config["model"]["config"],
    )

    assert model.pipeline.named_steps["classifier"].C == 2.0
    assert model.pipeline.named_steps["tfidf"].ngram_range == (1, 1)


def test_mlflow_code_staging_includes_yaml_but_excludes_other_data(tmp_path):
    staged_package, staged_labels = map(
        Path,
        train._stage_mlflow_code(tmp_path / "staged"),
    )

    assert (staged_package / "__init__.py").is_file()
    assert (
        staged_package / "tfidf_logistic_regression" / "model.py"
    ).is_file()
    assert (
        staged_package / "tfidf_logistic_regression" / "grid_search.yaml"
    ).is_file()
    assert (
        staged_package
        / "tfidf_logistic_regression"
        / "cross_validation_result.yaml"
    ).is_file()
    assert staged_labels.is_file()
    assert not list(staged_package.rglob("*.csv"))
    assert not list(staged_package.rglob("*.pyc"))


def test_training_logs_configured_cross_validation_artifacts(tmp_path, monkeypatch):
    grid_config = tmp_path / "grid_search.yaml"
    result_file = tmp_path / "cross_validation_result.yaml"
    grid_config.write_text("param_grid: {}", encoding="utf-8")
    result_file.write_text("best_params: {}", encoding="utf-8")
    logged_artifacts = []

    def record_log_artifact(path, artifact_path=None):
        logged_artifacts.append((Path(path).name, artifact_path))

    monkeypatch.setattr(train.mlflow, "log_artifact", record_log_artifact)
    train.log_cross_validation_artifacts(
        {
            "cross_validation": {
                "grid_search_config": str(grid_config),
                "result_file": str(result_file),
            }
        }
    )

    assert logged_artifacts == [
        ("grid_search.yaml", "cross_validation"),
        ("cross_validation_result.yaml", "cross_validation"),
    ]


def test_minilm_grid_search_uses_cloneable_estimator_and_small_stratified_sample(
    tmp_path,
    monkeypatch,
    capsys,
):
    dataset = tmp_path / "minilm_train.csv"
    labels = ["A1", "A2", "B1"] * 6
    pd.DataFrame(
        {
            "text": [f"sample sentence number {index}" for index in range(len(labels))],
            "cefr_level": labels,
        }
    ).to_csv(dataset, index=False)
    best_params_file = tmp_path / "minilm" / "cross_validation_result.yaml"

    class FakeMiniLM:
        def fit(self, texts, labels):
            self.prediction = max(set(labels), key=labels.count)
            return self

        def predict(self, texts):
            return [self.prediction] * len(texts)

    def fake_create_model(model_name, model_config):
        assert model_name == "minilm_torch"
        return FakeMiniLM()

    monkeypatch.setattr(grid_search, "create_model", fake_create_model)
    estimator = grid_search.MiniLMGridSearchEstimator(
        model_name="test-model",
        epochs=1,
    )

    assert is_classifier(estimator)
    assert clone(estimator).epochs == 1

    search = run_grid_search(
        {
            "model": {
                "name": "minilm_torch",
                "config": {
                    "model_name": "test-model",
                    "batch_size": 2,
                    "max_length": 16,
                    "epochs": 1,
                    "learning_rate": 0.00002,
                    "seed": 42,
                },
            },
            "datasets": {"train": str(dataset)},
            "cross_validation": {
                "n_splits": 3,
                "shuffle": True,
                "random_state": 42,
                "scoring": "f1_macro",
                "n_jobs": 1,
                "max_samples": 9,
            },
            "param_grid": {"learning_rate": [0.00002, 0.00005]},
            "output": {"best_params_file": str(best_params_file)},
        }
    )

    output = capsys.readouterr().out
    saved_results = yaml.safe_load(best_params_file.read_text(encoding="utf-8"))
    assert search.refit is False
    assert len(search.cv_results_["params"]) == 2
    assert "6 fits, sur 9 exemples" in output
    assert saved_results["model"] == "minilm_torch"
    assert saved_results["cross_validation"]["sample_count"] == 9
