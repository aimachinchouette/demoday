from pathlib import Path

from .base import BaseModel
from .minilm_torch import MiniLMTorch
from .openai_prompt import OpenAIPromptClassifier
from .tfidf_logistic_regression import TfidfLogisticRegression


def create_model(model_name: str, model_config: dict) -> BaseModel:
    """Crée un modèle à partir de son nom et de sa configuration."""

    if model_name == "tfidf_logistic_regression":
        return TfidfLogisticRegression(
            max_iter=model_config.get("max_iter", 1000),
            C=model_config.get("C", 1.0),
            ngram_range=model_config.get("ngram_range", (1, 1)),
        )

    if model_name == "minilm_torch":
        return MiniLMTorch(
            model_name=model_config.get(
                "model_name",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            batch_size=model_config.get("batch_size", 8),
            max_length=model_config.get("max_length", 256),
            epochs=model_config.get("epochs", 3),
            learning_rate=model_config.get("learning_rate", 2e-5),
            seed=model_config.get("seed", 42),
        )

    if model_name == "openai_prompt":
        return OpenAIPromptClassifier(
            model_name=model_config.get("model_name", "gpt-4o-mini"),
            base_url=model_config.get("base_url"),
            base_url_env=model_config.get(
                "base_url_env",
                "JEDHA_AI_BASE_URL",
            ),
            api_key_env=model_config.get(
                "api_key_env",
                "JEDHA_AI_API_KEY",
            ),
            temperature=model_config.get("temperature", 0),
            json_mode=model_config.get("json_mode", False),
            batch_size=model_config.get("batch_size", 8),
        )

    if model_name == "model_c_histgb":
        return ModelCHistGradientBoosting(
            feature_set=model_config.get("feature_set", "combined_minimal_histgb"),
            checkpoint_path=model_config.get("checkpoint_path"),
            batch_size=model_config.get("batch_size", 32),
            max_length=model_config.get("max_length", 128),
        )

    raise ValueError(f"Modèle inconnu : {model_name}")


def load_model(model_name: str, model_dir: Path) -> BaseModel:
    """Recharge un modèle sauvegardé à partir de son nom."""
    if model_name == "tfidf_logistic_regression":
        return TfidfLogisticRegression.load(model_dir)

    if model_name == "minilm_torch":
        return MiniLMTorch.load(model_dir)

    if model_name == "openai_prompt":
        return OpenAIPromptClassifier.load(model_dir)

    if model_name == "model_c_histgb":
        return ModelCHistGradientBoosting.load(model_dir)

    raise ValueError(f"Modèle inconnu : {model_name}")
