"""List registered MLflow models, versions, and aliases.

Run from backend/: uv run --env-file .env python -m scripts.list_mlflow_models
"""

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from core.config import get_settings


def _parse_model_alias(model_uri: str) -> tuple[str, str] | None:
    """Return the registered-model name and alias from a models:/ URI."""
    prefix = "models:/"
    if not model_uri.startswith(prefix):
        return None

    model_reference = model_uri[len(prefix) :]
    model_name, separator, alias = model_reference.partition("@")
    if not separator or not model_name or not alias:
        return None
    return model_name, alias


def _versions_with_aliases(client, model, configured_alias: str | None):
    """Add aliases resolved through the API; list endpoints may omit them."""
    versions = {
        str(version.version): [version, set(version.aliases or [])]
        for version in (model.latest_versions or [])
    }
    aliases_to_check = {"champion"}
    if configured_alias:
        aliases_to_check.add(configured_alias)

    for alias in sorted(aliases_to_check):
        try:
            target = client.get_model_version_by_alias(model.name, alias)
        except MlflowException:
            continue

        version_number = str(target.version)
        if version_number not in versions:
            versions[version_number] = [target, set(target.aliases or [])]
        versions[version_number][1].add(alias)

    return [
        (version, aliases)
        for _, (version, aliases) in sorted(
            versions.items(), key=lambda item: int(item[0])
        )
    ]


def main() -> None:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    models = client.search_registered_models()
    configured_alias = _parse_model_alias(settings.mlflow_model_uri)

    if not models:
        print("Aucun modèle enregistré dans MLflow.")
        return

    for model in models:
        alias = (
            configured_alias[1]
            if configured_alias and configured_alias[0] == model.name
            else None
        )
        print(f"\n{model.name}")
        for version, version_aliases in _versions_with_aliases(
            client, model, alias
        ):
            aliases = ", ".join(sorted(version_aliases)) if version_aliases else "aucun"
            print(
                f"  version={version.version}"
                f" | alias={aliases}"
                f" | stage={version.current_stage}"
                f" | status={version.status}"
            )


if __name__ == "__main__":
    main()
