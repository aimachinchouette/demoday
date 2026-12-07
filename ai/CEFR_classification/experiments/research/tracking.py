"""Shared MLflow tracking and experiment provenance."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path

import os
import platform
import subprocess
import sys

import mlflow


REPO_ROOT = Path(__file__).resolve().parents[1]

INFRASTRUCTURE_EXPERIMENT = (
    "lingorank-infrastructure-validation"
)


def git_command(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
        cwd=REPO_ROOT,
        text=True,
        encoding="utf-8",
    ).strip()


def git_provenance():
    return {
        "commit": git_command("rev-parse", "HEAD"),
        "branch": git_command("branch", "--show-current"),
        "dirty": bool(
            git_command(
                "status",
                "--porcelain",
                "--untracked-files=all",
            )
        ),
    }


def file_fingerprint(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = sha256()
    size = 0

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)

    return {
        "sha256": digest.hexdigest(),
        "bytes": size,
    }


def environment_provenance():
    packages = sorted(
        [
            {
                "name": distribution.metadata["Name"],
                "version": distribution.version,
            }
            for distribution in distributions()
            if distribution.metadata.get("Name")
        ],
        key=lambda package: package["name"].lower(),
    )

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "mlflow_version": mlflow.__version__,
        "packages": packages,
    }


@contextmanager
def experiment_run(
    experiment_name,
    run_name,
    *,
    parameters=None,
    input_files=None,
    allow_dirty=False,
):
    """Start a tracked experiment with reproducibility metadata."""

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        raise RuntimeError(
            "Set MLFLOW_TRACKING_URI to your reproduction tracking server."
        )

    if mlflow.active_run() is not None:
        raise RuntimeError(
            "An MLflow run is already active."
        )

    provenance = git_provenance()

    if allow_dirty and experiment_name != INFRASTRUCTURE_EXPERIMENT:
        raise ValueError(
            "Dirty code is permitted only for infrastructure tests."
        )

    if provenance["dirty"] and not allow_dirty:
        raise RuntimeError(
            "Commit research changes before running experiments."
        )

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=run_name,
    ) as run:

        mlflow.set_tags({
            "project": "LingoRank",
            "git.commit": provenance["commit"],
            "git.branch": provenance["branch"],
            "git.dirty": str(provenance["dirty"]).lower(),
            "run.kind": (
                "infrastructure"
                if experiment_name == INFRASTRUCTURE_EXPERIMENT
                else "research"
            ),
        })

        from research.replay import resolved_sources
        mlflow.log_dict(resolved_sources(), "provenance/replay_sources.json")

        mlflow.log_dict(
            provenance,
            "provenance/git.json",
        )

        mlflow.log_dict(
            environment_provenance(),
            "provenance/environment.json",
        )

        if parameters:
            mlflow.log_params(parameters)

        fingerprints = {
            name: file_fingerprint(path)
            for name, path in (input_files or {}).items()
        }

        mlflow.log_dict(
            fingerprints,
            "provenance/input_fingerprints.json",
        )

        yield run
