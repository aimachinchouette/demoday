"""Configured CEFR predictor shared by API, workers and CLI."""

from functools import cached_property
from pathlib import Path
import subprocess
import sys

from core.config import get_settings


class CefrPredictor:
    def __init__(self) -> None:
        settings = get_settings()
        self.source = settings.predictor_source.lower()
        if self.source == "mlflow":
            import mlflow

            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            self.model_uri = settings.mlflow_model_uri
            self.inference_experiment = settings.mlflow_inference_experiment
            self.log_inference_metrics = settings.mlflow_log_inference_metrics
        elif self.source in {"local", "huggingface"}:
            self._load_lingorank_predictor(settings)
        else:
            raise ValueError(
                "PREDICTOR_SOURCE doit être 'mlflow', 'local' ou 'huggingface'"
            )

    def _load_lingorank_predictor(self, settings) -> None:
        source_root = Path(__file__).resolve().parents[2] / "lingorank" / "src"
        sys.path.insert(0, str(source_root))
        from lingorank.predictor import Predictor

        lingorank_root = source_root.parent
        if self.source == "local":
            root = Path(settings.predictor_local_root or lingorank_root)
        else:
            root = Path.home() / ".cache" / "lingorank" / "huggingface-model"
            subprocess.run(
                [
                    sys.executable,
                    str(lingorank_root / "tools" / "hf_model_assets.py"),
                    "--root",
                    str(root),
                    "download",
                ],
                check=True,
            )
        self._local_predictor = Predictor(root=root)

    @cached_property
    def _model(self):
        import mlflow

        return mlflow.pyfunc.load_model(self.model_uri)

    def predict(self, texts: list[str], *, log_metrics: bool = True) -> list[str]:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Fournir un ou plusieurs textes non vides.")
        if self.source in {"local", "huggingface"}:
            return self._local_predictor.predict(texts)
        import pandas as pd
        import mlflow

        if not log_metrics or not self.log_inference_metrics:
            return self._predict_mlflow(pd.DataFrame({"text": texts}))

        from codecarbon import EmissionsTracker, OutputMethod
        import tempfile
        from pathlib import Path

        mlflow.set_experiment(self.inference_experiment)
        with mlflow.start_run(run_name="backend-inference"):
            mlflow.log_params(
                {
                    "model_uri": self.model_uri,
                    "prediction_count": len(texts),
                    "inference_source": "backend",
                }
            )
            # Load/download the model before measuring prediction energy.
            model = self._model
            with tempfile.TemporaryDirectory(prefix="codecarbon-") as output_dir:
                tracker = EmissionsTracker(
                    project_name="lingorank-backend-inference",
                    output_dir=output_dir,
                    output_file="emissions.csv",
                    output_methods=[OutputMethod.CSV],
                    tracking_mode="process",
                    log_level="error",
                    allow_multiple_runs=True,
                )
                tracker.start()
                try:
                    predictions = model.predict(pd.DataFrame({"text": texts}))
                finally:
                    tracker.stop()
                csv_path = Path(output_dir) / "emissions.csv"
                if csv_path.is_file():
                    import pandas as pd

                    rows = pd.read_csv(csv_path)
                    if not rows.empty:
                        row = rows.iloc[-1]
                        for source, target in (
                            ("energy_consumed", "energy_consumed_kwh"),
                            ("emissions", "emissions_kg"),
                            ("cpu_energy", "cpu_energy_kwh"),
                            ("gpu_energy", "gpu_energy_kwh"),
                            ("ram_energy", "ram_energy_kwh"),
                            ("duration", "energy_measurement_duration_seconds"),
                            ("emissions_rate", "emissions_rate_kg_per_second"),
                        ):
                            if source in row and pd.notna(row[source]):
                                mlflow.log_metric(target, float(row[source]))
                        for source, target in (
                            ("energy_consumed", "energy_per_prediction_kwh"),
                            ("emissions", "emissions_per_prediction_kg"),
                        ):
                            if source in row and pd.notna(row[source]):
                                mlflow.log_metric(
                                    target, float(row[source]) / len(texts)
                                )
            mlflow.log_metric("prediction_count", len(texts))
        return self._format_predictions(predictions)

    def _predict_mlflow(self, dataframe):
        return self._format_predictions(self._model.predict(dataframe))

    @staticmethod
    def _format_predictions(predictions) -> list[str]:
        if hasattr(predictions, "columns"):
            column = next(
                (
                    name
                    for name in ("cefr_level", "prediction")
                    if name in predictions.columns
                ),
                predictions.columns[0],
            )
            predictions = predictions[column]
        values = predictions.tolist() if hasattr(predictions, "tolist") else predictions
        return [str(value) for value in values]
