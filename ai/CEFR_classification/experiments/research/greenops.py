"""GreenOps measurement for tracked LingoRank experiments."""

import csv
import math
import os
import re
import time

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import mlflow

from codecarbon import OfflineEmissionsTracker, OutputMethod


_measurement_lock = Lock()

METRIC_FIELDS = {
    "energy_consumed": "energy_kwh",
    "cpu_energy": "cpu_energy_kwh",
    "gpu_energy": "gpu_energy_kwh",
    "ram_energy": "ram_energy_kwh",
    "cpu_power": "cpu_power_w",
    "gpu_power": "gpu_power_w",
    "ram_power": "ram_power_w",
    "duration": "measurement_duration_seconds",
    "emissions": "emissions_gco2e",
}


def positive_number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None

    if not math.isfinite(number) or number <= 0:
        return None

    return number


def extract_metrics(report):
    metrics = {}
    unavailable = []

    for column, metric in METRIC_FIELDS.items():

        value = positive_number(report.get(column))

        if value is None:
            unavailable.append(column)
            continue

        if column == "emissions":
            value *= 1000

        metrics[metric] = value

    if (
        "energy_kwh" in metrics
        and "emissions_gco2e" in metrics
    ):
        metrics["implied_carbon_intensity_gco2e_kwh"] = (
            metrics["emissions_gco2e"]
            / metrics["energy_kwh"]
        )

    return metrics, unavailable


def persist_measurement(
    report_path,
    prefix,
    phase,
    duration,
    interval,
    measurement_methods,
):
    report = {}

    if report_path.is_file():

        with report_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as file:
            rows = list(csv.DictReader(file))

        if rows:
            report = rows[-1]

        mlflow.log_artifact(
            str(report_path),
            artifact_path=f"greenops/{phase}",
        )

    metrics, unavailable = extract_metrics(report)

    metrics["workload_duration_seconds"] = duration

    mlflow.log_metrics({
        f"{prefix}.{name}": value
        for name, value in metrics.items()
    })

    if "energy_kwh" not in metrics:
        status = "unavailable"
    elif unavailable:
        status = "partial"
    else:
        status = "reported"

    mlflow.set_tag(
        f"{prefix}.measurement_status",
        status,
    )

    mlflow.log_dict({
        "phase": phase,
        "status": status,
        "tracking_mode": "machine",
        "measurement_boundary": "machine CPU, GPU and RAM",
        "country_iso_code": "FRA",
        "carbon_intensity_method": "offline country average",
        "measurement_interval_seconds": interval,
        "codecarbon_version": version("codecarbon"),
        "measurement_methods": measurement_methods,
        "unavailable_or_unverified_zero_fields": unavailable,
        "short_workload": duration < 2 * interval,
        "whole_system_wall_energy": False,
        "operational_emissions_estimated": True,
    }, f"greenops/{phase}/metadata.json")


@contextmanager
def measure_phase(
    phase,
    *,
    interval=2,
    measurement_methods=None,
):
    """Measure one workload phase inside an active MLflow run."""

    run = mlflow.active_run()

    if run is None:
        raise RuntimeError(
            "GreenOps measurement requires an active MLflow run."
        )

    if not re.fullmatch(r"[a-z][a-z0-9_]*", phase):
        raise ValueError("Invalid measurement phase name.")

    if type(interval) is not int or interval < 1:
        raise ValueError("Invalid measurement interval.")

    if not _measurement_lock.acquire(blocking=False):
        raise RuntimeError(
            "Overlapping machine measurements are prohibited."
        )

    try:
        prefix = f"greenops.{phase}"

        root = Path(os.environ["LINGORANK_RESEARCH_ROOT"])

        output_dir = (
            root / "greenops" / run.info.run_id / phase
        )

        output_dir.mkdir(parents=True, exist_ok=False)

        report_path = output_dir / "emissions.csv"

        mlflow.set_tag(
            f"{prefix}.measurement_status",
            "started",
        )

        try:
            tracker = OfflineEmissionsTracker(
                country_iso_code="FRA",
                project_name=f"lingorank-{phase}",
                tracking_mode="machine",
                measure_power_secs=interval,
                output_dir=str(output_dir),
                output_file="emissions.csv",
                output_methods=[OutputMethod.CSV],
                log_level="warning",
            )

            tracker.start()

        except Exception:
            mlflow.set_tag(
                f"{prefix}.measurement_status",
                "start_failed",
            )
            raise

        started = time.perf_counter()
        workload_error = None

        try:
            yield

        except BaseException as error:
            workload_error = error
            raise

        finally:
            duration = time.perf_counter() - started

            try:
                tracker.stop()

                persist_measurement(
                    report_path,
                    prefix,
                    phase,
                    duration,
                    interval,
                    measurement_methods or {
                        "verification": "not automatically verified"
                    },
                )

            except Exception as error:

                if workload_error is not None:
                    workload_error.add_note(
                        f"GreenOps finalization failed: {error}"
                    )
                else:
                    raise

    finally:
        _measurement_lock.release()
