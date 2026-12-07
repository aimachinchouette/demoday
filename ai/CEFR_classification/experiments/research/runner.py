"""Common execution framework for LingoRank research."""

import math
import re

from contextlib import contextmanager

import mlflow

from mlflow.tracking import MlflowClient

from research.tracking import experiment_run
from research.greenops import measure_phase


class Experiment:

    def __init__(
        self,
        run_id,
        phases,
        output_phase=None,
        measurement_methods=None,
    ):

        self.run_id = run_id
        self.phases = tuple(phases)
        self.output_phase = output_phase
        self.measurement_methods = measurement_methods

        if (
            not self.phases
            or len(set(self.phases)) != len(self.phases)
            or any(
                not re.fullmatch(r"[a-z][a-z0-9_]*", phase)
                for phase in self.phases
            )
        ):
            raise ValueError("Invalid experiment phases.")

        if (
            output_phase is not None
            and output_phase not in self.phases
        ):
            raise ValueError("Unknown output accounting phase.")

        self.entered = []
        self.completed = []
        self.active_phase = None

        self.attempted = 0
        self.accepted = 0
        self.accounted = False

        mlflow.log_dict({
            "phases": list(self.phases),
            "output_phase": self.output_phase,
        }, "configuration/execution_plan.json")

    @contextmanager
    def phase(self, name):

        if self.active_phase is not None:
            raise RuntimeError("Nested phases are prohibited.")

        index = len(self.completed)

        if (
            self.entered != self.completed
            or index >= len(self.phases)
            or self.phases[index] != name
        ):
            raise RuntimeError(
                "Unexpected or repeated experiment phase."
            )

        self.entered.append(name)
        self.active_phase = name

        try:
            with measure_phase(
                name,
                measurement_methods=self.measurement_methods,
            ):
                yield

            self.completed.append(name)

        finally:
            self.active_phase = None

    def record_outputs(self, *, attempted, accepted):
        """Count all attempts, including rejected outputs."""

        if (
            self.output_phase is None
            or self.active_phase != self.output_phase
        ):
            raise RuntimeError(
                "Output accounting requires the declared output phase."
            )

        if (
            type(attempted) is not int
            or type(accepted) is not int
            or attempted < 0
            or accepted < 0
            or accepted > attempted
        ):
            raise ValueError("Invalid output counts.")

        self.attempted += attempted
        self.accepted += accepted
        self.accounted = True

    def finish(self, *, successful):

        complete = (
            successful
            and tuple(self.completed) == self.phases
            and (
                self.output_phase is None
                or self.accounted
            )
        )

        mlflow.log_dict({
            "entered": self.entered,
            "completed": self.completed,
            "expected": list(self.phases),
            "complete": complete,
        }, "validation/execution_summary.json")

        mlflow.set_tag(
            "execution.complete",
            str(complete).lower(),
        )

        if self.accounted:

            mlflow.log_metrics({
                "outputs.attempted": self.attempted,
                "outputs.accepted": self.accepted,
                "outputs.rejected": (
                    self.attempted - self.accepted
                ),
            })

            if self.attempted > 0:
                mlflow.log_metric(
                    "outputs.acceptance_rate",
                    self.accepted / self.attempted,
                )

        stored = MlflowClient().get_run(self.run_id)
        metrics = stored.data.metrics

        for unit in ("energy_kwh", "emissions_gco2e"):

            values = [
                metrics.get(f"greenops.{phase}.{unit}")
                for phase in self.phases
            ]

            available = (
                complete
                and all(
                    value is not None
                    and math.isfinite(value)
                    and value > 0
                    for value in values
                )
            )

            mlflow.set_tag(
                f"greenops.total.{unit}.status",
                "reported" if available else "unavailable",
            )

            if available:
                mlflow.log_metric(
                    f"greenops.total.{unit}",
                    sum(values),
                )

            if (
                complete
                and self.output_phase is not None
                and self.accepted > 0
            ):

                value = metrics.get(
                    f"greenops.{self.output_phase}.{unit}"
                )

                if (
                    value is not None
                    and math.isfinite(value)
                    and value > 0
                ):
                    mlflow.log_metric(
                        f"greenops.{self.output_phase}."
                        f"{unit}_per_accepted_output",
                        value / self.accepted,
                    )

        if successful and not complete:
            raise RuntimeError(
                "Experiment finished without completing its plan."
            )


@contextmanager
def run_experiment(
    experiment_name,
    run_name,
    *,
    phases,
    parameters=None,
    input_files=None,
    output_phase=None,
    measurement_methods=None,
    allow_dirty=False,
):

    with experiment_run(
        experiment_name,
        run_name,
        parameters=parameters,
        input_files=input_files,
        allow_dirty=allow_dirty,
    ) as run:

        experiment = Experiment(
            run.info.run_id,
            phases,
            output_phase,
            measurement_methods,
        )

        try:
            yield experiment

        except BaseException as error:

            try:
                experiment.finish(successful=False)
            except Exception as finalization_error:
                error.add_note(
                    f"Experiment finalization failed: "
                    f"{finalization_error}"
                )

            raise

        else:
            experiment.finish(successful=True)
