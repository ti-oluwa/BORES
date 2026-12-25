"""The observer that keeps every report of a run and turns them into tables."""

from __future__ import annotations

import typing

import numpy as np

from bores.dataframes import Column, build_dataframe
from bores.logs.utils import format_duration
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.types import Number, NumberArray, OneDimension

if typing.TYPE_CHECKING:
    import pandas as pd

    from bores.simulation.case.results import RunSummary

__all__ = ["HistoryObserver"]


class HistoryObserver(RunObserver):
    """Stores a run's reports and exposes its progress as tables and a short description.

    It retains run metadata, every accepted-step and rejected-step report, and the final summary
    or error. Its table methods provide step, rejection, well, and deck-summary data for analysis.
    """

    def __init__(self) -> None:
        self.info: RunInfo | None = None
        self.steps: list[StepReport] = []
        self.rejections: list[RejectionReport] = []
        self.summary: RunSummary | None = None
        self.error: BaseException | None = None

    def on_run_start(self, info: RunInfo) -> None:
        self.info = info

    def on_step_accepted(self, report: StepReport) -> None:
        self.steps.append(report)

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.rejections.append(report)

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        self.summary = summary
        self.error = error

    def summary_table(self, **options: typing.Any) -> pd.DataFrame:
        """
        The summary vectors the case's schedule recorded (`FOPR`, `WBHP:PROD`, the deck's
        `SUMMARY` section), one row per report time.

        :param options: Arguments of `SummaryReport.as_dataframe`, such as `keys="W*"`.
        :returns: The data frame, empty if nothing was recorded.
        :raises ValueError: If the run has not ended yet.
        """
        report = None if self.summary is None else self.summary.report
        if report is None:
            raise ValueError("The run has not ended, so its summary vectors are not ready.")
        return report.as_dataframe(**options)

    def steps_table(self) -> pd.DataFrame:
        """
        One row per accepted step, with the convergence errors split by component.

        The columns are `step`, `time`, `step_size`, `cuts`, `newton_iterations`, `switches`,
        the pressure and saturation changes, the pressures, `wall_time`, `worst_cell` (an
        integer, missing where the step has none), `cnv_<component>` and
        `mass_balance_<component>` for each component of the run, and a column for each metric,
        which is missing at the steps it was not evaluated at. A run with no step gives the
        same columns with no rows.

        :returns: The data frame.
        """
        steps = self.steps
        components = self.info.components if self.info is not None else ()
        metrics = [one.name for one in self.info.metrics] if self.info is not None else []
        metrics += sorted({name for report in steps for name in report.metrics} - set(metrics))

        def floats(name: str) -> NumberArray[OneDimension]:
            return typing.cast(
                "NumberArray[OneDimension]",
                np.fromiter((getattr(report, name) for report in steps), dtype=np.float64),
            )

        def integers(name: str) -> NumberArray[OneDimension]:
            return typing.cast(
                "NumberArray[OneDimension]",
                np.fromiter((getattr(report, name) for report in steps), dtype=np.int64),
            )

        def per_component(name: str, position: int) -> NumberArray[OneDimension]:
            return typing.cast(
                "NumberArray[OneDimension]",
                np.array(
                    [
                        getattr(report, name)[position]
                        if position < len(getattr(report, name))
                        else np.nan
                        for report in steps
                    ],
                    dtype=np.float64,
                ),
            )

        columns = [
            Column(name="step", values=integers("step"), kind="int"),
            Column(name="time", values=floats("time")),
            Column(name="step_size", values=floats("step_size")),
            Column(name="cuts", values=integers("cuts"), kind="int"),
            Column(name="newton_iterations", values=integers("newton_iterations"), kind="int"),
            Column(name="switches", values=integers("switches"), kind="int"),
            Column(name="maximum_pressure_change", values=floats("maximum_pressure_change")),
            Column(name="maximum_saturation_change", values=floats("maximum_saturation_change")),
            Column(name="average_pressure", values=floats("average_pressure")),
            Column(name="minimum_pressure", values=floats("minimum_pressure")),
            Column(name="maximum_pressure", values=floats("maximum_pressure")),
            Column(name="wall_time", values=floats("wall_time")),
            Column(name="worst_cell", values=[report.worst_cell for report in steps], kind="int"),
        ]
        for position, name in enumerate(components):
            columns.append(Column(name=f"cnv_{name}", values=per_component("cnv", position)))
            columns.append(
                Column(name=f"mass_balance_{name}", values=per_component("mass_balance", position))
            )
        for name in metrics:
            columns.append(
                Column(
                    name=name,
                    values=np.array(
                        [report.metrics.get(name, np.nan) for report in steps], dtype=np.float64
                    ),
                )
            )
        return typing.cast("pd.DataFrame", build_dataframe(columns, backend="pandas"))

    def rejections_table(self) -> pd.DataFrame:
        """
        One row per cut step, with the convergence error split by component.

        The columns are `step`, `time`, `step_size`, `next_step_size`, `reason`,
        `newton_iterations`, `worst_cell` (an integer, missing where the step has none) and
        `cnv_<component>` for each component of the run. A run with no cut gives the same
        columns with no rows.

        :returns: The data frame.
        """
        rejections = self.rejections
        components = self.info.components if self.info is not None else ()
        columns = [
            Column(name="step", values=[r.step for r in rejections], kind="int"),
            Column(name="time", values=np.array([r.time for r in rejections], dtype=np.float64)),
            Column(
                name="step_size",
                values=np.array([r.step_size for r in rejections], dtype=np.float64),
            ),
            Column(
                name="next_step_size",
                values=np.array([r.next_step_size for r in rejections], dtype=np.float64),
            ),
            Column(name="reason", values=[r.reason for r in rejections], kind="str"),
            Column(
                name="newton_iterations",
                values=[r.newton_iterations for r in rejections],
                kind="int",
            ),
            Column(name="worst_cell", values=[r.worst_cell for r in rejections], kind="int"),
        ]
        for position, name in enumerate(components):
            columns.append(
                Column(
                    name=f"cnv_{name}",
                    values=np.array(
                        [r.cnv[position] if position < len(r.cnv) else np.nan for r in rejections],
                        dtype=np.float64,
                    ),
                )
            )
        return typing.cast("pd.DataFrame", build_dataframe(columns, backend="pandas"))

    def wells_table(self) -> pd.DataFrame:
        """
        One row per well per accepted step.

        The columns are `step`, `time`, `name`, `bottom_hole_pressure`, `oil_rate`, `water_rate`,
        `gas_rate`, `cumulative_oil`, `cumulative_water`, `cumulative_gas` and `is_injector`.
        Steps are in order, and the wells of one step are together in the order of the report.
        A run with no wells gives the same columns with no rows.

        :returns: The data frame.
        """
        rows = [(report, well) for report in self.steps for well in report.wells]

        def floats(name: str) -> NumberArray[OneDimension]:
            return typing.cast(
                "NumberArray[OneDimension]",
                np.fromiter((getattr(well, name) for _, well in rows), dtype=np.float64),
            )

        columns = [
            Column(name="step", values=[report.step for report, _ in rows], kind="int"),
            Column(
                name="time",
                values=np.fromiter((report.time for report, _ in rows), dtype=np.float64),
            ),
            Column(name="name", values=[well.name for _, well in rows], kind="str"),
            Column(name="bottom_hole_pressure", values=floats("bottom_hole_pressure")),
            Column(name="oil_rate", values=floats("oil_rate")),
            Column(name="water_rate", values=floats("water_rate")),
            Column(name="gas_rate", values=floats("gas_rate")),
            Column(name="cumulative_oil", values=floats("cumulative_oil")),
            Column(name="cumulative_water", values=floats("cumulative_water")),
            Column(name="cumulative_gas", values=floats("cumulative_gas")),
            Column(name="is_injector", values=[well.is_injector for _, well in rows], kind="bool"),
        ]
        return typing.cast("pd.DataFrame", build_dataframe(columns, backend="pandas"))

    def wall_time_percentile(self, percentage: Number) -> Number:
        """The wall time that `percentage` percent of the steps were faster than, in seconds."""
        if not self.steps:
            return 0.0
        return float(
            np.percentile(np.asarray([report.wall_time for report in self.steps]), percentage)
        )

    def describe(self) -> str:
        """A few lines on the run: steps, cuts, Newton work and where the time went."""
        if not self.steps:
            return "No step was taken."

        iterations = [report.newton_iterations for report in self.steps]
        total_wall = sum(report.wall_time for report in self.steps)
        reasons: dict[str, int] = {}
        for rejection in self.rejections:
            reasons[rejection.reason] = reasons.get(rejection.reason, 0) + 1

        cuts = ", ".join(f"{name} x{count}" for name, count in sorted(reasons.items())) or "none"
        return (
            f"{len(self.steps)} steps to day {self.steps[-1].time:g} in {format_duration(total_wall)}\n"
            f"cut steps: {len(self.rejections)} ({cuts})\n"
            f"Newton iterations per step: mean {np.mean(np.asarray(iterations)):.1f}, max {max(iterations)}\n"
            f"wall time per step: median {format_duration(self.wall_time_percentile(50))}, "
            f"95th percentile {format_duration(self.wall_time_percentile(95))}\n"
            f"step size: min {min(r.step_size for r in self.steps):g}, "
            f"max {max(r.step_size for r in self.steps):g} days"
        )
