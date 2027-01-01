"""The observer that keeps every report of a run and turns them into tables."""

from __future__ import annotations

import array
import typing
from collections.abc import Sequence

import attrs
import numpy as np

from bores.dataframes import Column, build_dataframe
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension
from bores.utils import TABLE_WIDTH, format_duration

if typing.TYPE_CHECKING:
    import pandas as pd

    from bores.simulation.case.results import RunSummary

__all__ = ["HistoryObserver", "StepReports"]

WELL_COLUMNS = (
    "bottom_hole_pressure",
    "oil_rate",
    "water_rate",
    "gas_rate",
    "cumulative_oil",
    "cumulative_water",
    "cumulative_gas",
    "tubing_head_pressure",
)
"""The numeric `WellReport` fields the history keeps, in the order of its table's columns."""


class HistoryObserver(RunObserver):
    """Stores a run's reports and exposes its progress as tables and a short description.

    It retains run metadata, every accepted-step and rejected-step report, and the final summary
    or error. Its table methods provide step, rejection, well, and deck-summary data for analysis.
    """

    def __init__(self) -> None:
        self.info: RunInfo | None = None
        self._steps: list[StepReport] = []
        """The accepted steps' reports with `wells` emptied: the wells are kept as columns."""

        self._well_starts: list[int] = []
        """For each stored step, where its wells start in the columns."""

        self._well_names: list[str] = []
        self._well_name_index: dict[str, int] = {}
        self._well_step = array.array("q")
        self._well_time = array.array("d")
        self._well_name = array.array("l")
        self._well_values = [array.array("d") for _ in WELL_COLUMNS]
        self._well_is_injector = array.array("b")
        self._well_is_open = array.array("b")
        self._control_names: list[str] = []
        self._control_name_index: dict[str, int] = {}
        self._well_control = array.array("h")
        self.rejections: list[RejectionReport] = []
        self.summary: RunSummary | None = None
        self.error: BaseException | None = None

    @property
    def steps(self) -> StepReports:
        """The accepted steps' reports in order, each with the wells it reported."""
        return StepReports(self)

    def on_run_start(self, info: RunInfo) -> None:
        self.info = info

    def on_step_accepted(self, report: StepReport) -> None:
        # One Python object per well and step costs hundreds of bytes each, and a long run with
        # many wells keeps all of them, so the wells go into growing arrays of numbers instead
        self._well_starts.append(len(self._well_step))
        for well in report.wells:
            index = self._well_name_index.get(well.name)
            if index is None:
                index = self._well_name_index[well.name] = len(self._well_names)
                self._well_names.append(well.name)

            self._well_step.append(report.step)  # type: ignore[arg-type]
            self._well_time.append(report.time)  # type: ignore[arg-type]
            self._well_name.append(index)
            for column, name in zip(self._well_values, WELL_COLUMNS, strict=True):
                column.append(getattr(well, name))

            self._well_is_injector.append(1 if well.is_injector else 0)
            self._well_is_open.append(1 if well.is_open else 0)
            control = self._control_name_index.get(well.control)
            if control is None:
                control = self._control_name_index[well.control] = len(self._control_names)
                self._control_names.append(well.control)

            self._well_control.append(control)
        self._steps.append(attrs.evolve(report, wells=()) if report.wells else report)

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
        steps = self._steps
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
        `gas_rate`, `cumulative_oil`, `cumulative_water`, `cumulative_gas`, `tubing_head_pressure`,
        `is_injector`, `is_open` and `control`.
        Steps are in order, and the wells of one step are together in the order of the report.
        A run with no wells gives the same columns with no rows.

        :returns: The data frame.
        """
        columns = [
            Column(name="step", values=np.array(self._well_step, dtype=np.int64), kind="int"),
            Column(name="time", values=np.array(self._well_time, dtype=np.float64)),
            Column(
                name="name",
                values=[self._well_names[index] for index in self._well_name],
                kind="str",
            ),
            *(
                Column(name=name, values=np.array(values, dtype=np.float64))
                for name, values in zip(WELL_COLUMNS, self._well_values, strict=True)
            ),
            Column(
                name="is_injector",
                values=[bool(flag) for flag in self._well_is_injector],
                kind="bool",
            ),
            Column(
                name="is_open", values=[bool(flag) for flag in self._well_is_open], kind="bool"
            ),
            Column(
                name="control",
                values=[self._control_names[index] for index in self._well_control],
                kind="str",
            ),
        ]
        return typing.cast("pd.DataFrame", build_dataframe(columns, backend="pandas"))

    def wall_time_percentile(self, percentage: Number) -> Number:
        """The wall time that `percentage` percent of the steps were faster than, in seconds."""
        if not self._steps:
            return 0.0
        return float(
            np.percentile(np.asarray([report.wall_time for report in self._steps]), percentage)
        )

    def describe(self, *, table: Boolean = False, table_width: Integer = TABLE_WIDTH) -> str:
        """
        A few lines on the run: steps, cuts, Newton work and where the time went.

        :param table: Draw the figures as a table of quantity, value and unit, rather than as lines.
        :param table_width: Columns the table is drawn within, if `table` is set.
        :returns: The text, `"No step was taken."` if the history has no step.
        """
        if not self._steps:
            return "No step was taken."

        iterations = [report.newton_iterations for report in self._steps]
        steps_wall = sum(report.wall_time for report in self._steps)
        run_wall = self.summary.wall_time if self.summary is not None else self._steps[-1].run_time
        reasons: dict[str, int] = {}
        for rejection in self.rejections:
            reasons[rejection.reason] = reasons.get(rejection.reason, 0) + 1

        cuts = ", ".join(f"{name} x{count}" for name, count in sorted(reasons.items())) or "none"
        other_wall = format_duration(max(run_wall - steps_wall, 0.0))
        mean_iterations = np.mean(np.asarray(iterations))
        median_wall = format_duration(self.wall_time_percentile(50))
        slow_wall = format_duration(self.wall_time_percentile(95))
        smallest = min(r.step_size for r in self._steps)
        largest = max(r.step_size for r in self._steps)
        if table:
            from bores.utils import render_table

            return render_table(
                title="The run",
                columns=("quantity", "value", "unit"),
                rows=(
                    ("steps", f"{len(self._steps)}", ""),
                    ("last step at", f"{self._steps[-1].time:g}", "days"),
                    ("run time", format_duration(run_wall), ""),
                    ("time in the steps", format_duration(steps_wall), ""),
                    ("time in the schedule, states and observers", other_wall, ""),
                    ("cut steps", f"{len(self.rejections)} ({cuts})", ""),
                    ("Newton iterations per step, mean", f"{mean_iterations:.1f}", ""),
                    ("Newton iterations per step, max", f"{max(iterations)}", ""),
                    ("wall time per step, median", median_wall, ""),
                    ("wall time per step, 95th percentile", slow_wall, ""),
                    ("step size, min", f"{smallest:g}", "days"),
                    ("step size, max", f"{largest:g}", "days"),
                ),
                right_aligned=(1,),
                width=table_width,
            )

        return (
            f"{len(self._steps)} steps to day {self._steps[-1].time:g} in {format_duration(run_wall)} "
            f"(the steps took {format_duration(steps_wall)}, the schedule, states and observers "
            f"{other_wall})\n"
            f"cut steps: {len(self.rejections)} ({cuts})\n"
            f"Newton iterations per step: mean {mean_iterations:.1f}, max {max(iterations)}\n"
            f"wall time per step: median {median_wall}, 95th percentile {slow_wall}\n"
            f"step size: min {smallest:g}, max {largest:g} days"
        )


class StepReports(Sequence[StepReport]):
    """
    The reports of a history's accepted steps. A report is given its `wells` from the history's
    columns when it is asked for, so the history keeps no object for each well and step.
    """

    def __init__(self, history: HistoryObserver) -> None:
        self.history = history

    def __len__(self) -> int:
        return len(self.history._steps)

    @typing.overload
    def __getitem__(self, index: int) -> StepReport: ...
    @typing.overload
    def __getitem__(self, index: slice) -> Sequence[StepReport]: ...
    def __getitem__(self, index: int | slice) -> StepReport | Sequence[StepReport]:  # type: ignore[override]
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]

        history = self.history
        report = history._steps[index]
        position = index % len(history._steps)
        start = history._well_starts[position]
        stop = (
            history._well_starts[position + 1]
            if position + 1 < len(history._well_starts)
            else len(history._well_step)
        )
        if start == stop:
            return report

        wells = tuple(
            WellReport(
                name=history._well_names[history._well_name[row]],
                is_injector=bool(history._well_is_injector[row]),
                is_open=bool(history._well_is_open[row]),
                control=history._control_names[history._well_control[row]],
                **{
                    name: column[row]
                    for name, column in zip(WELL_COLUMNS, history._well_values, strict=True)
                },
            )
            for row in range(start, stop)
        )
        return attrs.evolve(report, wells=wells)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and list(self) == list(other)
