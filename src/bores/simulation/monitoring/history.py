"""The observer that keeps every report of a run and turns them into tables."""

from __future__ import annotations

import typing

import attrs
import numpy as np

from bores.logs.utils import format_duration
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.types import Number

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
        """One row per accepted step, with the convergence errors split by component."""
        import pandas as pd

        components = self.info.components if self.info is not None else ()
        rows = []
        for report in self.steps:
            row = {
                "step": report.step,
                "time": report.time,
                "step_size": report.step_size,
                "cuts": report.cuts,
                "newton_iterations": report.newton_iterations,
                "switches": report.switches,
                "maximum_pressure_change": report.maximum_pressure_change,
                "maximum_saturation_change": report.maximum_saturation_change,
                "average_pressure": report.average_pressure,
                "minimum_pressure": report.minimum_pressure,
                "maximum_pressure": report.maximum_pressure,
                "wall_time": report.wall_time,
                "worst_cell": report.worst_cell,
            }
            for name, cnv, balance in zip(
                components, report.cnv, report.mass_balance, strict=False
            ):
                row[f"cnv_{name}"] = cnv
                row[f"mass_balance_{name}"] = balance

            for name, value in report.metrics.items():
                row[name] = value
            rows.append(row)
        return pd.DataFrame(rows)

    def rejections_table(self) -> pd.DataFrame:
        """One row per cut step."""
        import pandas as pd

        return pd.DataFrame([attrs.asdict(report) for report in self.rejections])

    def wells_table(self) -> pd.DataFrame:
        """One row per well per accepted step."""
        import pandas as pd

        rows = [
            {"step": report.step, "time": report.time, **attrs.asdict(well)}
            for report in self.steps
            for well in report.wells
        ]
        return pd.DataFrame(rows)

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
