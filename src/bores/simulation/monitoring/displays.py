"""How a run shows its progress: picking a display by name, the log lines and the progress bar."""

from __future__ import annotations

import logging
import shutil
import typing

from bores.errors import ValidationError
from bores.simulation.monitoring.metrics import render_metrics
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.panel import LivePanelObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.simulation.monitoring.safety import cut_note
from bores.types import Integer
from bores.utils import format_duration

if typing.TYPE_CHECKING:
    from bores.simulation.case.results import RunSummary
    from bores.simulation.monitoring.metrics import Metric

__all__ = ["Display", "LogObserver", "ProgressObserver", "build_display_observer"]

progress_logger = logging.getLogger("bores.simulation.progress")
"""Where `LogObserver` writes, so a route can take the progress lines apart from the rest."""

Display = typing.Literal["panel", "bar", "log", "none"]
"""The ways a run can show its progress."""


def build_display_observer(display: Display, *, every: Integer = 1) -> RunObserver | None:
    """
    Builds the observer that shows a run's progress.

    :param display: `"panel"` for a live terminal panel, `"bar"` for a progress bar, `"log"` for a
        line per step in the log, or `"none"` to show nothing.
    :param every: Refreshes the panel or writes a log line every this many accepted steps. The
        progress bar ignores it.
    :returns: The observer, or `None` for `"none"`.
    :raises ValidationError: If `display` is not one of the names above.
    """
    if display == "panel":
        return LivePanelObserver(every=every)
    elif display == "bar":
        return ProgressObserver()
    elif display == "log":
        return LogObserver(every=every)
    elif display == "none":
        return None
    raise ValidationError(
        f"`display` must be one of {list(typing.get_args(Display))}, but is {display!r}."
    )


class LogObserver(RunObserver):
    """
    Writes run lifecycle and timestep progress to a Python logger.

    It logs the run's setup and outcome, accepted steps at the configured interval, and every
    rejected attempt. By default it uses the `bores.simulation.progress` logger at `INFO` level.
    """

    def __init__(
        self,
        *,
        every: Integer = 1,
        logger_: logging.Logger | None = None,
        level: int = logging.INFO,
    ) -> None:
        self.every = max(1, int(every))
        self.logger = logger_ or progress_logger
        self.level = level
        self.metrics: tuple[Metric, ...] = ()

    def on_run_start(self, info: RunInfo) -> None:
        self.metrics = info.metrics
        self.logger.log(
            self.level,
            f"Run starts: {info.n_active_cells} cells, components {', '.join(info.components)}, "
            f"{info.simulation_time:g} days.",
        )

    def on_step_accepted(self, report: StepReport) -> None:
        if report.step % self.every:
            return
        self.logger.log(
            self.level,
            f"step {report.step} day {report.time:g} dt {report.step_size:g} "
            f"newton {report.newton_iterations} cuts {report.cuts} "
            f"p {report.average_pressure:.1f} ({report.minimum_pressure:.1f}"
            f"-{report.maximum_pressure:.1f}) {format_duration(report.wall_time)}"
            + (f" {render_metrics(self.metrics, report.metrics)}" if report.metrics else ""),
        )

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.logger.log(
            self.level,
            f"step {report.step} cut: dt {report.step_size:g} -> {report.next_step_size:g} "
            f"({report.reason} after {report.newton_iterations} iterations, "
            f"worst cell {report.worst_cell})",
        )

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if error is not None:
            self.logger.log(logging.ERROR, f"Run failed: {error!r}")
        elif summary is not None:
            self.logger.log(
                self.level,
                f"Run done: {summary.steps} steps, {summary.rejections} cuts, "
                f"{summary.newton_iterations} Newton iterations, {format_duration(summary.wall_time)}.",
            )


class ProgressObserver(RunObserver):
    """
    Displays simulated-time progress in a terminal progress bar, with the step's figures on the
    line below it.

    The bar tracks elapsed simulation time, with its colour changing to yellow after a rejected
    step and red if the run fails, and keeps its width whatever the figures say. The line below it
    is cut to the width of the terminal and is cleared when the run ends, so that only the bar
    stays on the screen, followed by the final run statistics and any stop reason.
    """

    BAR_FORMAT = (
        "{desc} {percentage:3.0f}%|{bar}| {n:.1f}/{total:.0f} {unit} [{elapsed}<{remaining}]"
    )
    """The bar itself: the figures of the step are not part of it, so that they cannot narrow it."""

    STATUS_FORMAT = "{desc}"
    """The line below the bar, which says only what is set as its description."""

    def __init__(self, *, description: str = "Simulating") -> None:
        from tqdm import tqdm

        self.description = description
        self.bar: tqdm | None = None
        self.status: tqdm | None = None
        self.last_time = 0.0
        self.cuts = 0

    @staticmethod
    def fit_status(*, text: str, width: Integer) -> str:
        """
        Cuts the figures of a step to the width of the terminal.

        :param text: The figures on one line.
        :param width: Columns of the terminal.
        :returns: The text, with an ellipsis where it was cut, so that it never wraps.
        """
        return cut_note(text, limit=max(1, int(width) - 1))

    def on_run_start(self, info: RunInfo) -> None:
        from tqdm import tqdm

        self.bar = tqdm(
            total=float(info.simulation_time),
            desc=self.description,
            unit="day",
            bar_format=self.BAR_FORMAT,
            colour="green",
            dynamic_ncols=True,
            position=0,
        )
        self.status = tqdm(
            total=0,
            bar_format=self.STATUS_FORMAT,
            desc="",
            dynamic_ncols=True,
            position=1,
            leave=False,
        )

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.cuts += 1
        if self.bar is not None:
            self.bar.colour = "yellow"

    def on_step_accepted(self, report: StepReport) -> None:
        if self.bar is None:
            return
        self.bar.update(float(report.time - self.last_time))
        self.last_time = report.time
        if self.status is not None:
            figures = [
                f"step {report.step}",
                f"dt {report.step_size:.3g}d",
                f"newton {report.newton_iterations}",
                f"cuts {self.cuts}",
                f"p {report.average_pressure:.0f}",
                *(f"{name} {value:.4g}" for name, value in report.metrics.items()),
            ]
            width = shutil.get_terminal_size(fallback=(80, 24)).columns
            self.status.set_description_str(
                self.fit_status(text=" ".join(figures), width=width), refresh=False
            )

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if self.bar is None:
            return

        self.bar.colour = "red" if error is not None else "green"
        if self.status is not None:
            self.status.refresh()
            self.status.close()
        self.bar.refresh()
        self.bar.close()
        if summary is not None:
            reason = f", stopped: {summary.stop_reason}" if summary.stop_reason else ""
            print(
                f"{summary.steps} steps, {summary.rejections} cut, "
                f"{summary.newton_iterations} Newton iterations, "
                f"{format_duration(summary.wall_time)}{reason}"
            )
            if summary.profile is not None and summary.steps:
                print(summary.describe_profile())
        self.bar = None
        self.status = None
