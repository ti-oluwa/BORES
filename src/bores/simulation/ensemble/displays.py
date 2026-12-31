"""The displays of an ensemble: its log lines and its progress bar, and which one a name picks."""

from __future__ import annotations

import logging
import typing

from bores.errors import ValidationError
from bores.logs.utils import escape_control_characters
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.monitoring.displays import Display, progress_logger
from bores.simulation.monitoring.metrics import render_metrics
from bores.simulation.monitoring.reports import RunInfo
from bores.types import Integer, Number
from bores.utils import format_duration

if typing.TYPE_CHECKING:
    from bores.simulation.ensemble.results.base import (
        EnsembleSummary,
        MemberFailure,
        MemberResult,
    )
    from bores.simulation.monitoring.metrics import Metric

__all__ = [
    "EnsembleLogObserver",
    "EnsembleProgressObserver",
    "build_ensemble_display_observer",
    "describe_counts",
    "describe_result",
]


def build_ensemble_display_observer(
    display: Display, *, every: Integer = 1
) -> EnsembleObserver | None:
    """
    Builds the observer that shows an ensemble's progress.

    :param display: `"panel"` for a live table of the members, `"bar"` for one progress bar over
        them, `"log"` for lines in the log, or `"none"` to show nothing.
    :param every: For `"log"`, accepted steps of a member between two of its lines. The bar and the
        panel ignore it.
    :returns: The observer, or `None` for `"none"`.
    :raises ValidationError: If `display` is not one of the names above.
    """
    if display == "panel":
        from bores.simulation.ensemble.panel import EnsemblePanelObserver

        return EnsemblePanelObserver()
    elif display == "bar":
        return EnsembleProgressObserver()
    elif display == "log":
        return EnsembleLogObserver(every=every)
    elif display == "none":
        return None
    raise ValidationError(
        f"`display` must be one of {list(typing.get_args(Display))}, but is {display!r}."
    )


def describe_result(result: MemberResult) -> str:
    """
    Says in one line how a member ended.

    :param result: The member's result.
    :returns: Its status with the reason or the failure, and the work it took.
    """
    text = result.status.value
    if result.failure is not None:
        text += (
            f" ({result.failure.kind.value}: {escape_control_characters(result.failure.message)})"
        )
    elif result.reason:
        text += f" ({escape_control_characters(result.reason)})"
    if result.summary is not None:
        text += (
            f", {result.summary.steps} steps, {result.summary.rejections} cuts, "
            f"{result.summary.newton_iterations} Newton iterations"
        )
    return f"{text}, {format_duration(result.wall_time)}"


def describe_counts(summary: EnsembleSummary) -> str:
    """
    Says how many members ended in each way.

    :param summary: The ensemble's summary.
    :returns: Such as `"8 of 10 finished, 1 failed, 1 stopped"`, without the ways no member ended.
    """
    counts = [f"{len(summary.finished)} of {len(summary.member_ids)} finished"]
    for name, ids in (
        ("failed", summary.failed),
        ("stopped", summary.stopped),
        ("skipped", summary.skipped),
    ):
        if ids:
            counts.append(f"{len(ids)} {name}")
    return ", ".join(counts)


class EnsembleLogObserver(EnsembleObserver):
    """Writes the start, progress and end of every member to a Python logger, by the member's id.

    By default it uses the `bores.simulation.progress` logger at `INFO` level.
    """

    def __init__(
        self,
        *,
        every: Integer = 1,
        logger_: logging.Logger | None = None,
        level: int = logging.INFO,
    ) -> None:
        """
        :param every: Accepted steps of a member between two of its progress lines, at least.
        :param logger_: The logger to write to.
        :param level: Level of the lines. A failed member is logged as an error.
        """
        self.every = max(1, int(every))
        self.logger = logger_ or progress_logger
        self.level = level
        self.metrics: tuple[Metric, ...] = ()
        self.logged_steps: dict[str, Integer] = {}
        """The step each running member was last logged at."""
        self.is_compiling = False
        """Whether the pilot has not taken a step yet."""

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        self.metrics = info.metrics
        self.is_compiling = info.pilot
        resumed = f", {len(info.resumed_ids)} finished earlier" if info.resumed_ids else ""
        self.logger.log(
            self.level,
            f"Ensemble {info.name} starts: {len(info.member_ids)} members{resumed}, "
            f"{info.worker_count} at a time.",
        )

    def on_member_start(self, member: str, info: RunInfo) -> None:
        self.logged_steps[member] = 0
        self.logger.log(
            self.level,
            f"{member}: starts, {info.n_active_cells} cells, {info.simulation_time:g} days"
            + (
                ", compiling kernels if they are not cached (this can take minutes)"
                if self.is_compiling
                else ""
            ),
        )

    def on_member_progress(self, progress: MemberProgress) -> None:
        self.is_compiling = False
        report = progress.report
        if report.step - self.logged_steps.get(progress.member, 0) < self.every:
            return
        self.logged_steps[progress.member] = report.step
        self.logger.log(
            self.level,
            f"{progress.member}: step {report.step} day {report.time:g} dt {report.step_size:g} "
            f"newton {report.newton_iterations} cuts {progress.rejections} "
            f"p {report.average_pressure:.1f}"
            + (f" {render_metrics(self.metrics, report.metrics)}" if report.metrics else ""),
        )

    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        self.logged_steps.pop(member, None)
        self.logger.log(
            max(self.level, logging.WARNING),
            f"{member}: failed ({failure.kind.value}: {failure.message}), attempt {attempt} starts",
        )

    def on_member_end(self, result: MemberResult) -> None:
        self.logged_steps.pop(result.id, None)
        level = logging.ERROR if result.failure is not None else self.level
        self.logger.log(level, f"{result.id}: {describe_result(result)}")

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        self.logger.log(
            self.level,
            f"Ensemble {summary.name} done: {describe_counts(summary)}, "
            f"{format_duration(summary.wall_time)}.",
        )


class EnsembleProgressObserver(EnsembleObserver):
    """Displays one progress bar over the members, each counting for its share of simulated time.

    The bar turns yellow once a member has failed. It prints how the members ended when it closes.
    """

    BAR_FORMAT = (
        "{desc} {percentage:3.0f}%|{bar}| {n:.1f}/{total} [{elapsed}<{remaining}]{postfix}"
    )

    def __init__(self) -> None:
        from tqdm import tqdm

        self.bar: tqdm | None = None
        self.ended = 0
        """Members that have ended, those of an earlier run included."""
        self.failed = 0
        """Members that failed."""
        self.retried = 0
        """Times a member was started again after a failure."""
        self.simulation_times: dict[str, Number] = {}
        """Days each running member simulates."""
        self.fractions: dict[str, float] = {}
        """Share of its simulated time each running member has done."""
        self.is_compiling = False
        """Whether the pilot has not taken a step yet."""

    def draw(self) -> None:
        """Moves the bar to where the members are."""
        if self.bar is None:
            return
        self.bar.update(self.ended + sum(self.fractions.values()) - self.bar.n)
        postfix = f"running={len(self.simulation_times)}, failed={self.failed}"
        if self.retried:
            postfix += f", retried={self.retried}"
        if self.is_compiling:
            postfix += ", compiling"
        # Nothing else redraws the bar while the pilot compiles
        self.bar.set_postfix_str(postfix, refresh=self.is_compiling)

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        from tqdm import tqdm

        self.ended = len(info.resumed_ids)
        self.is_compiling = info.pilot
        self.bar = tqdm(
            total=len(info.member_ids),
            desc=info.name,
            bar_format=self.BAR_FORMAT,
            colour="green",
            dynamic_ncols=True,
        )
        self.draw()

    def on_member_start(self, member: str, info: RunInfo) -> None:
        self.simulation_times[member] = info.simulation_time
        self.fractions[member] = 0.0
        self.draw()

    def on_member_progress(self, progress: MemberProgress) -> None:
        self.is_compiling = False
        total = self.simulation_times.get(progress.member) or 1.0
        self.fractions[progress.member] = min(1.0, float(progress.report.time / total))
        self.draw()

    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        self.retried += 1
        self.simulation_times.pop(member, None)
        self.fractions.pop(member, None)
        self.draw()

    def on_member_end(self, result: MemberResult) -> None:
        self.simulation_times.pop(result.id, None)
        self.fractions.pop(result.id, None)
        self.ended += 1
        if result.failure is not None:
            self.failed += 1
            if self.bar is not None:
                self.bar.colour = "yellow"
        self.draw()

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        if self.bar is None:
            return
        if error is not None:
            self.bar.colour = "red"
        self.bar.refresh()
        self.bar.close()
        self.bar = None
        print(f"{describe_counts(summary)}, {format_duration(summary.wall_time)}")
