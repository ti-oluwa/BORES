"""The displays of an ensemble: its log lines, its progress bar and its panel."""

from __future__ import annotations

import logging
import time as clock
import typing

from bores.errors import ValidationError
from bores.logs.utils import escape_control_characters, format_duration
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.monitoring.displays import Display, progress_logger
from bores.simulation.monitoring.metrics import render_metrics
from bores.simulation.monitoring.panel import PANEL_PADDING
from bores.simulation.monitoring.reports import RunInfo
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.ensemble.results.base import (
        EnsembleSummary,
        MemberFailure,
        MemberResult,
    )
    from bores.simulation.monitoring.metrics import Metric

__all__ = [
    "EnsembleLogObserver",
    "EnsemblePanelObserver",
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


class EnsemblePanelObserver(EnsembleObserver):
    """Displays a live terminal table of the members: running ones first, then the last to end.

    It shows each running member's simulated time, step and metrics, how each ended member ended,
    and the totals. It is redrawn on a timer, not for every event, and stays visible afterwards.
    """

    REFRESH_PER_SECOND = 2
    """Times a second the panel is drawn."""

    def __init__(self, *, maximum_rows: Integer = 12) -> None:
        """
        :param maximum_rows: Members shown at once.
        """
        from rich.live import Live

        self.maximum_rows = max(1, int(maximum_rows))
        self.live: Live | None = None
        self.info: EnsembleInfo | None = None
        self.started = clock.perf_counter()
        self.running: dict[str, RunInfo] = {}
        """What the run of each running member is about."""
        self.progress: dict[str, MemberProgress] = {}
        """The latest step of each running member."""
        self.metric_values: dict[str, dict[str, Number]] = {}
        """The latest value of each metric of each running member."""
        self.results: dict[str, MemberResult] = {}
        """The members that ended, in the order they did."""
        self.retries: list[str] = []
        """A line for each time a member was started again, the last one shown."""
        self.is_compiling = False
        """Whether the pilot has not taken a step yet."""

    def draw(self) -> None:
        """Hands the panel its new content, which it draws at its next refresh."""
        if self.live is not None:
            self.live.update(self.render())

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        from rich.live import Live

        self.info = info
        self.is_compiling = info.pilot
        self.started = clock.perf_counter()
        self.live = Live(
            self.render(), refresh_per_second=self.REFRESH_PER_SECOND, transient=False
        )
        self.live.start()

    def on_member_start(self, member: str, info: RunInfo) -> None:
        self.running[member] = info
        self.progress.pop(member, None)
        self.metric_values[member] = {}
        self.draw()

    def on_member_progress(self, progress: MemberProgress) -> None:
        self.is_compiling = False
        self.progress[progress.member] = progress
        self.metric_values.setdefault(progress.member, {}).update(progress.report.metrics)
        self.draw()

    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        for values in (self.running, self.progress, self.metric_values):
            values.pop(member, None)
        self.retries.append(f"{member}: {failure.kind.value}, attempt {attempt} starts")
        self.draw()

    def on_member_end(self, result: MemberResult) -> None:
        for values in (self.running, self.progress, self.metric_values):
            values.pop(result.id, None)
        self.results[result.id] = result
        self.draw()

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        live, self.live = self.live, None
        if live is None:
            return
        try:
            live.update(self.render(summary=summary, error=error))
        finally:
            # Whatever happened to the drawing, its thread ends and the terminal is given back
            live.stop()

    def build_running_row(self, *, member: str, metrics: tuple[Metric, ...]) -> list[typing.Any]:
        """
        Builds the cells of a running member.

        :param member: Id of the member.
        :param metrics: The metrics shown, a column each.
        :returns: The cells, in the order of the table's columns.
        """
        from rich.progress_bar import ProgressBar

        progress = self.progress.get(member)
        if progress is None:
            return [
                member,
                "compiling" if self.is_compiling else "starting",
                *[""] * (5 + len(metrics)),
            ]
        report = progress.report
        total = float(self.running[member].simulation_time or 1.0)
        values = self.metric_values.get(member, {})
        return [
            member,
            ProgressBar(total=total, completed=float(report.time), width=20),
            f"{report.time:g}",
            f"{report.step}",
            f"{report.step_size:.3g}",
            f"{report.newton_iterations}",
            f"{progress.rejections}",
            *(one.render(values[one.name]) if one.name in values else "-" for one in metrics),
        ]

    def render(
        self, *, summary: EnsembleSummary | None = None, error: BaseException | None = None
    ) -> typing.Any:
        """
        Builds the panel from what was heard so far.

        :param summary: The ensemble's summary, once it has ended.
        :param error: What ended the ensemble early, if anything did.
        :returns: The `rich` renderable.
        """
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        info = self.info
        metrics = info.metrics if info is not None else ()
        table = Table(box=None, pad_edge=False)
        table.add_column("member", style="cyan")
        table.add_column("")
        for column in ("day", "step", "dt (day)", "newton", "cuts", *(m.name for m in metrics)):
            table.add_column(column, justify="right")

        running = list(self.running)[: self.maximum_rows]
        for member in running:
            table.add_row(*self.build_running_row(member=member, metrics=metrics))

        styles = {"finished": "green", "failed": "red"}
        room = self.maximum_rows - len(running)
        for result in list(self.results.values())[-room:] if room > 0 else []:
            status = Text(result.status.value, style=styles.get(result.status.value, "yellow"))
            reached = result.summary
            table.add_row(
                result.id,
                status,
                "",
                f"{reached.steps}" if reached is not None else "",
                "",
                f"{reached.newton_iterations}" if reached is not None else "",
                f"{reached.rejections}" if reached is not None else "",
            )

        total = len(info.member_ids) if info is not None else 0
        resumed = len(info.resumed_ids) if info is not None else 0
        ended = len(self.results) + resumed
        failures = [
            f"{result.id}: {result.failure.message}"
            for result in self.results.values()
            if result.failure is not None
        ]
        # The case of the pilot is built before it counts as running
        waiting = ", compiling" if self.is_compiling and summary is None else ""
        parts: list[typing.Any] = [
            Text(
                f"{ended} of {total} ended, {len(self.running)} running, {len(failures)} failed, "
                f"{format_duration(clock.perf_counter() - self.started)}{waiting}",
                style="bold",
            ),
            "",
            table,
        ]
        if failures:
            parts += ["", Text(failures[-1], style="red")]
        if self.retries:
            parts += [
                "",
                Text(f"{len(self.retries)} retried, last {self.retries[-1]}", style="yellow"),
            ]

        border = "cyan"
        if error is not None:
            border = "red"
        elif summary is not None:
            border = "yellow" if len(summary.finished) < total else "green"
        return Panel(
            Group(*parts),
            title=f"BORES · {info.name}" if info is not None else "BORES",
            subtitle=describe_counts(summary) if summary is not None else None,
            border_style=border,
            padding=PANEL_PADDING,
            expand=False,
        )
