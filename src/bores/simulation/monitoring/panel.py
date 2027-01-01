"""The live terminal panel of a run: its progress, the solver's health and the wells."""

from __future__ import annotations

import logging
import math
import threading
import time as clock
import typing

from bores.errors import ValidationError
from bores.logs.utils import warn_once
from bores.profiling import NUMBER_OF_SOLVER_PHASES, PHASE_LABELS
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.simulation.monitoring.safety import (
    cut_note,
    is_interactive,
    never_raises,
    render_safely,
    start_live,
    stop_live,
    write_line,
)
from bores.types import Integer, Number
from bores.utils import format_duration

if typing.TYPE_CHECKING:
    from rich.console import Console
    from rich.live import Live
    from rich.text import Text

    from bores.simulation.case.results import RunSummary

__all__ = ["PANEL_SECTIONS", "LivePanelObserver", "PanelSection"]

logger = logging.getLogger("bores.simulation.monitoring.panel")
"""Where the panel reports what it could not draw, once for each cause."""

DRAWS_PER_SECOND = 4
"""The default of `LivePanelObserver.draws_per_second`: how often the terminal is drawn. The panel
renders a step only if the last render is older than this allows: rendering takes 1 ms for a few
wells and 10 ms for hundreds, and nobody sees a step that the next one replaces within a quarter of
a second."""

LINE_INTERVAL = 5.0
"""The default of `LivePanelObserver.line_interval`: seconds between the lines the panel writes
where the output is no terminal and no notebook."""

NAME_LIMIT = 32
"""Most characters of a well's, a metric's or a component's name that the panel shows."""

BAR_WIDTH = 48
"""Columns of the progress bar, at most. It is narrower where the terminal is."""

MINIMUM_BAR_WIDTH = 12
"""Columns of the progress bar, at least."""

FRAME_WIDTH = 2
"""Columns the border of the panel takes."""

COLUMN_GAP = 2
"""Columns between the columns of a table."""

NEWTON_WARN_FRACTION = 0.5
"""The share of `NewtonOptions.maximum_newton_iterations` up to which a step's Newton iterations
are shown green."""

NEWTON_ALARM_FRACTION = 0.8
"""The share of `NewtonOptions.maximum_newton_iterations` up to which a step's Newton iterations
are shown yellow, and above which they are red."""

CUT_WARN_FRACTION = 0.5
"""The share of `Timer.maximum_rejections` up to which the consecutive cuts of a step are shown
green."""

CUT_ALARM_FRACTION = 0.8
"""The share of `Timer.maximum_rejections` up to which the consecutive cuts of a step are shown
yellow, and above which they are red."""

MINIMUM_SHARE_SHOWN = 0.01
"""The share of the solver's time below which a phase is left out of the live panel's time
section."""

RUN_SECTION = "run"
SETUP_SECTION = "setup"
SOLVER_SECTION = "solver"
CONVERGENCE_SECTION = "convergence"
RESERVOIR_SECTION = "reservoir"
TIME_SECTION = "time"
METRICS_SECTION = "metrics"
WELLS_SECTION = "wells"
CUTS_SECTION = "cuts"

PanelSection = typing.Literal[
    "run", "setup", "solver", "convergence", "reservoir", "time", "metrics", "wells", "cuts"
]
"""
The sections of the live panel: `"run"` (the progress bar with elapsed and remaining time),
`"setup"` (units, cells, wells and memory), `"solver"` (the step's Newton work and
cuts), `"convergence"` (CNV and mass balance by component), `"reservoir"` (pressures and changes),
`"time"` (where the solver's time goes, and the run's profile once it ends), `"metrics"` (the
run's metrics), `"wells"` (producers and injectors) and `"cuts"` (the last cut step).
"""

PANEL_SECTIONS: tuple[PanelSection, ...] = typing.get_args(PanelSection)
"""Every section of the live panel, in the order they are drawn: what the panel shows by default."""

PANEL_PADDING = (1, 3)
"""The default of `LivePanelObserver.padding`: blank lines above and below, and blank columns either
side, of the live panel's content."""


def format_or_dash(value: Number, spec: str) -> str:
    """
    Formats a number for the live panel, or a dash when there is none yet.

    A well that has not been solved, or is shut, has no pressure or rates, which the run reports
    as `NaN`.

    :param value: The number to show.
    :param spec: Format specification for a number, such as `",.1f"`.
    :returns: The formatted number, or `"-"` for `NaN`.
    """
    return "-" if value != value else format(value, spec)


def get_seconds_left(*, elapsed: Number, fraction: Number) -> Number:
    """
    Estimates how long a run has to go, from its pace so far.

    :param elapsed: Seconds the run has taken.
    :param fraction: The share of the simulated time done, from 0 to 1.
    :returns: The seconds, `0` where nothing is done yet.
    """
    return elapsed * (1.0 - fraction) / fraction if fraction > 0.0 else 0.0


def count_columns_that_fit(
    *,
    headers: typing.Sequence[str],
    rows: typing.Sequence[typing.Sequence[typing.Any]],
    width: Integer,
    required: Integer,
) -> Integer:
    """
    Counts the leading columns of a table that fit a width, so nothing is cut off at the edge of the
    terminal. The columns are kept in order, and the last ones are the first to go.

    :param headers: The header of each column.
    :param rows: The cells of each row, one for each column. A cell is text or a `rich` `Text`.
    :param width: Columns available to the table.
    :param required: Leading columns that are kept whatever the width.
    :returns: How many columns to keep, at least `required` and at most all.
    """
    used = 0
    for index, header in enumerate(headers):
        size = len(header)
        for row in rows:
            cell = row[index]
            size = max(size, len(getattr(cell, "plain", None) or str(cell)))
        used += size + (COLUMN_GAP if index else 0)
        if index >= required and used > width:
            return index
    return len(headers)


def get_tolerance_style(
    *, value: Number, tolerance: Number, relaxed_tolerance: Number = 0.0
) -> str:
    """
    Picks the colour of a convergence measure against the tolerances of the Newton options.

    :param value: The measure.
    :param tolerance: The tolerance it aims for, `0` if not known.
    :param relaxed_tolerance: The tolerance it is still accepted at, `0` if there is none.
    :returns: `"green"` where `value` is within `tolerance` (or the tolerance is not known),
        `"yellow"` where it is above it but within `relaxed_tolerance`, else `"red"`.
    """
    if tolerance <= 0.0 or value <= tolerance:
        return "green"
    if relaxed_tolerance > tolerance and value <= relaxed_tolerance:
        return "yellow"
    return "red"


def format_convergence_error(
    *, value: Number, tolerance: Number, relaxed_tolerance: Number = 0.0
) -> tuple[str, str]:
    """
    Formats a CNV error and picks its colour, saying so where only the relaxed rule accepts it.

    :param value: The CNV error.
    :param tolerance: The tolerance it aims for.
    :param relaxed_tolerance: The tolerance it is still accepted at, `0` if there is none.
    :returns: The text, with the relaxed limit in use where `value` is above `tolerance` and
        within it, and the colour of `get_tolerance_style`.
    """
    style = get_tolerance_style(
        value=value, tolerance=tolerance, relaxed_tolerance=relaxed_tolerance
    )
    text = f"{value:.2e}"
    if style == "yellow":
        text += f" (relaxed <= {relaxed_tolerance:g})"
    return text, style


def get_load_style(
    *, value: Number, limit: Number, warn_fraction: Number, alarm_fraction: Number
) -> str:
    """
    Picks the colour of a count of work against the limit the run allows for it.

    :param value: The count.
    :param limit: The most the run allows, `0` if not known.
    :param warn_fraction: The share of `limit` above which the count is yellow.
    :param alarm_fraction: The share of `limit` above which the count is red.
    :returns: `"dim"` for a count of zero, `"green"` where the limit is not known or the count is
        within `warn_fraction` of it, `"yellow"` up to `alarm_fraction` of it, else `"red"`.
    """
    if value <= 0:
        return "dim"
    if limit <= 0 or value <= warn_fraction * limit:
        return "green"
    if value <= alarm_fraction * limit:
        return "yellow"
    return "red"


def format_well_volume(value: Number, spec: str) -> Text | str:
    """
    Formats a well's rate or volume for the live panel, red where it runs against the well.

    A producer's volumes are positive when it produces and an injector's when it injects. A
    negative one is the well's connections flowing the other way (crossflow), so it is shown red.

    :param value: The rate or volume.
    :param spec: Format specification for a number.
    :returns: The text, a dash for `NaN`, in red when negative. A value that shows as zero is
        shown as a plain zero, so round-off such as `-1e-17` does not read as `-0.0` in red.
    """
    from rich.text import Text

    shown = format_or_dash(value, spec)
    if value != value:
        return shown
    if float(shown.replace(",", "")) == 0.0:
        return shown.lstrip("-")
    return Text(shown, style="red") if value < 0 else shown


class LivePanelObserver(RunObserver):
    """
    Displays a live terminal dashboard for simulation progress and solver diagnostics.

    The panel shows simulated-time progress and estimated time remaining, step work and cuts,
    component convergence, reservoir pressures, metrics, and optionally well reports. It is drawn
    on a timer, at most `draws_per_second` times a second, showing the latest step that is a
    multiple of `every`, and remains visible after the run, with its border indicating whether the
    run finished, stopped, or failed (an interrupt is a failure). Columns that do not fit the
    terminal are left out, the last ones first.

    Where the output is no terminal and no notebook, nothing updates in place: a line is written
    for the accepted steps, at most one every `line_interval` seconds, and the final panel at the
    end. Nothing in the panel raises: what cannot be drawn is logged once, and the run goes on.
    """

    def __init__(
        self,
        *,
        every: Integer = 1,
        sections: typing.Collection[PanelSection] | None = None,
        draws_per_second: Number = DRAWS_PER_SECOND,
        padding: tuple[Integer, Integer] = PANEL_PADDING,
        console: Console | None = None,
        line_interval: Number = LINE_INTERVAL,
    ) -> None:
        """
        :param every: The panel shows a step only every this many accepted steps, at least 1.
        :param sections: The sections to show, from `PANEL_SECTIONS`. `None` (the default) shows
            all. A section left out is not built, and the others close up around it.
        :param draws_per_second: The most times a second the terminal is drawn. The panel is also
            redrawn at this rate between steps while a step is slow, so its clock moves.
        :param padding: The blank space around the panel's content, as the lines above and below
            and the columns either side, `(vertical, horizontal)`, each at least 0.
        :param console: The `rich` console to draw to, `None` for the default one.
        :param line_interval: Seconds between two lines written where the output is no terminal.
        :raises ValidationError: If `draws_per_second` or `line_interval` is not positive, `padding`
            is not two whole numbers that are at least 0, or `sections` names a section that does
            not exist.
        """
        if not draws_per_second > 0:
            raise ValidationError(
                f"`draws_per_second` must be positive, not {draws_per_second!r}."
            )
        if not line_interval > 0:
            raise ValidationError(f"`line_interval` must be positive, not {line_interval!r}.")
        if len(padding) != 2 or any(int(value) != value or value < 0 for value in padding):
            raise ValidationError(
                f"`padding` must be two whole numbers that are at least 0, not {padding!r}."
            )

        chosen = PANEL_SECTIONS if sections is None else tuple(sections)
        unknown = [name for name in chosen if name not in PANEL_SECTIONS]
        if unknown:
            raise ValidationError(
                f"Unknown panel section(s) {unknown}. The sections are {list(PANEL_SECTIONS)}."
            )

        self.every = max(1, int(every))
        self.sections = frozenset(chosen)
        """The sections the panel shows."""
        self.padding = (int(padding[0]), int(padding[1]))
        """The blank lines above and below, and columns either side, of the panel's content."""
        self.draws_per_second = float(draws_per_second)
        """The most times a second the terminal is drawn."""
        self.console = console
        """The console drawn to, `None` for the default one."""
        self.line_interval = float(line_interval)
        """Seconds between two lines written where the output is no terminal."""
        self.lock = threading.RLock()
        """Held while the panel's state changes or is read: it is drawn from the thread of the
        `rich` live display, and updated from the thread of the run."""
        self.live: Live | None = None
        self.output: Console | None = None
        """The console of the current run, `None` before it starts."""
        self.is_interactive = True
        """Whether the console is a terminal or a notebook, where the panel updates in place."""
        self.info: RunInfo | None = None
        self.cuts = 0
        self.last_cut: RejectionReport | None = None
        self.last_report: StepReport | None = None
        """The latest accepted step."""
        self.shown: StepReport | None = None
        """The latest accepted step that is a multiple of `every`: the one the panel draws."""
        self.summary: RunSummary | None = None
        """What the run did, once it has ended."""
        self.error: BaseException | None = None
        """What ended the run early, if anything did."""
        self.metric_values: dict[str, tuple[Integer, Number]] = {}
        """The latest value of each metric and the step it was evaluated at."""
        self.newton_total = 0
        """Newton iterations of the accepted steps so far."""
        self.phase_seconds: list[Number] = [0.0] * NUMBER_OF_SOLVER_PHASES
        """Seconds of each solver phase over the accepted steps."""
        self.line_at: Number | None = None
        """When a line was last written, `None` before the first."""

    def get_elapsed(self) -> Number:
        """
        Reads the run's own seconds as of the latest accepted step, which is `RunSummary.wall_time`
        at that moment, so the panel, its remaining time and its closing line agree with the
        summary and the profile. The panel keeps no clock for the run.

        :returns: Seconds, `0` before the first step.
        """
        return 0.0 if self.last_report is None else self.last_report.run_time

    def now(self) -> Number:
        """
        Reads the panel's clock.

        :returns: Seconds from an arbitrary start.
        """
        return clock.perf_counter()

    def get_output(self) -> Console:
        """
        Finds the console the panel draws to.

        :returns: The console of the run, else the one given, else the default one.
        """
        from rich import get_console

        if self.output is not None:
            return self.output
        return self.console if self.console is not None else get_console()

    @never_raises(logger=logger, subject="live panel")
    def on_run_start(self, info: RunInfo) -> None:
        """
        Starts the live display.

        :param info: What the run is about.
        """
        with self.lock:
            previous, self.live = self.live, None

        if previous is not None:
            stop_live(live=previous, logger=logger, subject="live panel")

        with self.lock:
            self.info = info
            self.cuts = 0
            self.last_cut = None
            self.last_report = None
            self.shown = None
            self.summary = None
            self.error = None
            self.metric_values = {}
            self.newton_total = 0
            self.phase_seconds = [0.0] * NUMBER_OF_SOLVER_PHASES
            self.line_at = None
            self.output = None
            output = self.output = self.get_output()

        self.is_interactive = is_interactive(output)
        self.live = start_live(
            console=output,
            get_renderable=self.render_safely,
            refresh_per_second=self.draws_per_second,
            logger=logger,
            subject="live panel",
        )
        if self.live is None:
            # Nothing draws, so the lines are all that is shown
            self.is_interactive = False

    @never_raises(logger=logger, subject="live panel")
    def on_step_rejected(self, report: RejectionReport) -> None:
        """
        Counts a step that was cut.

        :param report: The attempt that failed, and why.
        """
        with self.lock:
            self.cuts += 1
            self.last_cut = report

    @never_raises(logger=logger, subject="live panel")
    def on_step_accepted(self, report: StepReport) -> None:
        """
        Takes in an accepted step, and writes a line for it where the output is no terminal.

        :param report: The step.
        """
        line = None
        with self.lock:
            self.last_report = report
            self.newton_total += report.newton_iterations
            if TIME_SECTION in self.sections and report.profile is not None:
                for phase, seconds in enumerate(report.profile.seconds):
                    self.phase_seconds[phase] += seconds

            for name, value in report.metrics.items():
                self.metric_values[name] = (report.step, value)

            if report.step % self.every != 0:
                return

            self.shown = report
            if not self.is_interactive:
                now = self.now()
                if self.line_at is None or now - self.line_at >= self.line_interval:
                    self.line_at = now
                    line = self.describe_progress()

        if line is not None:
            write_line(console=self.get_output(), text=line, logger=logger, subject="live panel")

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        """
        Draws the final panel and gives the terminal back, whatever happened to the drawing and
        to the run, an interrupt included.

        :param summary: What the run did, `None` if it ended before it could be summarized.
        :param error: What ended the run early, if anything did.
        """
        live = None
        try:
            with self.lock:
                self.summary = summary
                self.error = error
                self.shown = self.last_report
                live, self.live = self.live, None
        except Exception as failure:
            warn_once(logger, "end", "The live panel failed in on_run_end (%r).", failure)
        finally:
            if live is not None:
                # The last draw is the stop's own. Whatever happens to it, the thread of the
                # display ends and the terminal is given back
                stop_live(live=live, logger=logger, subject="live panel")

    def seconds_left(self) -> Number:
        """
        Estimates how long the run has to go. The caller holds the lock.

        :returns: The seconds, `0` where nothing is simulated yet.
        """
        info, report = self.info, self.last_report
        if info is None or report is None:
            return 0.0
        fraction = min(1.0, report.time / (info.simulation_time or 1.0))
        return get_seconds_left(elapsed=self.get_elapsed(), fraction=fraction)

    def describe_progress(self) -> str:
        """
        Says in one line where the run is. The caller holds the lock.

        :returns: Such as `"BORES step 12 day 30 of 100 (30%), dt 2.5, newton 4, cuts 1, ..."`.
        """
        info, report = self.info, self.last_report
        if info is None or report is None:
            return "BORES starting"

        total = info.simulation_time or 1.0
        return (
            f"BORES step {report.step} day {report.time:g} of {total:g} "
            f"({min(1.0, report.time / total):.0%}), dt {report.step_size:.3g}, "
            f"newton {report.newton_iterations}, cuts {self.cuts}, "
            f"mean P {report.average_pressure:.1f}, "
            f"elapsed {format_duration(self.get_elapsed())}, "
            f"left {format_duration(self.seconds_left())}"
        )

    def build_metrics_table(self, *, info: RunInfo, step: Integer) -> typing.Any | None:
        """
        Builds the table of the run's metrics, in the order they were configured.

        A metric that is not evaluated every step keeps its latest value, dimmed, with the step
        it was evaluated at; that column appears only while some value is not from this step.

        :param info: What the run is about, which lists the metrics.
        :param step: The step being shown.
        :returns: The table, or `None` when no metric has a value yet.
        """
        from rich.table import Table
        from rich.text import Text

        known = [
            (one, *self.metric_values[one.name])
            for one in info.metrics
            if one.name in self.metric_values
        ]
        if not known:
            return None

        stale = any(evaluated != step for _, evaluated, _ in known)
        table = Table(title="Metrics", title_justify="left", box=None, pad_edge=False)
        table.add_column("metric", style="cyan")
        table.add_column("value", justify="right")
        if stale:
            table.add_column("at step", justify="right", style="dim")

        for one, evaluated, value in known:
            shown = Text(
                cut_note(one.render(value), limit=NAME_LIMIT),
                style="dim" if evaluated != step else "",
            )
            table.add_row(
                Text(cut_note(one.name, limit=NAME_LIMIT)),
                shown,
                *([f"{evaluated}"] if stale else []),
            )
        return table

    def build_time_table(self) -> typing.Any | None:
        """
        Builds the table of where the solver's time has gone so far, as shares.

        :returns: The table, or `None` before any time is recorded.
        """
        from rich.table import Table

        total = sum(self.phase_seconds)
        if total <= 0.0:
            return None

        table = Table(title="Solver time", title_justify="left", box=None, pad_edge=False)
        shown = [
            (label, seconds / total)
            for label, seconds in zip(PHASE_LABELS, self.phase_seconds, strict=False)
            if seconds / total >= MINIMUM_SHARE_SHOWN
        ]
        for label, _ in shown:
            table.add_column(label.lower(), justify="right", style="cyan")
        table.add_row(*(f"{share:.0%}" for _, share in shown))
        return table

    def render_safely(self) -> typing.Any:
        """
        Builds the panel for the live display, which draws it from its own thread.

        :returns: The `rich` renderable. If the panel cannot be built, a line says so, and the
            reason is logged once.
        """

        def build() -> typing.Any:
            with self.lock:
                return self.render(self.shown, summary=self.summary, error=self.error)

        def describe() -> str:
            with self.lock:
                return self.describe_progress()

        return render_safely(build=build, fallback=describe, logger=logger, subject="live panel")

    def render(
        self,
        report: StepReport | None,
        *,
        summary: RunSummary | None = None,
        error: BaseException | None = None,
    ) -> typing.Any:
        """
        Builds the panel from what was heard so far.

        :param report: The step to show, `None` before the first.
        :param summary: What the run did, once it has ended.
        :param error: What ended the run early, if anything did.
        :returns: The `rich` renderable.
        """
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        with self.lock:
            info = self.info
            elapsed = self.get_elapsed()
            if report is None or info is None:
                return Panel(
                    Text("starting", style="dim"),
                    title="BORES",
                    border_style="cyan",
                    padding=self.padding,
                )

            shown = self.sections
            newton_options = info.runspec.newton_options
            timer = info.runspec.timer
            maximum_cuts = timer.maximum_rejections if timer is not None else 0
            tolerance = newton_options.newton_tolerance
            width = max(1, self.get_output().width - FRAME_WIDTH - 2 * self.padding[1])
            blocks: list[typing.Any] = []

            if RUN_SECTION in shown:
                total = info.simulation_time or 1.0
                fraction = min(1.0, report.time / total)
                remaining = get_seconds_left(elapsed=elapsed, fraction=fraction)
                said = (
                    f"{fraction:.0%}  day {report.time:g} of {total:g}  "
                    f"elapsed {format_duration(elapsed)}  "
                    f"left {format_duration(remaining)}"
                )
                beside = width - len(said) - 1
                bar = ProgressBar(
                    total=float(total),
                    completed=float(report.time),
                    width=min(BAR_WIDTH, max(MINIMUM_BAR_WIDTH, beside if beside > 0 else width)),
                )
                progress = Table.grid(padding=(0, 1))
                progress.add_column()
                if beside >= MINIMUM_BAR_WIDTH:
                    progress.add_column()
                    progress.add_row(bar, Text(said, style="bold"))
                else:
                    # Too narrow to put them side by side
                    progress.add_row(bar)
                    progress.add_row(Text(said, style="bold"))
                blocks.append(progress)

            if SETUP_SECTION in shown:
                setup = Table(title="Run", title_justify="left", box=None, pad_edge=False)
                headers = ("units", "cells", "active", "wells", "memory", "CNV tol.")
                cells = (
                    cut_note(info.unit_system, limit=NAME_LIMIT) or "-",
                    f"{info.n_cells:,}",
                    f"{info.n_active_cells:,}",
                    f"{info.n_wells}",
                    f"{info.workspace_bytes / 2**20:,.0f} MiB",
                    f"{tolerance:g}",
                )
                kept = count_columns_that_fit(
                    headers=headers, rows=[cells], width=width, required=2
                )
                for column in headers[:kept]:
                    setup.add_column(column, justify="right", style="cyan")
                setup.add_row(*cells[:kept])
                blocks.append(setup)

            if SOLVER_SECTION in shown:
                # How hard Newton worked against its iteration limit
                work_style = get_load_style(
                    value=report.newton_iterations,
                    limit=newton_options.maximum_newton_iterations,
                    warn_fraction=NEWTON_WARN_FRACTION,
                    alarm_fraction=NEWTON_ALARM_FRACTION,
                )
                # The step's consecutive cuts against the number the timer allows before it gives up
                cut_style = get_load_style(
                    value=report.cuts,
                    limit=maximum_cuts,
                    warn_fraction=CUT_WARN_FRACTION,
                    alarm_fraction=CUT_ALARM_FRACTION,
                )
                solver = Table(title="Solver", title_justify="left", box=None, pad_edge=False)
                headers = (
                    "step",
                    "dt (day)",
                    "newton",
                    "newton total",
                    "per step",
                    "switches",
                    "cuts",
                    "total cuts",
                    "last step",
                )
                cells = (
                    f"{report.step}",
                    f"{report.step_size:.3g}",
                    Text(f"{report.newton_iterations}", style=work_style),
                    f"{self.newton_total}",
                    f"{self.newton_total / max(report.step, 1):.1f}",
                    f"{report.switches}",
                    Text(
                        f"{report.cuts}/{maximum_cuts}" if maximum_cuts else f"{report.cuts}",
                        style=cut_style,
                    ),
                    Text(f"{self.cuts}", style="yellow" if self.cuts else "dim"),
                    format_duration(report.wall_time),
                )
                kept = count_columns_that_fit(
                    headers=headers, rows=[cells], width=width, required=3
                )
                for column in headers[:kept]:
                    solver.add_column(column, justify="right", style="cyan")
                solver.add_row(*cells[:kept])
                blocks.append(solver)

            if CONVERGENCE_SECTION in shown:
                convergence = Table(
                    title="Convergence", title_justify="left", box=None, pad_edge=False
                )
                convergence.add_column("component", style="cyan")
                convergence.add_column("CNV", justify="right")
                convergence.add_column("mass balance", justify="right")
                for name, cnv, balance in zip(
                    info.components, report.cnv, report.mass_balance, strict=False
                ):
                    convergence.add_row(
                        Text(cut_note(name, limit=NAME_LIMIT)),
                        Text(
                            *format_convergence_error(
                                value=cnv,
                                tolerance=tolerance,
                                relaxed_tolerance=newton_options.relaxed_newton_tolerance or 0.0,
                            )
                        ),
                        Text(
                            f"{balance:.2e}",
                            style=get_tolerance_style(
                                value=balance,
                                tolerance=newton_options.mass_balance_tolerance or tolerance,
                            ),
                        ),
                    )
                blocks.append(convergence)

            if RESERVOIR_SECTION in shown:
                unit = (
                    f" ({cut_note(info.pressure_unit, limit=NAME_LIMIT)})"
                    if info.pressure_unit
                    else ""
                )
                reservoir = Table(
                    title=f"Reservoir{unit}", title_justify="left", box=None, pad_edge=False
                )
                headers = ("mean P", "min P", "max P", "max dP", "max dS")
                cells = (
                    f"{report.average_pressure:.1f}",
                    f"{report.minimum_pressure:.1f}",
                    f"{report.maximum_pressure:.1f}",
                    f"{report.maximum_pressure_change:.3g}",
                    f"{report.maximum_saturation_change:.3g}",
                )
                kept = count_columns_that_fit(
                    headers=headers, rows=[cells], width=width, required=3
                )
                for column in headers[:kept]:
                    reservoir.add_column(column, justify="right", style="cyan")
                reservoir.add_row(*cells[:kept])
                blocks.append(reservoir)

            if TIME_SECTION in shown:
                time_table = self.build_time_table()
                if time_table is not None:
                    blocks.append(time_table)

            if METRICS_SECTION in shown:
                metrics = self.build_metrics_table(info=info, step=report.step)
                if metrics is not None:
                    blocks.append(metrics)

            if WELLS_SECTION in shown and report.wells:
                for title, style, injectors in (
                    ("Producers", "green", False),
                    ("Injectors", "blue", True),
                ):
                    group = [well for well in report.wells if well.is_injector == injectors]
                    if not group:
                        continue
                    # Wells that are flowing come first, in the deck's order
                    group.sort(key=lambda well: math.isnan(well.bottom_hole_pressure))
                    wells = Table(
                        title=Text(f"{title} ({len(group)})", style=f"bold {style}"),
                        title_justify="left",
                        box=None,
                        pad_edge=False,
                    )
                    headers = (
                        "well",
                        "BHP",
                        "oil",
                        "water",
                        "gas",
                        "cum. oil",
                        "cum. water",
                        "cum. gas",
                    )
                    rows = [
                        (
                            Text(cut_note(well.name, limit=NAME_LIMIT)),
                            format_or_dash(well.bottom_hole_pressure, ".1f"),
                            *(
                                format_well_volume(value, spec)
                                for value, spec in (
                                    (well.oil_rate, ",.1f"),
                                    (well.water_rate, ",.1f"),
                                    (well.gas_rate, ",.0f"),
                                    (well.cumulative_oil, ",.0f"),
                                    (well.cumulative_water, ",.0f"),
                                    (well.cumulative_gas, ",.0f"),
                                )
                            ),
                        )
                        for well in group
                    ]
                    kept = count_columns_that_fit(
                        headers=headers, rows=rows, width=width, required=2
                    )
                    wells.add_column(headers[0], style=f"bold {style}")
                    for column in headers[1:kept]:
                        wells.add_column(column, justify="right")

                    for row in rows:
                        wells.add_row(*row[:kept])
                    blocks.append(wells)

            if CUTS_SECTION in shown and self.last_cut is not None:
                blocks.append(
                    Text(
                        f"last cut: step {self.last_cut.step} "
                        f"{cut_note(self.last_cut.reason, limit=NAME_LIMIT)} "
                        f"at dt {self.last_cut.step_size:.3g}",
                        style="yellow",
                    )
                )

            if (
                TIME_SECTION in shown
                and summary is not None
                and summary.profile is not None
                and summary.steps
            ):
                blocks.append(Text(summary.describe_profile(), style="dim"))

            # One blank line between the blocks that are shown, none above the first
            parts: list[typing.Any] = []
            for block in blocks:
                if parts:
                    parts.append("")
                parts.append(block)

            border, subtitle = "cyan", f"{info.n_active_cells} active cells"
            if error is not None:
                border, subtitle = "red", f"failed: {type(error).__name__}"
            elif summary is not None:
                if summary.stop_reason or summary.stopped_by_schedule:
                    reason = cut_note(summary.stop_reason) or "by the schedule"
                    border, subtitle = "yellow", f"stopped: {reason}"
                else:
                    border, subtitle = (
                        "green",
                        f"finished in {format_duration(summary.wall_time)}",
                    )
            return Panel(
                Group(*parts),
                title=f"BORES · {cut_note(info.title)}" if info.title else "BORES",
                subtitle=subtitle,
                border_style=border,
                padding=self.padding,
                expand=False,
            )
