"""
Watching a run: what each step did, as data, and ready-made ways to look at it.

The run loop (`bores.simulation.run.run`) reports to *observers*. It never draws anything itself,
so a headless run, a notebook, a terminal and a test all watch the same events:

- `on_run_start(RunInfo)` once, before the first step;
- `on_step_accepted(StepReport)` after every accepted step;
- `on_step_rejected(RejectionReport)` after every step the solver or the timer cut;
- `on_run_end(RunSummary, error)` once, also when the run fails or its generator is closed.

A report is frozen data (numbers, tuples, names), so an observer can keep it, send it elsewhere or
write it out. An observer that raises is reported once in the log and then dropped, so a broken
display never ends a simulation.

Ready-made observers: `HistoryObserver` keeps every report and turns them into tables,
`LogObserver` writes a line per step, `ProgressObserver` is a progress bar over the simulated time
and `LivePanelObserver` is a live terminal panel with the solver's health and the wells.

An ensemble is watched through an `EnsembleObserver`. It hears of the start and the end of every
member and, a few times a second at most, of the latest step of each running one.
`EnsembleLogObserver`, `EnsembleProgressObserver` and `EnsemblePanelObserver` are the ensemble's
log, bar and panel.
"""

from __future__ import annotations

import logging
import math
import time as clock
import typing

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.logs.utils import format_duration
from bores.simulation.metrics import render_metrics
from bores.types import Boolean, Integer, Number

if typing.TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from rich.text import Text

    from bores.simulation.ensemble import EnsembleSummary, MemberResult
    from bores.simulation.metrics import Metric
    from bores.simulation.run import RunSummary

logger = logging.getLogger(__name__)
PANEL_PADDING = (1, 3)
"""Blank lines above and below, and blank columns either side, of the live panel's content."""

progress_logger = logging.getLogger("bores.simulation.progress")
"""Where `LogObserver` writes, so a route can take the progress lines apart from the rest."""

__all__ = [
    "Display",
    "EnsembleInfo",
    "EnsembleLogObserver",
    "EnsembleObserver",
    "EnsemblePanelObserver",
    "EnsembleProgressObserver",
    "HistoryObserver",
    "LivePanelObserver",
    "LogObserver",
    "MemberProgress",
    "ProgressObserver",
    "RejectionReport",
    "RunInfo",
    "RunObserver",
    "StepReport",
    "WellReport",
    "build_display_observer",
    "build_ensemble_display_observer",
    "notify",
]

Display = typing.Literal["panel", "bar", "log", "none"]
"""The ways a run can show its progress."""

COMPONENTS = ("oil", "water", "gas")
"""The order of the entries of `StepReport.cnv` and `mass_balance`, for the phases present."""


@attrs.frozen
class RunInfo:
    """Describes the simulation passed to an observer when a run starts.

    It includes the target duration, grid and active-cell sizes, solved components, state precision,
    Newton tolerance, solver workspace size, and configured metrics. The duration is in days; the
    solve itself uses double precision regardless of the precision used for yielded states.
    """

    simulation_time: Number
    """Time the run ends at, in days."""

    n_cells: Integer
    """Cells of the grid."""

    n_active_cells: Integer
    """Cells the solver solves for."""

    components: tuple[str, ...]
    """The components solved for, in the order of the equations (`"oil"`, `"water"`, `"gas"`)."""

    precision: str
    """Name of the precision of the states the run yields (the solve itself is double)."""

    newton_tolerance: Number = 0.0
    """The tolerance the convergence measures are held to, `0` if not given."""

    workspace_bytes: Integer = 0
    """Bytes of the arrays the solver holds for the run."""

    metrics: tuple[Metric, ...] = ()
    """The metrics recorded at every accepted step, for their units and formats."""

    title: str = ""
    """The case's title, shown in the live panel's header. Empty if the case has none."""

    unit_system: str = ""
    """Name of the unit system of the model (`"field"`, `"metric"`, ...). Empty if not given."""

    pressure_unit: str = ""
    """The unit pressures are reported in. Empty if not given."""

    n_wells: Integer = 0
    """Wells of the run."""

    run_id: str = ""
    """The run's id (`RunHandle.id`), to tell runs apart. Empty if not given."""


@attrs.frozen
class WellReport:
    """Reports one well's pressures and surface volumes at the end of an accepted step.

    Rates and cumulative volumes use the model's surface units and follow the well's production or
    injection direction. Cumulative volumes are counted from the start of the run; bottom-hole
    pressure is `NaN` when the well is not flowing.
    """

    name: str
    """The well's name."""

    bottom_hole_pressure: Number
    """Bottom-hole pressure, `NaN` for a well that is not flowing."""

    oil_rate: Number
    """Surface oil rate in the model's units, of the production or the injection."""

    water_rate: Number
    """Surface water rate."""

    gas_rate: Number
    """Surface gas rate."""

    cumulative_oil: Number
    """Surface oil volume the well has produced or injected since the run started."""

    cumulative_water: Number
    """Surface water volume since the run started."""

    cumulative_gas: Number
    """Surface gas volume since the run started."""

    is_injector: Boolean = False
    """Whether the well is an injector. A negative rate or volume is then fluid that came out of
    the reservoir through an injector (crossflow), and for a producer, fluid that went in."""


@attrs.frozen
class StepReport:
    """Summarizes one timestep accepted by the solver.

    Times and step sizes are in days. The report includes the step's work and pressure/saturation
    changes, convergence and mass-balance measures per component, well values, and any metrics
    recorded for that step. Its wall time includes any cut attempts before acceptance.
    """

    step: Integer
    """Accepted steps so far, this one included."""

    time: Number
    """Time at the end of the step, in days."""

    step_size: Number
    """Size of the step, in days."""

    cuts: Integer
    """Times the step was cut before it was accepted."""

    newton_iterations: Integer
    """Linear solves the step took."""

    switches: Integer
    """Cells that changed primary variable during the step."""

    maximum_pressure_change: Number
    """Largest pressure change of any cell over the step."""

    maximum_saturation_change: Number
    """Largest saturation change of any cell in any iteration."""

    cnv: tuple[Number, ...]
    """Largest `dt |R| / PV` of the converged state, per component."""

    mass_balance: tuple[Number, ...]
    """`dt |sum R| / sum PV` of the converged state, per component."""

    worst_cell: Integer | None
    """The cell with the largest convergence error, `None` if it is not defined."""

    average_pressure: Number
    """Mean pressure of the active cells."""

    minimum_pressure: Number
    """Lowest cell pressure."""

    maximum_pressure: Number
    """Highest cell pressure."""

    wall_time: Number
    """Seconds the step took, its cuts included."""

    wells: tuple[WellReport, ...] = ()
    """The wells' bottom-hole pressures, empty without wells."""

    metrics: typing.Mapping[str, Number] = attrs.field(factory=dict)
    """The value of each metric due at this step (see `bores.simulation.metrics`)."""


@attrs.frozen
class RejectionReport:
    """Describes a timestep attempt the solver rejected before retrying with a smaller step.

    `time` is the start time, `step_size` is the rejected size, and `next_step_size` is the retry
    size; both sizes and the time are in days. The report also identifies the failure reason and
    the convergence error at which the attempt stopped.
    """

    step: Integer
    """The step that was being attempted: accepted steps so far plus one."""

    time: Number
    """Time the step started from, in days."""

    step_size: Number
    """The size that failed."""

    next_step_size: Number
    """The size it will be tried with next."""

    reason: str
    """Why it failed: the name of a `NewtonFailure`, or `"STEP_LIMIT"`."""

    newton_iterations: Integer
    """Linear solves the step took."""

    cnv: tuple[Number, ...]
    """Convergence error where the attempt stopped, per component."""

    worst_cell: Integer | None
    """The grid cell with the largest convergence error, `None` if it is not defined."""


class RunObserver:
    """Base class for receiving progress reports from a simulation run.

    Override the hooks of interest: they are called at run start, after accepted or rejected steps,
    and when the run ends. All hooks are no-ops by default. An observer instance is used by one run
    at a time; if a hook raises, the run logs the error and drops that observer.
    """

    def on_run_start(self, info: RunInfo) -> None:
        """Called once before the first step."""

    def on_step_accepted(self, report: StepReport) -> None:
        """Called after every accepted step."""

    def on_step_rejected(self, report: RejectionReport) -> None:
        """Called after every cut step."""

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        """
        Called once when the run ends.

        :param summary: What the run did, `None` if it ended before it could be summarized.
        :param error: The exception that ended the run, `None` if it did not fail.
        """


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


def notify(
    observers: list[RunObserver] | list[EnsembleObserver],
    hook: str,
    *arguments: typing.Any,
    raising: bool = False,
) -> None:
    """
    Calls `hook` of every observer. An observer that raises is logged once and removed from
    `observers`, so the run goes on without it.

    :param observers: The live observers, edited in place.
    :param hook: Name of the hook, such as `"on_step_accepted"`.
    :param arguments: What to hand each hook.
    :param raising: Let the error of an observer through, for a test of an observer.
    """
    for observer in tuple(observers):
        try:
            getattr(observer, hook)(*arguments)
        except Exception:
            if raising:
                raise
            logger.exception(
                f"Observer {type(observer).__name__} failed in {hook} and is dropped from the run."
            )
            observers.remove(observer)  # type: ignore[arg-type]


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


class LogObserver(RunObserver):
    """Writes run lifecycle and timestep progress to a Python logger.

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
            f"{info.simulation_time:g} days, {info.precision} states.",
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
    """Displays simulated-time progress and a compact summary in a terminal progress bar.

    The bar tracks elapsed simulation time, with its colour changing to yellow after a rejected
    step and red if the run fails. It closes when the run ends and prints the final run statistics
    and any stop reason.
    """

    BAR_FORMAT = (
        "{desc} {percentage:3.0f}%|{bar}| {n:.1f}/{total:.0f} {unit} "
        "[{elapsed}<{remaining}]{postfix}"
    )

    def __init__(self, *, description: str = "Simulating") -> None:
        from tqdm import tqdm

        self.description = description
        self.bar: tqdm | None = None
        self.last_time = 0.0
        self.cuts = 0

    def on_run_start(self, info: RunInfo) -> None:
        from tqdm import tqdm

        self.bar = tqdm(
            total=float(info.simulation_time),
            desc=self.description,
            unit="day",
            bar_format=self.BAR_FORMAT,
            colour="green",
            dynamic_ncols=True,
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
        self.bar.set_postfix(
            step=report.step,
            dt=f"{report.step_size:.3g}d",
            newton=report.newton_iterations,
            cuts=self.cuts,
            p=f"{report.average_pressure:.0f}",
            **{name: f"{value:.4g}" for name, value in report.metrics.items()},  # type: ignore[arg-type]
            refresh=False,
        )

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if self.bar is None:
            return
        self.bar.colour = "red" if error is not None else "green"
        self.bar.refresh()
        self.bar.close()
        if summary is not None:
            reason = f", stopped: {summary.stop_reason}" if summary.stop_reason else ""
            print(
                f"{summary.steps} steps, {summary.rejections} cut, "
                f"{summary.newton_iterations} Newton iterations, "
                f"{format_duration(summary.wall_time)}{reason}"
            )
        self.bar = None


class LivePanelObserver(RunObserver):
    """Displays a live terminal dashboard for simulation progress and solver diagnostics.

    The panel shows simulated-time progress and estimated time remaining, step work and cuts,
    component convergence, reservoir pressures, metrics, and optionally well reports. It refreshes
    every `every` accepted steps and remains visible after the run, with its border indicating
    whether the run finished, stopped, or failed.
    """

    def __init__(self, *, every: Integer = 1, show_wells: bool = True) -> None:
        from rich.live import Live

        self.every = max(1, int(every))
        self.show_wells = show_wells
        self.live: Live | None = None
        self.info: RunInfo | None = None
        self.cuts = 0
        self.started = clock.perf_counter()
        self.last_cut: RejectionReport | None = None
        self.last_report: StepReport | None = None
        self.metric_values: dict[str, tuple[Integer, Number]] = {}
        """The latest value of each metric and the step it was evaluated at."""
        self.newton_total = 0
        """Newton iterations of the accepted steps so far."""

    def on_run_start(self, info: RunInfo) -> None:
        from rich.live import Live

        self.info = info
        self.metric_values = {}
        self.newton_total = 0
        self.started = clock.perf_counter()
        self.live = Live(self.render(None), refresh_per_second=4, transient=False)
        self.live.start()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.cuts += 1
        self.last_cut = report

    def on_step_accepted(self, report: StepReport) -> None:
        self.last_report = report
        self.newton_total += report.newton_iterations
        for name, value in report.metrics.items():
            self.metric_values[name] = (report.step, value)
        if self.live is not None and report.step % self.every == 0:
            self.live.update(self.render(report))

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if self.live is not None:
            self.live.update(self.render(self.last_report, summary=summary, error=error))
            self.live.stop()
            self.live = None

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
            shown = Text(one.render(value), style="dim" if evaluated != step else "")
            table.add_row(one.name, shown, *([f"{evaluated}"] if stale else []))
        return table

    def render(
        self,
        report: StepReport | None,
        *,
        summary: RunSummary | None = None,
        error: BaseException | None = None,
    ) -> typing.Any:
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        info = self.info
        elapsed = clock.perf_counter() - self.started
        if report is None or info is None:
            return Panel(
                Text("starting", style="dim"),
                title="BORES",
                border_style="cyan",
                padding=PANEL_PADDING,
            )

        total = info.simulation_time or 1.0
        fraction = min(1.0, report.time / total)
        remaining = elapsed * (1.0 - fraction) / fraction if fraction > 0.0 else 0.0
        bar = ProgressBar(total=float(total), completed=float(report.time), width=48)
        progress = Table.grid(padding=(0, 1))
        progress.add_column()
        progress.add_column()
        progress.add_row(
            bar,
            Text(
                f"{fraction:.0%}  day {report.time:g} of {total:g}  "
                f"elapsed {format_duration(elapsed)}  "
                f"left {format_duration(remaining)}",
                style="bold",
            ),
        )

        # How hard Newton worked: green is easy, red is a step that nearly failed
        work_style = (
            "green"
            if report.newton_iterations <= 4
            else "yellow"
            if report.newton_iterations <= 7
            else "red"
        )
        solver = Table(title="Solver", title_justify="left", box=None, pad_edge=False)
        for column in (
            "step",
            "dt (day)",
            "newton",
            "newton total",
            "per step",
            "switches",
            "cuts",
            "last step",
        ):
            solver.add_column(column, justify="right", style="cyan")

        solver.add_row(
            f"{report.step}",
            f"{report.step_size:.3g}",
            Text(f"{report.newton_iterations}", style=work_style),
            f"{self.newton_total}",
            f"{self.newton_total / max(report.step, 1):.1f}",
            f"{report.switches}",
            Text(f"{self.cuts}", style="yellow" if self.cuts else "dim"),
            format_duration(report.wall_time),
        )

        tolerance = info.newton_tolerance
        convergence = Table(title="Convergence", title_justify="left", box=None, pad_edge=False)
        convergence.add_column("component", style="cyan")
        convergence.add_column("CNV", justify="right")
        convergence.add_column("mass balance", justify="right")
        for name, cnv, balance in zip(
            info.components, report.cnv, report.mass_balance, strict=False
        ):
            met = tolerance <= 0.0 or cnv <= tolerance
            convergence.add_row(
                name,
                Text(f"{cnv:.2e}", style="green" if met else "red"),
                f"{balance:.2e}",
            )

        unit = f" ({info.pressure_unit})" if info.pressure_unit else ""
        reservoir = Table(title=f"Reservoir{unit}", title_justify="left", box=None, pad_edge=False)
        for column in ("mean P", "min P", "max P", "max dP", "max dS"):
            reservoir.add_column(column, justify="right", style="cyan")
        reservoir.add_row(
            f"{report.average_pressure:.1f}",
            f"{report.minimum_pressure:.1f}",
            f"{report.maximum_pressure:.1f}",
            f"{report.maximum_pressure_change:.3g}",
            f"{report.maximum_saturation_change:.3g}",
        )

        setup = Table(title="Run", title_justify="left", box=None, pad_edge=False)
        for column in ("units", "cells", "active", "wells", "precision", "memory", "CNV tol"):
            setup.add_column(column, justify="right", style="cyan")
        setup.add_row(
            info.unit_system or "-",
            f"{info.n_cells:,}",
            f"{info.n_active_cells:,}",
            f"{info.n_wells}",
            info.precision,
            f"{info.workspace_bytes / 2**20:,.0f} MiB",
            f"{info.newton_tolerance:g}" if info.newton_tolerance else "-",
        )

        parts: list[typing.Any] = [progress, "", setup, "", solver, "", convergence, "", reservoir]
        metrics = self.build_metrics_table(info=info, step=report.step)
        if metrics is not None:
            parts += ["", metrics]

        if self.show_wells and report.wells:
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
                wells.add_column("well", style=f"bold {style}")
                for column in ("BHP", "oil", "water", "gas", "cum oil", "cum water", "cum gas"):
                    wells.add_column(column, justify="right")
                for well in group:
                    wells.add_row(
                        well.name,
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
                parts += ["", wells]

        if self.last_cut is not None:
            parts += [
                "",
                Text(
                    f"last cut: step {self.last_cut.step} {self.last_cut.reason} "
                    f"at dt {self.last_cut.step_size:.3g}",
                    style="yellow",
                ),
            ]

        border, subtitle = "cyan", f"{info.n_active_cells} active cells, {info.precision}"
        if error is not None:
            border, subtitle = "red", f"failed: {type(error).__name__}"
        elif summary is not None:
            if summary.stop_reason or summary.stopped_by_schedule:
                border, subtitle = "yellow", f"stopped: {summary.stop_reason or 'by the schedule'}"
            else:
                border, subtitle = (
                    "green",
                    f"finished in {format_duration(summary.wall_time)}",
                )
        return Panel(
            Group(*parts),
            title=f"BORES · {info.title}" if info.title else "BORES",
            subtitle=subtitle,
            border_style=border,
            padding=PANEL_PADDING,
            expand=False,
        )


@attrs.frozen(kw_only=True)
class EnsembleInfo:
    """Describes an ensemble to an observer when it starts."""

    name: str
    """The ensemble's name, the first part of every member's run id."""

    member_ids: tuple[str, ...]
    """Ids of the members, in the order they were given."""

    resumed_ids: tuple[str, ...] = ()
    """Ids of the members an earlier run of the ensemble finished, which are not run again."""

    executor: str = "serial"
    """What runs the members, `"serial"` or `"process"`."""

    worker_count: Integer = 1
    """Members that may run at once."""

    thread_count: Integer | None = None
    """Threads each member may use, `None` for no limit of the ensemble's own."""

    metrics: tuple[Metric, ...] = ()
    """The metrics recorded for every member, for their units and formats."""

    pilot: bool = False
    """Whether the first member runs alone until its first step. It may be compiling kernels until
    then, which takes many minutes with an empty cache."""

    directory: Path | None = None
    """The results directory, `None` for a temporary one."""


@attrs.frozen(kw_only=True)
class MemberProgress:
    """The latest accepted step of a running member."""

    member: str
    """Id of the member."""

    report: StepReport
    """The step, with the metrics due at it."""

    rejections: Integer = 0
    """Steps cut so far, counting those between two progress reports."""

    last_rejection: RejectionReport | None = None
    """The last cut step, `None` if none was."""


class EnsembleObserver:
    """Base class for watching an ensemble. Override the hooks of interest.

    An observer lives in the process that iterates over the ensemble, whatever runs the members, so
    it is never pickled. A member's hooks come in the order start, progress, end, but members are
    not ordered among each other. A member that is tried again after a failure starts again. If a
    hook raises, the error is logged and the observer is dropped.
    """

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        """Called once before the first member."""

    def on_member_start(self, member: str, info: RunInfo) -> None:
        """
        Called when a member's case is built and its run starts.

        :param member: Id of the member.
        :param info: What its run is about.
        """

    def on_member_progress(self, progress: MemberProgress) -> None:
        """Called with a member's latest step, at most once per `Ensemble.progress_interval`. The
        steps in between are left out. Its last step always arrives before its end."""

    def on_member_end(self, result: MemberResult) -> None:
        """Called once for every member that ends, also for one that failed or never started. Not
        called for a member that an earlier run finished."""

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        """
        Called once when the ensemble ends.

        :param summary: What the members did.
        :param error: The exception that ended the ensemble early, `None` if none did.
        """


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
        text += f" ({result.failure.kind.value}: {result.failure.message})"
    elif result.reason:
        text += f" ({result.reason})"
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

    def on_member_end(self, result: MemberResult) -> None:
        for values in (self.running, self.progress, self.metric_values):
            values.pop(result.id, None)
        self.results[result.id] = result
        self.draw()

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        if self.live is not None:
            self.live.update(self.render(summary=summary, error=error))
            self.live.stop()
            self.live = None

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
