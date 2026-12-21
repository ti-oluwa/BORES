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
"""

from __future__ import annotations

import logging
import time as clock
import typing

import attrs
import numpy as np

from bores.simulation.metrics import render_metrics
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    import pandas as pd

    from bores.simulation.case import SimulationCase
    from bores.simulation.metrics import Metric
    from bores.simulation.options import NewtonOptions
    from bores.simulation.run import RunSummary, RunUpdate, YieldStates

logger = logging.getLogger(__name__)
progress_logger = logging.getLogger("bores.simulation.progress")
"""Where `LogObserver` writes, so a route can take the progress lines apart from the rest."""

__all__ = [
    "HistoryObserver",
    "LivePanelObserver",
    "LogObserver",
    "ProgressObserver",
    "RejectionReport",
    "RunInfo",
    "RunObserver",
    "StepReport",
    "WellReport",
    "notify",
    "observe",
]

COMPONENTS = ("oil", "water", "gas")
"""The order of the entries of `StepReport.cnv` and `mass_balance`, for the phases present."""


@attrs.frozen
class RunInfo:
    """What a run is about to do."""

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


@attrs.frozen
class WellReport:
    """A well at the end of a step, as the summary vectors (`WOPR`, `WOPT`, `WBHP`...) read it."""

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


@attrs.frozen
class StepReport:
    """One accepted step."""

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
    """One attempt that was cut."""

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
    """
    Base class of observers. Override what you need: every hook does nothing by default.

    An observer is used by one run at a time.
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


@typing.overload
def observe(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[False] = False,
    display: typing.Literal["panel", "bar", "log", "none"] = "panel",
    history: HistoryObserver | None = None,
    observers: typing.Sequence[RunObserver] = (),
    newton_options: NewtonOptions | None = None,
    every: Integer = 1,
    metrics: typing.Sequence[Metric] = (),
) -> typing.Generator[RunSummary, None, None]: ...
@typing.overload
def observe(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[True],
    display: typing.Literal["panel", "bar", "log", "none"] = "panel",
    history: HistoryObserver | None = None,
    observers: typing.Sequence[RunObserver] = (),
    newton_options: NewtonOptions | None = None,
    every: Integer = 1,
    metrics: typing.Sequence[Metric] = (),
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def observe(
    case: SimulationCase,
    *,
    yield_states: typing.Collection[int] | typing.Callable[[StepReport], bool],
    display: typing.Literal["panel", "bar", "log", "none"] = "panel",
    history: HistoryObserver | None = None,
    observers: typing.Sequence[RunObserver] = (),
    newton_options: NewtonOptions | None = None,
    every: Integer = 1,
    metrics: typing.Sequence[Metric] = (),
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def observe(
    case: SimulationCase,
    *,
    yield_states: YieldStates,
    display: typing.Literal["panel", "bar", "log", "none"] = "panel",
    history: HistoryObserver | None = None,
    observers: typing.Sequence[RunObserver] = (),
    newton_options: NewtonOptions | None = None,
    every: Integer = 1,
    metrics: typing.Sequence[Metric] = (),
) -> typing.Generator[RunUpdate | RunSummary, None, None]: ...


def observe(
    case: SimulationCase,
    *,
    yield_states: YieldStates = False,
    display: typing.Literal["panel", "bar", "log", "none"] = "panel",
    history: HistoryObserver | None = None,
    observers: typing.Sequence[RunObserver] = (),
    newton_options: NewtonOptions | None = None,
    every: Integer = 1,
    metrics: typing.Sequence[Metric] = (),
) -> typing.Generator[RunUpdate | RunSummary, None, None]:
    """
    Runs `case` with a display, the replacement of the old `bores.monitor`.

    It yields what `case.run` yields.

    :param case: The case to run.
    :param yield_states: As for `case.run`: `False` (the default) yields only the summary, `True`
        yields states with it.
    :param display: `"panel"` a live terminal panel, `"bar"` a progress bar, `"log"` a line per
        step in the log, `"none"` nothing.
    :param history: A `HistoryObserver` to fill, to look at the run afterwards.
    :param observers: Further observers.
    :param newton_options: Overrides `case.runspec.newton_options`.
    :param every: Refresh the panel or write a log line every this many accepted steps.
    :param metrics: Metrics recorded at every accepted step and shown by the display.
    :returns: A generator of `RunUpdate` or `RunSummary`, by `yield_states`.
    """
    shown: list[RunObserver] = []
    if display == "panel":
        shown.append(LivePanelObserver(every=every))
    elif display == "bar":
        shown.append(ProgressObserver())
    elif display == "log":
        shown.append(LogObserver(every=every))

    if history is not None:
        shown.append(history)
    shown.extend(observers)

    yield from case.run(
        yield_states=yield_states,
        newton_options=newton_options,
        observers=shown,
        metrics=metrics,
    )


def notify(
    observers: list[RunObserver], hook: str, *arguments: typing.Any, raising: bool = False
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
            observers.remove(observer)


class HistoryObserver(RunObserver):
    """Keeps every report, and turns them into tables and a summary."""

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
            f"{len(self.steps)} steps to day {self.steps[-1].time:g} in {total_wall:.1f} s\n"
            f"cut steps: {len(self.rejections)} ({cuts})\n"
            f"Newton iterations per step: mean {np.mean(np.asarray(iterations)):.1f}, max {max(iterations)}\n"
            f"wall time per step: median {self.wall_time_percentile(50) * 1e3:.0f} ms, "
            f"95th percentile {self.wall_time_percentile(95) * 1e3:.0f} ms\n"
            f"step size: min {min(r.step_size for r in self.steps):g}, "
            f"max {max(r.step_size for r in self.steps):g} days"
        )


class LogObserver(RunObserver):
    """Writes a line per accepted step (every `every` steps) and one per cut step to a logger."""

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
            f"-{report.maximum_pressure:.1f}) {report.wall_time * 1e3:.0f} ms"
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
                f"{summary.newton_iterations} Newton iterations, {summary.wall_time:.1f} s.",
            )


class ProgressObserver(RunObserver):
    """
    A progress bar over the simulated time, coloured by the run's health: green while it goes
    well, yellow after a cut step, red if the run fails. A summary line is printed under it when
    the run ends.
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
                f"{summary.wall_time:.1f} s{reason}"
            )
        self.bar = None


class LivePanelObserver(RunObserver):
    """
    A live terminal panel in sections: a progress bar with the time left, the solver's health
    (step, Newton iterations, cuts), the convergence of each component against its tolerance, the
    pressures and a table of the wells. It refreshes every `every` accepted steps and stays on
    the screen when the run ends, with its border green for a run that finished, yellow for one
    that was stopped and red for one that failed.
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

    def on_run_start(self, info: RunInfo) -> None:
        from rich.live import Live

        self.info = info
        self.started = clock.perf_counter()
        self.live = Live(self.render(None), refresh_per_second=4, transient=False)
        self.live.start()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.cuts += 1
        self.last_cut = report

    def on_step_accepted(self, report: StepReport) -> None:
        self.last_report = report
        if self.live is not None and report.step % self.every == 0:
            self.live.update(self.render(report))

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if self.live is not None:
            self.live.update(self.render(self.last_report, summary=summary, error=error))
            self.live.stop()
            self.live = None

    @staticmethod
    def format_duration(seconds: Number) -> str:
        """`seconds` as `1h 02m 03s`, `2m 03s` or `4s`."""
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {seconds:02d}s"
        if minutes:
            return f"{minutes}m {seconds:02d}s"
        return f"{seconds}s"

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
            return Panel(Text("starting", style="dim"), title="BORES", border_style="cyan")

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
                f"elapsed {self.format_duration(elapsed)}  "
                f"left {self.format_duration(remaining)}",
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
        for column in ("step", "dt (day)", "newton", "switches", "cuts", "last step"):
            solver.add_column(column, justify="right", style="cyan")

        solver.add_row(
            f"{report.step}",
            f"{report.step_size:.3g}",
            Text(f"{report.newton_iterations}", style=work_style),
            f"{report.switches}",
            Text(f"{self.cuts}", style="yellow" if self.cuts else "dim"),
            f"{report.wall_time * 1e3:.0f} ms",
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

        reservoir = Table.grid(padding=(0, 2))
        reservoir.add_column(style="cyan")
        reservoir.add_column()
        reservoir.add_row(
            "pressure",
            f"mean {report.average_pressure:.1f}  "
            f"[dim]({report.minimum_pressure:.1f} to {report.maximum_pressure:.1f})[/dim]",
        )
        reservoir.add_row(
            "largest change",
            f"dP {report.maximum_pressure_change:.3g}   dS {report.maximum_saturation_change:.3g}",
        )

        parts: list[typing.Any] = [progress, "", solver, "", convergence, "", reservoir]
        if report.metrics:
            custom = Table.grid(padding=(0, 2))
            custom.add_column(style="cyan")
            custom.add_column()
            for one in info.metrics:
                if one.name in report.metrics:
                    custom.add_row(one.name, one.render(report.metrics[one.name]))
            parts += ["", custom]
        if self.show_wells and report.wells:
            wells = Table(title="Wells", title_justify="left", box=None, pad_edge=False)
            wells.add_column("well", style="bold")
            for column in ("BHP", "oil", "water", "gas", "cum oil", "cum water", "cum gas"):
                wells.add_column(column, justify="right")
            for well in report.wells:
                wells.add_row(
                    well.name,
                    f"{well.bottom_hole_pressure:.1f}",
                    f"{well.oil_rate:,.1f}",
                    f"{well.water_rate:,.1f}",
                    f"{well.gas_rate:,.0f}",
                    f"{well.cumulative_oil:,.0f}",
                    f"{well.cumulative_water:,.0f}",
                    f"{well.cumulative_gas:,.0f}",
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
                    f"finished in {self.format_duration(summary.wall_time)}",
                )
        return Panel(
            Group(*parts), title="BORES", subtitle=subtitle, border_style=border, expand=False
        )
