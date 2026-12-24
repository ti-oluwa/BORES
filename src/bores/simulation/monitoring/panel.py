"""The live terminal panel of a run: its progress, the solver's health and the wells."""

from __future__ import annotations

import math
import time as clock
import typing

from bores.errors import ValidationError
from bores.logs.utils import format_duration
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.simulation.profile import PHASE_LABELS
from bores.solvers.profile import NUMBER_OF_SOLVER_PHASES
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from rich.text import Text

    from bores.simulation.case.results import RunSummary

__all__ = ["PANEL_SECTIONS", "LivePanelObserver", "PanelSection"]

DRAWS_PER_SECOND = 4
"""The default of `LivePanelObserver.draws_per_second`: how often the terminal is drawn. The panel
renders a step only if the last render is older than this allows: rendering takes 1 ms for a few
wells and 10 ms for hundreds, and nobody sees a step that the next one replaces within a quarter of
a second."""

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
"""The sections of the live panel: `"run"` (the progress bar with elapsed and remaining time),
`"setup"` (units, cells, wells, precision and memory), `"solver"` (the step's Newton work and
cuts), `"convergence"` (CNV and mass balance by component), `"reservoir"` (pressures and changes),
`"time"` (where the solver's time goes, and the run's profile once it ends), `"metrics"` (the
run's metrics), `"wells"` (producers and injectors) and `"cuts"` (the last cut step)."""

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
    """Displays a live terminal dashboard for simulation progress and solver diagnostics.

    The panel shows simulated-time progress and estimated time remaining, step work and cuts,
    component convergence, reservoir pressures, metrics, and optionally well reports. It refreshes
    every `every` accepted steps, at most `draws_per_second` times a second, and remains visible
    after the run, with its border indicating whether the run finished, stopped, or failed.
    """

    def __init__(
        self,
        *,
        every: Integer = 1,
        sections: typing.Collection[PanelSection] | None = None,
        draws_per_second: Number = DRAWS_PER_SECOND,
        padding: tuple[Integer, Integer] = PANEL_PADDING,
    ) -> None:
        """
        :param every: The panel considers a step for drawing only every this many accepted steps,
            at least 1.
        :param sections: The sections to show, from `PANEL_SECTIONS`. `None` (the default) shows
            all. A section left out is not built, and the others close up around it.
        :param draws_per_second: The most times a second the terminal is drawn. A step that comes
            sooner than this after the last drawn one is not drawn, and the next one is. The
            terminal is also redrawn at this rate between steps while a step is slow.
        :param padding: The blank space around the panel's content, as the lines above and below
            and the columns either side, `(vertical, horizontal)`, each at least 0.
        :raises ValidationError: If `draws_per_second` is not positive, `padding` is not two
            whole numbers that are at least 0, or `sections` names a section that does not exist.
        """
        from rich.live import Live

        if not draws_per_second > 0:
            raise ValidationError(
                f"`draws_per_second` must be positive, not {draws_per_second!r}."
            )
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
        self.phase_seconds = [0.0] * NUMBER_OF_SOLVER_PHASES
        """Seconds of each solver phase over the accepted steps."""
        self.rendered_at: float | None = None
        """When a step was last rendered, `None` before the first."""

    def on_run_start(self, info: RunInfo) -> None:
        from rich.live import Live

        self.info = info
        self.metric_values = {}
        self.newton_total = 0
        self.phase_seconds: list[Number] = [0.0] * NUMBER_OF_SOLVER_PHASES
        self.rendered_at = None
        self.started = clock.perf_counter()
        self.live = Live(
            self.render(None), refresh_per_second=self.draws_per_second, transient=False
        )
        self.live.start()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.cuts += 1
        self.last_cut = report

    def on_step_accepted(self, report: StepReport) -> None:
        self.last_report = report
        self.newton_total += report.newton_iterations
        if TIME_SECTION in self.sections and report.profile is not None:
            for phase, seconds in enumerate(report.profile.seconds):
                self.phase_seconds[phase] += seconds
        for name, value in report.metrics.items():
            self.metric_values[name] = (report.step, value)

        if self.live is None or report.step % self.every != 0:
            return

        now = clock.perf_counter()
        if self.rendered_at is None or now - self.rendered_at >= 1.0 / self.draws_per_second:
            self.rendered_at = now
            self.live.update(self.render(report))

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        live, self.live = self.live, None
        if live is None:
            return
        try:
            live.update(self.render(self.last_report, summary=summary, error=error))
        finally:
            # Whatever happened to the drawing, its thread ends and the terminal is given back
            live.stop()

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
                padding=self.padding,
            )

        shown = self.sections
        newton_options = info.runspec.newton_options
        timer = info.runspec.timer
        maximum_cuts = timer.maximum_rejections if timer is not None else 0
        tolerance = newton_options.newton_tolerance
        blocks: list[typing.Any] = []

        if RUN_SECTION in shown:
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
            blocks.append(progress)

        if SETUP_SECTION in shown:
            setup = Table(title="Run", title_justify="left", box=None, pad_edge=False)
            for column in ("units", "cells", "active", "wells", "precision", "memory", "CNV tol."):
                setup.add_column(column, justify="right", style="cyan")

            setup.add_row(
                info.unit_system or "-",
                f"{info.n_cells:,}",
                f"{info.n_active_cells:,}",
                f"{info.n_wells}",
                info.precision,
                f"{info.workspace_bytes / 2**20:,.0f} MiB",
                f"{tolerance:g}",
            )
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
            for column in (
                "step",
                "dt (day)",
                "newton",
                "newton total",
                "per step",
                "switches",
                "cuts",
                "total cuts",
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
                Text(
                    f"{report.cuts}/{maximum_cuts}" if maximum_cuts else f"{report.cuts}",
                    style=cut_style,
                ),
                Text(f"{self.cuts}", style="yellow" if self.cuts else "dim"),
                format_duration(report.wall_time),
            )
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
                    name,
                    Text(
                        f"{cnv:.2e}",
                        style=get_tolerance_style(
                            value=cnv,
                            tolerance=tolerance,
                            relaxed_tolerance=newton_options.relaxed_newton_tolerance or 0.0,
                        ),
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
            unit = f" ({info.pressure_unit})" if info.pressure_unit else ""
            reservoir = Table(
                title=f"Reservoir{unit}", title_justify="left", box=None, pad_edge=False
            )
            for column in ("mean P", "min P", "max P", "max dP", "max dS"):
                reservoir.add_column(column, justify="right", style="cyan")

            reservoir.add_row(
                f"{report.average_pressure:.1f}",
                f"{report.minimum_pressure:.1f}",
                f"{report.maximum_pressure:.1f}",
                f"{report.maximum_pressure_change:.3g}",
                f"{report.maximum_saturation_change:.3g}",
            )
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
                wells.add_column("well", style=f"bold {style}")
                for column in ("BHP", "oil", "water", "gas", "cum. oil", "cum. water", "cum. gas"):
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
                blocks.append(wells)

        if CUTS_SECTION in shown and self.last_cut is not None:
            blocks.append(
                Text(
                    f"last cut: step {self.last_cut.step} {self.last_cut.reason} "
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
            padding=self.padding,
            expand=False,
        )
