"""The kinds of text report a run can write, each into the file of its extension."""

from __future__ import annotations

import datetime
import logging
import typing

import attrs

from bores.logs.events import LogEvent
from bores.logs.utils import escape_control_characters
from bores.outputs.naming import OutputFile
from bores.outputs.reports.tables import (
    HEADER_EVERY,
    format_balance,
    format_step_header,
    format_step_row,
    format_well_rows,
)
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.utils import format_duration

if typing.TYPE_CHECKING:
    from bores.outputs.run import ResumePoint
    from bores.simulation.case.results import RunSummary
    from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport

__all__ = [
    "BalanceReport",
    "ConvergenceLog",
    "MessageLog",
    "ReportFormat",
    "RunReport",
    "StepTable",
    "WellTable",
]

Write = typing.Callable[[str], None]
"""What a format is given to write with: it takes text, which may be several lines."""

TIME_UNIT_NAMES: dict[str, str] = {
    "field": "days",
    "metric": "days",
    "lab": "hours",
    "si": "seconds",
}
"""The unit of time of a model, by the name of its unit system."""

MAXIMUM_DISTINCT_WARNINGS = 200
"""How many different warnings the run report holds before it only counts the rest."""

MAXIMUM_WARNING_CHARACTERS = 4000
"""The most characters kept of one warning."""


class ReportFormat:
    """
    One kind of text report. A format implements the hooks it needs, and the rest do nothing.
    Several formats with the same `extension` share one file, in the order they were given.
    """

    extension: OutputFile = OutputFile.PRT
    """The file the report goes to."""

    log_level: int | None = None
    """The lowest level of log record the format listens to, `None` if it does not listen."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: Write,
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        """
        Called once when the run starts.

        :param info: What the run is about.
        :param start_date: The date that elapsed time zero stands for.
        :param write: Writes text to the report's file.
        :param resumed_at: Where the checkpoint the run continues from is, `None` for a run that
            starts from the beginning.
        :param appended: Whether the file already holds the text of the run this one continues,
            so that what is written follows it.
        """

    def step(self, *, report: StepReport, write: Write) -> None:
        """
        Called after every accepted step.

        :param report: The step.
        :param write: Writes text to the report's file.
        """

    def reject(self, *, report: RejectionReport, write: Write) -> None:
        """
        Called after every step that was cut.

        :param report: The attempt that failed.
        :param write: Writes text to the report's file.
        """

    def event(self, *, event: LogEvent, write: Write) -> None:
        """
        Called with every log record of the run at or above `log_level`.

        :param event: The record with its fields.
        :param write: Writes text to the report's file.
        """

    def finish(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        """
        Called once when the run ends, whatever the way. It is written even if the file is full.

        :param summary: What the run did.
        :param error: What broke the run, `None` if nothing did.
        :param write: Writes text to the report's file, which the limit of the file does not stop.
        """

    def conclude(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        """
        Called once after every format has finished, for what belongs at the end of the file.

        :param summary: What the run did.
        :param error: What broke the run, `None` if nothing did.
        :param write: Writes text to the report's file, which the limit of the file does not stop.
        """


def indent_message(text: str) -> str:
    """
    :param text: A message, which may be several lines.
    :returns: The message indented, its later lines further.
    """
    first, *rest = text.splitlines() or [""]
    return "\n".join([f"  {first}", *(f"      {line.strip()}" for line in rest)])


def escape_field(text: str) -> str:
    """
    :param text: Text that is written within one line of a report, such as a title or an error.
    :returns: The text with line feeds and other control characters escaped, so that it cannot
        start a line of its own.
    """
    return escape_control_characters(text, keep_line_feeds=False)


@attrs.define(slots=True)
class RunReport(ReportFormat):
    """
    What was run and the messages of loading it, how the run ended with the warnings it met once
    each, and the profile after every other format has finished.
    """

    extension: typing.ClassVar[OutputFile] = OutputFile.PRT  # type: ignore[misc]
    log_level: typing.ClassVar[int | None] = logging.WARNING  # type: ignore[misc]

    warnings: dict[str, Integer] = attrs.field(factory=dict, init=False)
    """The text of each warning with how many times it was logged."""

    kinds: dict[str, Integer] = attrs.field(factory=dict, init=False)
    """How many warnings and errors each part of the program logged, by its logger."""

    errors: Integer = attrs.field(default=0, init=False)
    """How many of the records were errors."""

    time_unit: str = attrs.field(default="days", init=False)
    """The unit the time of the run is given in."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: Write,
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        self.time_unit = TIME_UNIT_NAMES.get(info.unit_system, "days")
        if resumed_at is not None:
            if not appended:
                write(self.describe_run(info=info, start_date=start_date))

            steps = resumed_at.steps
            origin = "a restart file at" if steps is None else f"step {steps},"
            replaced = "that time" if steps is None else f"step {steps}"
            write(
                f"\nRUN CONTINUED from {origin} time {resumed_at.time:g} {self.time_unit} "
                f"(run {info.run_id or '-'}). Lines above for steps after {replaced} are "
                "replaced by those below."
            )
            return
        write(self.describe_run(info=info, start_date=start_date))

    def describe_run(self, *, info: RunInfo, start_date: datetime.datetime) -> str:
        """
        Gives the header of the report: what was run.

        :param info: What the run is about.
        :param start_date: The date that elapsed time zero stands for.
        :returns: The header lines.
        """
        rule = "=" * 78
        lines = [
            rule,
            f"  {escape_field(info.title or 'BORES simulation')}",
            rule,
            f"  Run                  {info.run_id or '-'}",
            f"  Start date           {start_date:%Y-%m-%d}",
            f"  Simulated time       {info.simulation_time:g} days",
            f"  Unit system          {info.unit_system or '-'}",
            f"  Cells                {info.n_cells} ({info.n_active_cells} active)",
            f"  Components           {', '.join(info.components)}",
            f"  Wells                {info.n_wells}",
            f"  Solver workspace     {info.workspace_bytes / 1e6:.1f} MB",
            rule,
        ]
        if info.load_messages:
            lines += ["", "MESSAGES BEFORE THE RUN", "-----------------------"]
            lines += [indent_message(text) for text in info.load_messages]
        return "\n".join(lines)

    def event(self, *, event: LogEvent, write: Write) -> None:
        text = event.record.getMessage()[:MAXIMUM_WARNING_CHARACTERS]
        kind = event.record.name.removeprefix("bores.")
        if event.record.levelno >= logging.ERROR:
            self.errors += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        if text in self.warnings:
            self.warnings[text] += 1
        elif len(self.warnings) < MAXIMUM_DISTINCT_WARNINGS:
            self.warnings[text] = 1

    def finish(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        lines = ["", "RUN END", "-------"]
        if error is not None:
            reason = escape_field(f"{type(error).__name__}: {error}")
            lines.append(f"  Status               FAILED ({reason})")
            lines.append(
                "  The solver's iterations are in the `.DBG` file of the case when "
                "`ConvergenceLog` is among its reports."
            )
        elif summary is not None and summary.stop_reason is not None:
            lines.append(f"  Status               STOPPED ({escape_field(summary.stop_reason)})")
        else:
            lines.append("  Status               COMPLETED")
        total = sum(self.kinds.values())
        lines.append(
            f"  Messages             warnings {total - self.errors}, errors {self.errors}"
        )
        if summary is not None:
            lines += [
                f"  Time reached         {summary.time:g} {self.time_unit}",
                f"  Steps                {summary.steps}",
                f"  Cut steps            {summary.rejections}",
                f"  Newton iterations    {summary.newton_iterations}",
                f"  Wall time            {format_duration(summary.wall_time)}",
                f"  Worst mass balance   {summary.maximum_mass_balance_error:.3e}",
            ]
        if self.warnings:
            lines += ["", "WARNINGS", "--------"]
            for text, count in self.warnings.items():
                suffix = f"  (x{count})" if count > 1 else ""
                lines.append(indent_message(f"{text}{suffix}"))
            lines.append(
                "  By kind: "
                + ", ".join(f"{kind} {count}" for kind, count in sorted(self.kinds.items()))
            )
        write("\n".join(lines))

    def conclude(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        if summary is not None and summary.profile is not None and summary.steps:
            write(f"\nPROFILE\n-------\n{summary.describe_profile()}")


@attrs.define(slots=True)
class StepTable(ReportFormat):
    """One line for each accepted step, with a heading again every 50 lines."""

    extension: typing.ClassVar[OutputFile] = OutputFile.PRT  # type: ignore[misc]

    start_date: datetime.datetime = attrs.field(
        factory=lambda: datetime.datetime(2000, 1, 1), init=False
    )
    """The date of elapsed time zero."""

    lines: Integer = attrs.field(default=0, init=False)
    """Lines written since the last heading."""

    pressure_unit: str = attrs.field(default="", init=False)
    """The unit of the pressures, shown in the heading."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: Write,
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        self.start_date = start_date
        self.pressure_unit = info.pressure_unit
        self.lines = 0

    def step(self, *, report: StepReport, write: Write) -> None:
        text = format_step_row(report=report, start=self.start_date)
        if self.lines % HEADER_EVERY == 0:
            text = f"\n{format_step_header(pressure_unit=self.pressure_unit)}\n{text}"
        self.lines += 1
        write(text)


@attrs.define(slots=True)
class WellTable(ReportFormat):
    """Each well's pressure, rates and totals, every `every` steps and at the last one."""

    extension: typing.ClassVar[OutputFile] = OutputFile.PRT  # type: ignore[misc]

    every: Integer = 10
    """Steps between two tables."""

    last: StepReport | None = attrs.field(default=None, init=False)
    """The last step that was not written, so that the end of the run has its wells."""

    unit_system: UnitSystem | None = attrs.field(default=None, init=False)
    """The unit system of the model, which the table writes its values in the file units of."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: Write,
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        self.unit_system = UnitSystem(info.unit_system) if info.unit_system else None

    def step(self, *, report: StepReport, write: Write) -> None:
        if report.step % self.every == 0:
            self.last = None
            text = format_well_rows(
                wells=report.wells,
                time=report.time,
                step=report.step,
                unit_system=self.unit_system,
            )
            if text:
                write(f"\n{text}")
        else:
            self.last = report

    def finish(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        if self.last is not None:
            text = format_well_rows(
                wells=self.last.wells,
                time=self.last.time,
                step=self.last.step,
                unit_system=self.unit_system,
            )
            if text:
                write(f"\n{text}")


@attrs.define(slots=True)
class BalanceReport(ReportFormat):
    """The material balance of the run by component, when it ends."""

    extension: typing.ClassVar[OutputFile] = OutputFile.PRT  # type: ignore[misc]

    def finish(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        ledger = None if summary is None else summary.ledger
        if ledger is None:
            return
        rows: dict[str, tuple[Number, ...]] = {
            "In place at the start": ledger.initial,
            "Injected": ledger.injected,
            "Brought in by boundaries": ledger.boundary_inflow,
            "Produced": ledger.produced,
            "In place at the end": ledger.final,
            "Unexplained": ledger.error_after_residual,
        }
        rows["Unexplained, fraction"] = ledger.relative_error_after_residual
        write(
            "\nMATERIAL BALANCE (surface volumes)\n"
            + format_balance(components=ledger.components, rows=rows)
        )


@attrs.define(slots=True)
class ConvergenceLog(ReportFormat):
    """
    The convergence of the run: for each attempt at a step, one row for each Newton iteration
    with the mass balance and `CNV` of every component, the worst cell, the regime switches, the
    linear solve and the wells that changed control. A `*` marks a measure above its tolerance.
    It needs the log at debug level while the run goes, which costs a little time at each
    iteration, so it is not among the defaults.
    """

    extension: typing.ClassVar[OutputFile] = OutputFile.DBG  # type: ignore[misc]
    log_level: typing.ClassVar[int | None] = logging.DEBUG  # type: ignore[misc]

    components: tuple[str, ...] = attrs.field(default=(), init=False)
    """The components solved for."""

    dimensions: tuple[Integer, Integer, Integer] | None = attrs.field(default=None, init=False)
    """The cells of the grid, to name a cell by `i,j,k`."""

    days_per_unit: Number = attrs.field(default=1.0, init=False)
    """Days in one unit of the model's time."""

    step_number: Integer = attrs.field(default=0, init=False)
    """The step of the rows in progress."""

    attempt: Integer = attrs.field(default=0, init=False)
    """The attempt at that step."""

    row: list[str] | None = attrs.field(default=None, init=False)
    """The row of the last iteration, waiting for its linear solve."""

    wells: str = attrs.field(default="", init=False)
    """The wells of the row that is waiting."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: Write,
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        self.components = info.components
        self.dimensions = info.dimensions
        self.days_per_unit = {"lab": 1.0 / 24.0, "si": 1.0 / 86400.0}.get(info.unit_system, 1.0)
        self.step_number = 0
        self.row = None

    def event(self, *, event: LogEvent, write: Write) -> None:
        fields = event.fields
        if event.event == "newton_iteration":
            self.flush(write=write)
            if fields["iteration"] == 0:
                self.head(fields=fields, write=write)
            self.row = self.describe_iteration(fields=fields)
            self.wells = escape_field(",".join(fields["changed_wells"])) or "-"
        elif event.event == "linear_solve":
            if self.row is not None:
                self.flush(
                    write=write,
                    linear=str(fields["linear_iterations"]),
                    residual=f"{fields['residual_norm']:.1e}",
                )
        elif event.event in ("linear_solve_failed", "well_not_settled"):
            self.flush(write=write)
            write(f"  {event.record.getMessage()}")

    def step(self, *, report: StepReport, write: Write) -> None:
        self.flush(write=write)

    def reject(self, *, report: RejectionReport, write: Write) -> None:
        self.flush(write=write)
        write(
            f"  CUT  {escape_field(report.reason)} after {report.newton_iterations} iterations; next dt "
            f"{report.next_step_size:g}"
        )

    def finish(
        self, *, summary: RunSummary | None, error: BaseException | None, write: Write
    ) -> None:
        self.flush(write=write)

    def head(self, *, fields: typing.Mapping[str, typing.Any], write: Write) -> None:
        """
        Writes the heading of an attempt at a step.

        :param fields: The fields of its first iteration.
        :param write: Writes text to the report's file.
        """
        step = fields.get("step", 0)
        self.attempt = self.attempt + 1 if step == self.step_number else 1
        self.step_number = step
        names = [name[0].upper() for name in self.components]
        columns = "".join(f"{f'MB({n})':>11}" for n in names)
        columns += "".join(f"{f'CNV({n})':>11}" for n in names)
        write(
            f"\nSTEP {step}  ATTEMPT {self.attempt}  day {fields.get('elapsed_time_days', 0.0):g}"
            f"  dt {fields['step_size'] * self.days_per_unit:g}\n"
            f"{'IT':>4}{columns}  {'WORST CELL':<14}{'SWITCH':>6}{'LINEAR':>7}{'RESIDUAL':>10}"
            "  WELLS"
        )

    def describe_iteration(self, *, fields: typing.Mapping[str, typing.Any]) -> list[str]:
        """
        :param fields: The fields of an iteration.
        :returns: The parts of its row before the linear solve.
        """
        measures = "".join(
            f"{value:>10.1e}{'*' if value > limit else ' '}"
            for values, limit in (
                (fields["mass_balances"], fields["mass_balance_tolerance"]),
                (fields["cnvs"], fields["cnv_tolerance"]),
            )
            for value in values
        )
        cell = fields["worst_cell"]
        name = "-"
        if cell >= 0:
            name = str(cell)
            if self.dimensions is not None:
                nx, ny, _ = self.dimensions
                name = f"({cell % nx + 1},{(cell // nx) % ny + 1},{cell // (nx * ny) + 1})"
        return [f"{fields['iteration']:>4}{measures}  {name:<14}{fields['switches']:>6}"]

    def flush(self, *, write: Write, linear: str = "-", residual: str = "-") -> None:
        """
        Writes the row that is waiting, if any.

        :param write: Writes text to the report's file.
        :param linear: The iterations of its linear solve.
        :param residual: The residual of its linear solve.
        """
        if self.row is None:
            return
        write(f"{self.row[0]}{linear:>7}{residual:>10}  {self.wells}")
        self.row = None


@attrs.define(slots=True)
class MessageLog(ReportFormat):
    """The messages of the run, `INFO` and above, one for each line."""

    extension: typing.ClassVar[OutputFile] = OutputFile.MSG  # type: ignore[misc]
    log_level: typing.ClassVar[int | None] = logging.INFO  # type: ignore[misc]

    def event(self, *, event: LogEvent, write: Write) -> None:
        write(event.line("text"))
