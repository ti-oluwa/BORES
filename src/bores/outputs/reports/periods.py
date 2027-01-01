"""
The report of a run by report step, which is the default body of a `.PRT`.

Every report step (the times the run lands on) has a heading, a line for each accepted step, a
line for each step that was cut, what happened to the wells, the wells at its end with the
groups and the field, and the fluids in place by region where the summary records them.
"""

from __future__ import annotations

import datetime
import math
import typing

import attrs

from bores.outputs.naming import OutputFile
from bores.outputs.reports.formats import ReportFormat, escape_field
from bores.outputs.reports.tables import format_cell, get_date
from bores.outputs.units import FileQuantity, to_file_factor, unit_label
from bores.types import Boolean, Integer, Number, UnitSystem

if typing.TYPE_CHECKING:
    from bores.outputs.run import ResumePoint
    from bores.simulation.case.results import RunSummary
    from bores.simulation.monitoring.reports import (
        RejectionReport,
        RunInfo,
        StepReport,
        WellReport,
    )

__all__ = ["ReportStepTable"]

STEP_COLUMNS = (
    ("STEP", 6),
    ("TIME(DAYS)", 12),
    ("STEP SIZE(DAYS)", 17),
    ("CUTS", 5),
    ("NEWTON", 7),
    ("LINEAR", 7),
    ("AVG PRESSURE", 22),
    ("MAX DP", 16),
    ("MASS BALANCE", 14),
)
"""The columns of the steps of a report step: heading and width."""

PRESSURE_HEADINGS = ("AVG PRESSURE", "MAX DP")
"""The headings that get the unit of the pressures."""

RATE_COLUMNS = (
    ("CTRL", 6),
    ("OIL", 13),
    ("WATER", 13),
    ("GAS", 13),
    ("WCUT", 8),
    ("GOR", 10),
    ("BHP", 11),
    ("THP", 11),
)
"""The columns of the rates of the wells after their names."""

TOTAL_COLUMNS = (("OIL TOTAL", 15), ("WATER TOTAL", 15), ("GAS TOTAL", 15))
"""The columns of the totals of the wells after their names."""

NAME_WIDTH = 24
"""The most characters of a name a table keeps."""

MAXIMUM_EVENTS: Integer = 200
"""Most well events held for one report step, beyond which they are only counted."""

REGION_VECTORS = (
    "ROIP",
    "RWIP",
    "RGIP",
    "ROPT",
    "RWPT",
    "RGPT",
    "ROIT",
    "RWIT",
    "RGIT",
)
"""The region vectors of fluid in place and of what moved in and out, shown when recorded."""


@attrs.define(slots=True)
class ReportStepTable(ReportFormat):
    """The run by report step: steps, cuts, well events, wells, groups, field and regions."""

    extension: typing.ClassVar[OutputFile] = OutputFile.PRT  # type: ignore[misc]

    start_date: datetime.datetime = attrs.field(
        factory=lambda: datetime.datetime(2000, 1, 1), init=False
    )
    """The date of elapsed time zero."""

    report_times: tuple[Number, ...] = attrs.field(default=(), init=False)
    """The times the run lands on, in days."""

    groups: tuple[tuple[str, tuple[str, ...]], ...] = attrs.field(default=(), init=False)
    """Each group and the names of its wells."""

    dimensions: tuple[Integer, Integer, Integer] | None = attrs.field(default=None, init=False)
    """The cells of the grid, to name a cell by `i, j, k`."""

    unit_system: UnitSystem | None = attrs.field(default=None, init=False)
    """The unit system of the model."""

    pressure_unit: str = attrs.field(default="", init=False)
    """The unit of the pressures."""

    read_values: typing.Callable[[], typing.Mapping[str, Number]] | None = attrs.field(
        default=None, init=False
    )
    """Reads the region vectors the summary recorded at the last step, in the units of the files.
    The observer sets it."""

    period: Integer = attrs.field(default=0, init=False)
    """The report step in progress, `0` before the first."""

    headed: Boolean = attrs.field(default=False, init=False)
    """Whether the heading of the report step in progress is written."""

    pending: StepReport | None = attrs.field(default=None, init=False)
    """The step that ended a report step, whose wells are written when the next one starts, as the
    summary vectors of that step are only read after it."""

    last: StepReport | None = attrs.field(default=None, init=False)
    """The last step of the report step in progress, `None` once its end is written."""

    wells_before: dict[str, tuple[bool, str]] = attrs.field(factory=dict, init=False)
    """Whether each well was open and what held it, at the step before."""

    events: list[str] = attrs.field(factory=list, init=False)
    """The well events of the report step in progress."""

    events_left_out: Integer = attrs.field(default=0, init=False)
    """The events past `MAXIMUM_EVENTS`."""

    def start(
        self,
        *,
        info: RunInfo,
        start_date: datetime.datetime,
        write: typing.Callable[[str], None],
        resumed_at: ResumePoint | None,
        appended: Boolean,
    ) -> None:
        self.start_date = start_date
        self.report_times = tuple(info.report_times)
        self.groups = tuple(info.well_groups)
        self.dimensions = info.dimensions
        self.unit_system = UnitSystem(info.unit_system) if info.unit_system else None
        self.pressure_unit = info.pressure_unit
        self.period = 0
        if resumed_at is not None:
            time = resumed_at.time
            self.period = sum(1 for at in self.report_times if at <= time + self.tolerance(time))

    @staticmethod
    def tolerance(time: Number) -> Number:
        """
        :param time: A time in days.
        :returns: How close to a report time a time is taken to be at it.
        """
        return 1e-6 * max(1.0, abs(time))

    def head(self, *, write: typing.Callable[[str], None]) -> None:
        """
        Writes the heading of the report step in progress, once.

        :param write: Writes text to the report's file.
        """
        if self.headed:
            return

        self.headed = True
        number = self.period + 1
        if self.period < len(self.report_times):
            end = self.report_times[self.period]
            title = (
                f"REPORT {number}   to {get_date(start=self.start_date, days=end)}   day {end:g}"
            )
        else:
            title = f"REPORT {number}   after the last report time"
        heading = "".join(
            f"{f'{name} ({self.pressure_unit})' if self.pressure_unit and name in PRESSURE_HEADINGS else name:>{width}}"
            for name, width in STEP_COLUMNS
        )
        write(f"\n{title}\n{heading}\n{'-' * len(heading)}")

    def step(self, *, report: StepReport, write: typing.Callable[[str], None]) -> None:
        self.flush(write=write)
        self.head(write=write)
        linear = "-" if report.profile is None else str(report.profile.linear_iterations)
        cells = (
            f"{report.step:>6d}",
            format_cell(value=report.time, width=12, decimals=4),
            format_cell(value=report.step_size, width=17, decimals=4),
            f"{report.cuts:>5d}",
            f"{report.newton_iterations:>7d}",
            f"{linear:>7}",
            format_cell(value=report.average_pressure, width=22, decimals=2),
            format_cell(value=report.maximum_pressure_change, width=16, decimals=2),
            f"{max(report.mass_balance, default=math.nan):>14.3e}",
        )
        write("".join(cells))
        self.note_events(report=report)
        self.last = report
        if self.period < len(self.report_times):
            end = self.report_times[self.period]
            if report.time >= end - self.tolerance(end):
                self.pending = report

    def reject(self, *, report: RejectionReport, write: typing.Callable[[str], None]) -> None:
        self.flush(write=write)
        self.head(write=write)
        cell = (
            ""
            if report.worst_cell is None
            else f", worst cell {self.name_cell(report.worst_cell)}"
        )
        write(
            f"{'':10}cut at day {report.time:g}: {report.step_size:g} days, {escape_field(report.reason)} after "
            f"{report.newton_iterations} iterations{cell}; next {report.next_step_size:g}"
        )

    def name_cell(self, cell: Integer) -> str:
        """
        Names a cell as the deck does.

        :param cell: The natural index of the cell.
        :returns: `(i,j,k)` from 1, or the index for a grid with no dimensions.
        """
        if self.dimensions is None:
            return str(cell)
        nx, ny, _ = self.dimensions
        return f"({cell % nx + 1},{(cell // nx) % ny + 1},{cell // (nx * ny) + 1})"

    def note_events(self, *, report: StepReport) -> None:
        """
        Notes which wells opened, shut or changed control since the step before.

        :param report: The step.
        """
        for well in report.wells:
            now = (bool(well.is_open), well.control)
            before = self.wells_before.get(well.name)
            self.wells_before[well.name] = now
            if before is None or before == now:
                continue
            if before[0] != now[0]:
                what = "opened" if now[0] else "shut"
            else:
                what = f"control {before[1] or '-'} to {now[1] or '-'}"
            if len(self.events) >= MAXIMUM_EVENTS:
                self.events_left_out += 1
                continue
            self.events.append(f"day {report.time:g}  {escape_field(well.name)}: {what}")

    def flush(self, *, write: typing.Callable[[str], None]) -> None:
        """
        Writes the end of the report step that is waiting, if any.

        :param write: Writes text to the report's file.
        """
        report = self.pending
        if report is None:
            return

        self.pending = None
        self.last = None
        self.write_events(write=write)
        if report.wells:
            write(self.describe_wells(wells=report.wells, time=report.time))
        regions = self.describe_regions()
        if regions:
            write(regions)
        self.period += 1
        while self.period < len(self.report_times) and report.time >= self.report_times[
            self.period
        ] - self.tolerance(report.time):
            self.period += 1
        self.headed = False

    def write_events(self, *, write: typing.Callable[[str], None]) -> None:
        """
        Writes the well events held and forgets them.

        :param write: Writes text to the report's file.
        """
        if not self.events:
            return

        lines = ["  EVENTS"] + [f"    {text}" for text in self.events]
        if self.events_left_out:
            lines.append(f"    and {self.events_left_out} more")
        write("\n".join(lines))
        self.events = []
        self.events_left_out = 0

    def finish(
        self,
        *,
        summary: RunSummary | None,
        error: BaseException | None,
        write: typing.Callable[[str], None],
    ) -> None:
        # A run that ends within a report step, or has no report times, still shows its wells
        self.pending = self.pending or self.last
        self.flush(write=write)
        self.write_events(write=write)

    def factor(self, quantity: FileQuantity) -> Number:
        """
        :param quantity: A kind of quantity.
        :returns: The number that takes a value of the model to the units of the files.
        """
        if self.unit_system is None:
            return 1.0
        return to_file_factor(quantity=quantity, unit_system=self.unit_system)

    def describe_wells(self, *, wells: typing.Sequence[WellReport], time: Number) -> str:
        """
        Gives the rates and then the totals of the wells, the groups and the field, in the
        units of the files.

        :param wells: The wells at the end of the report step.
        :param time: The elapsed time in days.
        :returns: The text.
        """
        liquid_rate = self.factor(FileQuantity.LIQUID_RATE)
        gas_rate = self.factor(FileQuantity.GAS_RATE)
        liquid_volume = self.factor(FileQuantity.LIQUID_VOLUME)
        gas_volume = self.factor(FileQuantity.GAS_VOLUME)
        ratio = self.factor(FileQuantity.GAS_OIL_RATIO)
        pressure = self.factor(FileQuantity.PRESSURE)
        by_name = {well.name: well for well in wells}
        name_width = (
            min(
                NAME_WIDTH,
                max(
                    len(name) for name in [*by_name, *(f"GROUP {g} PROD" for g, _ in self.groups)]
                ),
            )
            + 1
        )
        name_width = max(name_width, len("FIELD PROD") + 1)

        def sum_rows(names: typing.Iterable[str], injectors: bool) -> list[Number] | None:
            members = [
                by_name[name]
                for name in names
                if name in by_name and bool(by_name[name].is_injector) == injectors
            ]
            if not members:
                return None
            return [
                sum(well.oil_rate for well in members),
                sum(well.water_rate for well in members),
                sum(well.gas_rate for well in members),
                sum(well.cumulative_oil for well in members),
                sum(well.cumulative_water for well in members),
                sum(well.cumulative_gas for well in members),
            ]

        rows: list[tuple[str, str, list[Number], Number, Number]] = [
            (
                well.name,
                f"{'INJ ' if well.is_injector else ''}{well.control}",
                [
                    well.oil_rate,
                    well.water_rate,
                    well.gas_rate,
                    well.cumulative_oil,
                    well.cumulative_water,
                    well.cumulative_gas,
                ],
                well.bottom_hole_pressure,
                well.tubing_head_pressure,
            )
            for well in wells
        ]
        all_names = list(by_name)
        for group, names in (*self.groups, ("FIELD", tuple(all_names))):
            label = "FIELD" if group == "FIELD" else f"GROUP {group}"
            for injectors in (False, True):
                values = sum_rows(names, injectors)
                if values is not None:
                    rows.append((
                        f"{label} {'INJ' if injectors else 'PROD'}",
                        "",
                        values,
                        math.nan,
                        math.nan,
                    ))

        def unit_line(labels: typing.Sequence[str], columns: typing.Any) -> str:
            return f"{'':<{name_width}}" + "".join(
                f"{label:>{width}}" for label, (_, width) in zip(labels, columns, strict=True)
            )

        def heading(title: str, columns: typing.Any) -> str:
            return f"{title:<{name_width}}" + "".join(f"{n:>{w}}" for n, w in columns)

        system = self.unit_system
        labels: dict[FileQuantity, str] = {}
        if system is not None:
            labels = {
                quantity: unit_label(quantity=quantity, unit_system=system)
                for quantity in (
                    FileQuantity.PRESSURE,
                    FileQuantity.LIQUID_RATE,
                    FileQuantity.GAS_RATE,
                    FileQuantity.LIQUID_VOLUME,
                    FileQuantity.GAS_VOLUME,
                    FileQuantity.GAS_OIL_RATIO,
                )
            }

        lines = [heading("WELL", RATE_COLUMNS)]
        if labels:
            lines.append(
                unit_line(
                    [
                        "",
                        labels[FileQuantity.LIQUID_RATE],
                        labels[FileQuantity.LIQUID_RATE],
                        labels[FileQuantity.GAS_RATE],
                        "",
                        labels[FileQuantity.GAS_OIL_RATIO],
                        labels[FileQuantity.PRESSURE],
                        labels[FileQuantity.PRESSURE],
                    ],
                    RATE_COLUMNS,
                )
            )

        for name, control, values, bhp, thp in rows:
            oil, water, gas = values[:3]
            liquid = abs(oil) + abs(water)
            water_cut = abs(water) / liquid if liquid > 0 else 0.0
            gas_oil = abs(gas) / abs(oil) * ratio if oil else 0.0
            cells = [
                f"{control:>6}",
                format_cell(value=oil * liquid_rate, width=13, decimals=2),
                format_cell(value=water * liquid_rate, width=13, decimals=2),
                format_cell(value=gas * gas_rate, width=13, decimals=2),
                format_cell(value=water_cut, width=8, decimals=3),
                format_cell(value=gas_oil, width=10, decimals=3),
                f"{'-':>11}"
                if math.isnan(bhp)
                else format_cell(value=bhp * pressure, width=11, decimals=2),
                f"{'-':>11}"
                if math.isnan(thp)
                else format_cell(value=thp * pressure, width=11, decimals=2),
            ]
            lines.append(f"{escape_field(name)[:NAME_WIDTH]:<{name_width}}" + "".join(cells))

        lines += ["", heading("TOTALS", TOTAL_COLUMNS)]
        if labels:
            lines.append(
                unit_line(
                    [
                        labels[FileQuantity.LIQUID_VOLUME],
                        labels[FileQuantity.LIQUID_VOLUME],
                        labels[FileQuantity.GAS_VOLUME],
                    ],
                    TOTAL_COLUMNS,
                )
            )
        for name, _, values, _, _ in rows:
            cells = [
                format_cell(value=value * factor, width=15, decimals=2)
                for value, factor in zip(
                    values[3:], (liquid_volume, liquid_volume, gas_volume), strict=True
                )
            ]
            lines.append(f"{escape_field(name)[:NAME_WIDTH]:<{name_width}}" + "".join(cells))
        return f"  WELLS at day {time:g}\n" + "\n".join(lines)

    def describe_regions(self) -> str:
        """
        Gives the region vectors the summary recorded, a column for each region.

        :returns: The text, empty if there are none.
        """
        if self.read_values is None:
            return ""

        values = self.read_values()
        table: dict[str, dict[Integer, Number]] = {}
        for key, value in values.items():
            name, _, region = key.partition(":")
            if name in REGION_VECTORS and region.isdigit():
                table.setdefault(name, {})[int(region)] = value
        if not table:
            return ""

        regions = sorted({region for row in table.values() for region in row})
        lines = ["  REGIONS", f"{'':<8}" + "".join(f"{f'region {r}':>16}" for r in regions)]
        for name in REGION_VECTORS:
            if name in table:
                lines.append(
                    f"{name:<8}"
                    + "".join(
                        format_cell(value=table[name].get(r, 0.0), width=16, decimals=1)
                        for r in regions
                    )
                )
        return "\n".join(lines)
