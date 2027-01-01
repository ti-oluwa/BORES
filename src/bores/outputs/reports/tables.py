"""The text of the reports: fixed-width lines with a header, built from the numbers of a step."""

from __future__ import annotations

import datetime
import math
import typing
from collections.abc import Mapping, Sequence

from bores.logs.utils import escape_control_characters
from bores.outputs.units import FileQuantity, to_file_factor, unit_label
from bores.types import Integer, Number, UnitSystem

if typing.TYPE_CHECKING:
    from bores.simulation.monitoring.reports import StepReport, WellReport

__all__ = [
    "format_balance",
    "format_cell",
    "format_step_header",
    "format_step_row",
    "format_well_rows",
    "get_date",
]

STEP_TABLE_COLUMNS = (
    ("STEP", 6),
    ("TIME(DAYS)", 12),
    ("DATE", 12),
    ("STEP SIZE(DAYS)", 17),
    ("CUTS", 5),
    ("NEWTON", 7),
    ("MIN PRESSURE", 22),
    ("AVG PRESSURE", 22),
    ("MAX PRESSURE", 22),
    ("MASS BALANCE", 13),
)
"""The columns of the step table: heading and width. The three pressure headings get the unit of
the pressures after them."""

PRESSURE_COLUMNS = ("MIN PRESSURE", "AVG PRESSURE", "MAX PRESSURE")
"""The headings of the step table that hold a pressure."""

WELL_NAME_WIDTH = 24
"""The most characters of a well name the well table keeps."""

HEADER_EVERY = 50
"""Lines of the step table between two headings."""


def get_date(*, start: datetime.datetime, days: Number) -> str:
    """
    Gives the date an elapsed time falls on.

    :param start: The date of time zero.
    :param days: The elapsed time in days.
    :returns: The date as `2015-01-31`, or `-` where it is outside the dates a calendar has.
    """
    try:
        return (start + datetime.timedelta(days=float(days))).strftime("%Y-%m-%d")
    except (OverflowError, ValueError):
        return "-"


def format_cell(*, value: Number, width: Integer, decimals: Integer) -> str:
    """
    Writes a number in a column of a fixed width, so that it never runs into the next. A number
    that does not fit with its decimals is written in scientific form.

    :param value: The number.
    :param width: The width of the column, of which the last character is always a blank.
    :param decimals: The decimals of the fixed form.
    :returns: The text, right-aligned and `width` characters wide, or wider only for a number
        that does not fit in any form.
    """
    text = f"{value:.{decimals}f}"
    if len(text) > width - 1:
        text = f"{value:.{max(width - 8, 0)}e}"
    return f"{text:>{width}}"


def format_step_header(*, pressure_unit: str = "") -> str:
    """
    Gives the heading of the step table.

    :param pressure_unit: The unit of the pressures, given after their headings if it is not blank.
    :returns: Two lines: the headings, and a rule under them.
    """
    heading = "".join(
        f"{f'{name} ({pressure_unit})' if pressure_unit and name in PRESSURE_COLUMNS else name:>{width}}"
        for name, width in STEP_TABLE_COLUMNS
    )
    return f"{heading}\n{'-' * len(heading)}"


def format_step_row(*, report: StepReport, start: datetime.datetime) -> str:
    """
    Gives one line of the step table.

    :param report: The step.
    :param start: The date of time zero.
    :returns: The line. The mass balance is the largest over the components.
    """
    balance = max(report.mass_balance, default=math.nan)
    cells = (
        f"{report.step:>6d}",
        f"{report.time:>12.4f}",
        f"{get_date(start=start, days=report.time):>12}",
        f"{report.step_size:>11.4f}",
        f"{report.cuts:>5d}",
        f"{report.newton_iterations:>7d}",
        f"{report.minimum_pressure:>20.2f}",
        f"{report.average_pressure:>15.2f}",
        f"{report.maximum_pressure:>12.2f}",
        f"{balance:>13.3e}",
    )
    return "".join(cells)


def format_well_rows(
    *,
    wells: Sequence[WellReport],
    time: Number,
    step: Integer,
    unit_system: UnitSystem | None = None,
) -> str:
    """
    Gives the wells at a step: a heading with the units, one line for each well, and one for the
    field. With a unit system the values are in the units of the files, so the table agrees
    with them.

    :param wells: The wells of the step.
    :param time: The elapsed time in days.
    :param step: The step number.
    :param unit_system: The unit system of the model, `None` to write the values as they are.
    :returns: The text, or an empty one for a run without wells.
    """
    if not wells:
        return ""

    quantities = (
        FileQuantity.PRESSURE,
        FileQuantity.LIQUID_RATE,
        FileQuantity.LIQUID_RATE,
        FileQuantity.GAS_RATE,
        FileQuantity.LIQUID_VOLUME,
        FileQuantity.LIQUID_VOLUME,
        FileQuantity.GAS_VOLUME,
    )
    factors = [
        1.0 if unit_system is None else to_file_factor(quantity=quantity, unit_system=unit_system)
        for quantity in quantities
    ]
    name_width = min(WELL_NAME_WIDTH, max(len(well.name) for well in wells)) + 1
    name_width = max(name_width, len("FIELD") + 1)
    widths = (12, 14, 14, 14, 16, 16, 16)
    titles = ("BHP", "OIL RATE", "WATER RATE", "GAS RATE", "OIL TOTAL", "WATER TOTAL", "GAS TOTAL")
    lines = [
        f"WELLS AT STEP {step}, TIME {time:.4f} DAYS",
        f"{'WELL':<{name_width}}"
        + "".join(f"{t:>{w}}" for t, w in zip(titles, widths, strict=True)),
    ]
    if unit_system is not None:
        labels = [
            unit_label(quantity=quantity, unit_system=unit_system) for quantity in quantities
        ]
        lines.append(
            f"{'':<{name_width}}"
            + "".join(f"{u:>{w}}" for u, w in zip(labels, widths, strict=True))
        )

    oil = water = gas = 0.0
    for well in wells:
        values = (
            well.bottom_hole_pressure,
            well.oil_rate,
            well.water_rate,
            well.gas_rate,
            well.cumulative_oil,
            well.cumulative_water,
            well.cumulative_gas,
        )
        cells = "".join(
            format_cell(value=value * factor, width=width, decimals=decimals)
            for value, factor, width, decimals in zip(
                values, factors, widths, (2, 3, 3, 3, 2, 2, 2), strict=True
            )
        )
        name = escape_control_characters(well.name, keep_line_feeds=False)
        lines.append(f"{name[:WELL_NAME_WIDTH]:<{name_width}}{cells}")
        if not well.is_injector:
            oil += well.oil_rate * factors[1]
            water += well.water_rate * factors[2]
            gas += well.gas_rate * factors[3]

    totals = "".join(
        format_cell(value=value, width=width, decimals=3)
        for value, width in ((oil, widths[1]), (water, widths[2]), (gas, widths[3]))
    )
    lines.append(f"{'FIELD':<{name_width}}{'':>{widths[0]}}{totals}  (producers)")
    return "\n".join(lines)


def format_balance(*, components: Sequence[str], rows: Mapping[str, Sequence[Number]]) -> str:
    """
    Gives the material balance as a table with a column for each component.

    :param components: The component names.
    :param rows: The values of each row, by the row's label, in the order of `components`.
    :returns: The table.
    """
    heading = f"{'':<30}" + "".join(f"{name.upper():>18}" for name in components)
    lines = [heading, "-" * len(heading)]
    for label, values in rows.items():
        lines.append(f"{label:<30}" + "".join(f"{value:>18.6e}" for value in values))
    return "\n".join(lines)
