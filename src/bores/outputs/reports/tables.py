"""The text of the reports: fixed-width lines with a header, built from the numbers of a step."""

from __future__ import annotations

import datetime
import math
import typing
from collections.abc import Mapping, Sequence

from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.monitoring.reports import StepReport, WellReport

__all__ = [
    "format_balance",
    "format_step_header",
    "format_step_row",
    "format_well_rows",
    "get_date",
]

STEP_TABLE_COLUMNS = (
    ("STEP", 6),
    ("TIME(DAYS)", 12),
    ("DATE", 12),
    ("DT(DAYS)", 11),
    ("CUTS", 5),
    ("NEWTON", 7),
    ("PRESSURE MIN", 13),
    ("AVERAGE", 12),
    ("MAX", 12),
    ("MASS BALANCE", 13),
)
"""The columns of the step table: heading and width."""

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


def format_step_header() -> str:
    """
    Gives the heading of the step table.

    :returns: Two lines: the headings, and a rule under them.
    """
    heading = "".join(f"{name:>{width}}" for name, width in STEP_TABLE_COLUMNS)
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
        f"{report.minimum_pressure:>13.2f}",
        f"{report.average_pressure:>12.2f}",
        f"{report.maximum_pressure:>12.2f}",
        f"{balance:>13.3e}",
    )
    return "".join(cells)


def format_well_rows(*, wells: Sequence[WellReport], time: Number, step: Integer) -> str:
    """
    Gives the wells at a step: a heading line and one line for each well, and one for the field.

    :param wells: The wells of the step.
    :param time: The elapsed time in days.
    :param step: The step number.
    :returns: The text, or an empty one for a run without wells.
    """
    if not wells:
        return ""

    lines = [
        f"WELLS AT STEP {step}, TIME {time:.4f} DAYS",
        f"{'WELL':<12}{'BHP':>12}{'OIL RATE':>14}{'WATER RATE':>14}{'GAS RATE':>14}"
        f"{'OIL TOTAL':>16}{'WATER TOTAL':>16}{'GAS TOTAL':>16}",
    ]
    oil = water = gas = 0.0
    for well in wells:
        lines.append(
            f"{well.name[:11]:<12}{well.bottom_hole_pressure:>12.2f}"
            f"{well.oil_rate:>14.3f}{well.water_rate:>14.3f}"
            f"{well.gas_rate:>14.3f}{well.cumulative_oil:>16.2f}"
            f"{well.cumulative_water:>16.2f}{well.cumulative_gas:>16.2f}"
        )
        if not well.is_injector:
            oil += well.oil_rate
            water += well.water_rate
            gas += well.gas_rate
    lines.append(f"{'FIELD':<12}{'':>12}{oil:>14.3f}{water:>14.3f}{gas:>14.3f}  (producers)")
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
