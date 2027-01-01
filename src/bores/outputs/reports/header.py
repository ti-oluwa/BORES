"""
The header and footer of the text reports of a run: the banner, what ran the run and what was run.

Everything is read once, when the run starts. A value that cannot be read is left out. The machine's
name and the deck's path are written here, in the local report, and nowhere else.
"""

from __future__ import annotations

import datetime
import os
import platform
import typing

import attrs
import numba
import numpy as np
import psutil

import bores
from bores.logs.utils import escape_control_characters
from bores.simulation.runspec.base import RunSpec
from bores.utils import format_duration

if typing.TYPE_CHECKING:
    from bores.simulation.monitoring.reports import RunInfo

__all__ = ["BANNER", "format_footer", "format_header", "format_resumed_header", "format_time"]

BANNER = r"""
          +------+------+------+
         /      /      /      /|
        +------+------+------+ |      ____     ____    _____    ______    _____
       /      /   o  /      /| +     |  _ \   / __ \  |  __ \  |  ____|  / ____|
      +------+------+------+ |/|     | |_) | | |  | | | |__) | | |__    | (___
      |      |      |      | + |     |  _ <  | |  | | |  _  /  |  __|    \___ \
      |      |      |      |/| +     | |_) | | |__| | | | \ \  | |____   ____) |
      +------+------+------+ |/|     |____/   \____/  |_|  \_\ |______| |_____/
      |      |      |      | + |
      |      |      |      |/| +     Black-Oil Reservoir Simulation Framework
      +------+------+------+ |/
      |      |      |      | +   /\
      |      |      |      |/   /  \
      +------+------+------+   (    )
                                `--'
"""
"""The art at the top of every text report, between its first and last line breaks."""

LICENCE = "GNU AGPL-3.0"
"""The licence BORES is given under."""

WEBSITE = "https://github.com/ti-oluwa/bores"
"""Where BORES is."""

LABEL_WIDTH = 21
"""Characters a label of the header takes."""

MAXIMUM_OPTIONS = 40
"""The most options that differ from their defaults which the header lists."""


def format_time(moment: datetime.datetime) -> str:
    """
    :param moment: A time with its time zone.
    :returns: The date and time with the offset from UTC, and the name of the zone where the
        system gives one.
    """
    offset = moment.strftime("%z")
    text = f"{moment:%Y-%m-%d %H:%M:%S}"
    if offset:
        text += f" UTC{offset[:3]}:{offset[3:5]}"

    name = moment.tzname()
    # A system with no name for the zone gives none, or repeats the offset
    if name and not name.startswith(("+", "-")):
        text += f" ({name})"
    return text


def read_value(read: typing.Callable[[], typing.Any]) -> typing.Any:
    """
    :param read: Reads one value from the system.
    :returns: The value, or `None` where the system cannot say.
    """
    try:
        return read()
    except Exception:
        return None


def describe_system() -> list[tuple[str, typing.Any]]:
    """:returns: What ran the run, as labels and values, `None` for what cannot be read."""
    libraries = ", ".join(
        f"{name} {version}"
        for name, version in (
            ("Python", read_value(platform.python_version)),
            ("numpy", read_value(lambda: np.__version__)),
            ("numba", read_value(lambda: numba.__version__)),
        )
        if version
    )
    system = " ".join(
        part
        for part in (
            read_value(platform.system),
            read_value(platform.release),
            read_value(platform.machine),
        )
        if part
    )
    cores = ", ".join(
        f"{count} {kind}"
        for count, kind in (
            (read_value(lambda: psutil.cpu_count(logical=False)), "physical"),
            (read_value(lambda: psutil.cpu_count(logical=True)), "logical"),
        )
        if count
    )
    memory = read_value(lambda: psutil.virtual_memory().total)
    threads = read_value(numba.get_num_threads)
    layer = read_value(numba.threading_layer)
    return [
        ("Software", libraries),
        ("Operating system", system),
        ("Machine", read_value(platform.node)),
        ("Cores", cores),
        ("Memory", f"{memory / 1024**3:.1f} GiB" if memory else None),
        ("Threads", f"{threads} numba" + (f" ({layer})" if layer else "") if threads else None),
        ("Process", read_value(os.getpid)),
    ]


def describe_changed_options(runspec: RunSpec) -> list[str]:
    """
    :param runspec: The run spec of the run.
    :returns: The options that differ from their defaults, as `group.name = value`, those with a
        simple value only.
    """
    defaults = RunSpec()
    changed: list[str] = []
    for group in attrs.fields(RunSpec):
        if not group.name.endswith("_options"):
            continue

        values, usual = getattr(runspec, group.name), getattr(defaults, group.name)
        if values is None or not attrs.has(type(values)):
            continue

        for option in attrs.fields(type(values)):
            if option.name.startswith("_") or option.name == "file_name":
                continue

            value = getattr(values, option.name)
            if not isinstance(value, (bool, int, float, str, type(None))):
                continue

            if value != getattr(usual, option.name, value):
                changed.append(f"{group.name.removesuffix('_options')}.{option.name} = {value}")
    return changed


def format_rows(rows: typing.Iterable[tuple[str, typing.Any]]) -> list[str]:
    """
    :param rows: Labels and values.
    :returns: A line for each row that has a value.
    """
    return [
        f"  {label:<{LABEL_WIDTH}}{escape_control_characters(str(value), keep_line_feeds=False)}"
        for label, value in rows
        if value not in (None, "")
    ]


def format_header(*, info: RunInfo, moment: datetime.datetime) -> str:
    """
    Gives the header of a text report.

    :param info: What the run is about.
    :param moment: When the report was started, with its time zone.
    :returns: The header lines.
    """
    rule = "=" * 80
    program = [
        ("Program", f"BORES {bores.__version__}"),
        ("Licence", LICENCE),
        ("Website", WEBSITE),
        ("Generated", format_time(moment)),
    ]
    grid = f"{info.n_cells} cells, {info.n_active_cells} active"
    if info.dimensions is not None:
        grid = f"{' x '.join(str(int(size)) for size in info.dimensions)}, {grid}"
    case = [
        ("Case", info.title),
        ("Deck", info.deck_path),
        ("Unit system", info.unit_system),
        ("Grid", grid),
        ("Phases", ", ".join(info.components)),
        ("Wells", info.n_wells),
    ]
    lines = [BANNER.strip("\n"), "", rule]
    lines += format_rows(program) + format_rows(describe_system()) + [rule] + format_rows(case)
    changed = read_value(lambda: describe_changed_options(info.runspec)) or []
    if changed:
        lines.append("  Options that are not the default")
        lines += [f"    {text}" for text in changed[:MAXIMUM_OPTIONS]]
        if len(changed) > MAXIMUM_OPTIONS:
            lines.append(f"    and {len(changed) - MAXIMUM_OPTIONS} more")
    lines.append(rule)
    return "\n".join(lines)


def format_resumed_header(*, moment: datetime.datetime) -> str:
    """
    :param moment: When the run was continued, with its time zone.
    :returns: The line that a continued run adds to a report that is there.
    """
    return f"\nBORES {bores.__version__}, continued {format_time(moment)}"


def format_footer(*, started: datetime.datetime, moment: datetime.datetime) -> str:
    """
    :param started: When the run started.
    :param moment: Now, with its time zone.
    :returns: The last lines of a report.
    """
    elapsed = format_duration((moment - started).total_seconds())
    return f"\nEnd of report  {format_time(moment)}, elapsed {elapsed}"
