"""An output plan from the keywords of a deck: what it asks to be written, and how often."""

import logging
import typing
from collections.abc import Sequence
from pathlib import Path

from bores.outputs.reports.formats import WellTable
from bores.outputs.restart import RestartCadence, RestartMode, RestartSchedule
from bores.types import Boolean, Number

if typing.TYPE_CHECKING:
    from bores.deck import DeckFile
    from bores.outputs.run import OutputPlan
    from bores.simulation.runspec.options.output import OutputOptions, ReportRequest

__all__ = ["get_restart_cadence", "get_restart_schedule", "load_output_plan", "make_output_plan"]

logger = logging.getLogger(__name__)

HANDLED_RESTART_MNEMONICS = frozenset({"BASIC", "FREQ", "NORST"})
"""The `RPTRST` mnemonics that decide when a restart group is written. The others ask for more
arrays in it, which a restart file does not hold."""

POSITION_OF_BASIC = 0
"""Where `BASIC` is among the positional items of an old-style `RPTRST`."""

POSITION_OF_FREQ = 5
"""Where `FREQ` is among those items."""


def read_restart_request(
    *, request: "ReportRequest"
) -> tuple[Number | None, Number | None, Boolean]:
    """
    Reads what one `RPTRST` says about when the restart file is written.

    :param request: The `RPTRST` request.
    :returns: The `BASIC` it gives and the `FREQ` it gives, `None` for one it leaves out, and
        whether it asks for arrays with no say on when.
    """
    levels = {name.upper(): level for name, level in request.mnemonics}
    basic = levels.get("BASIC")
    frequency = levels.get("FREQ")
    # A position the deck leaves to its default is `None` and keeps its place
    positional = list(request.flags)
    if basic is None and len(positional) > POSITION_OF_BASIC:
        basic = positional[POSITION_OF_BASIC]

    if frequency is None and len(positional) > POSITION_OF_FREQ:
        frequency = positional[POSITION_OF_FREQ]

    asked = bool(levels) or any(flag for flag in positional)
    return basic, frequency, asked


def make_restart_cadence(
    *, basic: Number | None, frequency: Number | None, asked: Boolean
) -> RestartCadence | None:
    """
    Turns the `BASIC` and `FREQ` in force into a cadence.

    `BASIC` 0 writes none, 1 and 2 at every report step, 3 at every `FREQ`th report step, 4 at the
    first report step of each year, 5 at the first of each month, each of the last two at every
    `FREQ`th of them, and 6 at every time step.

    :param basic: The `BASIC` in force, `None` if no `RPTRST` gave one.
    :param frequency: The `FREQ` in force, `None` if none was given.
    :param asked: Whether arrays were asked for.
    :returns: The cadence, `None` for no restart file.
    """
    if basic is None:
        # Arrays were asked for with no say on when, which is every report step
        return RestartCadence() if asked else None

    mode = int(basic)
    every = max(1, int(frequency or 1))
    if mode <= 0:
        return None
    if mode in (1, 2):
        return RestartCadence()
    if mode == 3:
        return RestartCadence(frequency=every)
    if mode == 4:
        return RestartCadence(mode=RestartMode.YEARLY, frequency=every)
    if mode == 5:
        return RestartCadence(mode=RestartMode.MONTHLY, frequency=every)
    return RestartCadence(mode=RestartMode.EVERY_STEP)


def get_restart_cadence(*, request: "ReportRequest") -> RestartCadence | None:
    """
    Reads how often the restart file is written from one `RPTRST`.

    :param request: The `RPTRST` request.
    :returns: The cadence, `None` for no restart file.
    """
    basic, frequency, asked = read_restart_request(request=request)
    return make_restart_cadence(basic=basic, frequency=frequency, asked=asked)


def get_restart_schedule(
    *, requests: Sequence["ReportRequest"]
) -> RestartCadence | RestartSchedule | None:
    """
    Reads how often the restart file is written from every `RPTRST` of the deck, in the order
    they take effect. A `BASIC` or `FREQ` that a later one leaves out stays as it was.

    :param requests: The `RPTRST` requests, ascending by the time they take effect.
    :returns: A cadence if it is the same from the start to the end, a schedule of cadences if
        it changes, `None` if the deck never asks for a restart file.
    """
    basic: Number | None = None
    frequency: Number | None = None
    asked = False
    entries: list[tuple[Number, RestartCadence | None]] = []
    for request in requests:
        new_basic, new_frequency, new_asked = read_restart_request(request=request)
        basic = new_basic if new_basic is not None else basic
        frequency = new_frequency if new_frequency is not None else frequency
        asked = asked or new_asked
        entries.append((
            request.time,
            make_restart_cadence(basic=basic, frequency=frequency, asked=asked),
        ))

    if not entries:
        return None
    cadences = {cadence for _, cadence in entries}
    if len(cadences) == 1 and entries[0][0] <= 0:
        return entries[0][1]
    return RestartSchedule(entries=tuple(entries))


def load_output_plan(
    *,
    deck_file: "DeckFile",
    directory: str | Path,
    name: str | None = None,
    options: "OutputOptions | None" = None,
    **changes: typing.Any,
) -> "OutputPlan":
    """
    Makes the plan a deck asks for.

    The restart file follows `RPTRST`: when there is none, none is written. The grid file is
    written unless `GRIDFILE` says its second item is off, the static properties file only with
    `INIT`, and the text form with `FMTOUT`. `RPTSCHED` with `WELLS` adds the well table. The case
    name is the name of the deck's file.

    :param deck_file: The deck.
    :param directory: Where the files go.
    :param name: The base name of the files. The name of the deck's file if left out.
    :param options: The deck's output options, read from the deck if left out.
    :param changes: Fields of the plan to set instead of what the deck says, such as `overwrite`.
    :returns: The plan.
    """
    from bores.simulation.runspec.deck import load_output_options

    options = options if options is not None else load_output_options(deck_file)
    return make_output_plan(options=options, directory=directory, name=name, **changes)


def make_output_plan(
    *,
    options: "OutputOptions",
    directory: str | Path,
    name: str | None = None,
    **changes: typing.Any,
) -> "OutputPlan":
    """
    Makes the plan that output options ask for. Options read from a deck give what
    `load_output_plan` describes. Others give the defaults of `OutputPlan`.

    :param options: The output options of a case.
    :param directory: Where the files go.
    :param name: The base name of the files, `options.file_name` if left out.
    :param changes: Fields of the plan to set instead of what the options say.
    :returns: The plan.
    """
    from bores.outputs.run import (
        DEFAULT_CASE_NAME,
        DEFAULT_REPORTS,
        OutputFormat,
        OutputPlan,
    )

    name = name or options.file_name or DEFAULT_CASE_NAME
    if not options.from_deck:
        return OutputPlan(**{"directory": directory, "name": name, **changes})

    restart: RestartCadence | RestartSchedule | None = None
    requests = [request for request in options.report_requests if request.keyword == "RPTRST"]
    if requests:
        restart = get_restart_schedule(requests=requests)

        extra = sorted({
            mnemonic.upper()
            for request in requests
            for mnemonic, _ in request.mnemonics
            if mnemonic.upper() not in HANDLED_RESTART_MNEMONICS
        })
        if extra:
            logger.warning(
                "`RPTRST` asks for %s, which the restart file does not hold. They are left out.",
                ", ".join(extra),
            )

    if options.write_grid_file:
        logger.warning("`GRIDFILE` asks for the old grid file, which is not written.")

    wants_wells = any(
        request.keyword == "RPTSCHED"
        and any(
            mnemonic.upper() == "WELLS" and level != 0 for mnemonic, level in request.mnemonics
        )
        for request in options.report_requests
    )
    if any(
        request.keyword in ("RPTSCHED", "RPTSOL")
        and (
            request.flags
            or any(mnemonic.upper() == "RESTART" for mnemonic, _ in request.mnemonics)
        )
        for request in options.report_requests
    ):
        logger.info(
            "`RPTSCHED` and `RPTSOL` ask for a restart file with `RESTART` or by position, which "
            "is not followed. `RPTRST` decides when the restart file is written."
        )

    if options.write_run_summary:
        logger.info(
            "`RUNSUM` asks for a table of the summary at the end of the run, which is not "
            "written. `SummaryReport.as_dataframe()` gives the table."
        )

    settings: dict[str, typing.Any] = {
        "directory": directory,
        "name": name,
        "formats": (OutputFormat.FORMATTED if options.formatted_output else OutputFormat.BINARY,),
        "restart": restart,
        "grid": options.write_extended_grid_file,
        "unified": not options.multiple_restart_files,
        "initial": options.write_initial_file,
        "report_steps_only": options.summary_at_reports_only,
        "reports": (*DEFAULT_REPORTS, WellTable()) if wants_wells else DEFAULT_REPORTS,
    }
    return OutputPlan(**{**settings, **changes})
