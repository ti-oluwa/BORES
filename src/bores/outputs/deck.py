"""An output plan from the keywords of a deck: what it asks to be written, and how often."""

import logging
import typing
from pathlib import Path

from bores.outputs.reports.formats import WellTable
from bores.outputs.restart import RestartCadence, RestartMode

if typing.TYPE_CHECKING:
    from bores.deck import DeckFile
    from bores.outputs.run import OutputPlan
    from bores.simulation.runspec.options.output import OutputOptions, ReportRequest

__all__ = ["build_output_plan", "get_restart_cadence"]

logger = logging.getLogger(__name__)

HANDLED_RESTART_MNEMONICS = frozenset({"BASIC", "FREQ", "NORST"})
"""The `RPTRST` mnemonics that decide when a restart group is written. The others ask for more
arrays in it, which a restart file does not hold."""

POSITION_OF_BASIC = 0
"""Where `BASIC` is among the positional items of an old-style `RPTRST`."""

POSITION_OF_FREQ = 5
"""Where `FREQ` is among those items."""


def get_restart_cadence(*, request: "ReportRequest") -> RestartCadence | None:
    """
    Reads how often the restart file is written from one `RPTRST`.

    `BASIC` 0 writes none, 1 and 2 at every report step, 3 at every `FREQ`th report step, 4 at the
    first report step of each year, 5 at the first of each month and 6 at every time step.

    :param request: The `RPTRST` request.
    :returns: The cadence, `None` for no restart file.
    """
    levels = {name.upper(): level for name, level in request.mnemonics}
    basic = levels.get("BASIC")
    frequency = levels.get("FREQ")
    positional = [item for item in request.flags if isinstance(item, (int, float))]
    if basic is None and len(positional) > POSITION_OF_BASIC:
        basic = positional[POSITION_OF_BASIC]

    if frequency is None and len(positional) > POSITION_OF_FREQ:
        frequency = positional[POSITION_OF_FREQ]

    if basic is None:
        # Arrays were asked for with no say on when, which Eclipse takes as every report step
        return RestartCadence() if levels or positional else None

    mode = int(basic)
    if mode <= 0:
        return None
    if mode in (1, 2):
        return RestartCadence()
    if mode == 3:
        return RestartCadence(frequency=max(1, int(frequency or 1)))
    if mode == 4:
        return RestartCadence(mode=RestartMode.YEARLY)
    if mode == 5:
        return RestartCadence(mode=RestartMode.MONTHLY)
    return RestartCadence(mode=RestartMode.EVERY_STEP)


def build_output_plan(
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
    from bores.outputs.run import (
        DEFAULT_CASE_NAME,
        DEFAULT_REPORTS,
        OutputFormat,
        OutputPlan,
    )
    from bores.simulation.runspec.deck import load_output_options

    options = options if options is not None else load_output_options(deck_file)
    if name is None:
        path = deck_file.path
        name = Path(path).stem if path is not None else DEFAULT_CASE_NAME

    restart: RestartCadence | None = None
    requests = [request for request in options.report_requests if request.keyword == "RPTRST"]
    if requests:
        restart = get_restart_cadence(request=requests[0])
        later = [request for request in requests[1:] if request != requests[0]]
        if later:
            logger.warning(
                "The deck changes `RPTRST` %d more time(s) after it first sets it. The restart "
                "file follows the first.",
                len(later),
            )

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

    grid_off = deck_file.has("GRIDFILE") and not options.write_extended_grid_file
    wants_wells = any(
        request.keyword == "RPTSCHED"
        and any(mnemonic.upper() == "WELLS" and level for mnemonic, level in request.mnemonics)
        for request in options.report_requests
    )
    settings: dict[str, typing.Any] = {
        "directory": directory,
        "name": name,
        "formats": (OutputFormat.FORMATTED if options.formatted_output else OutputFormat.BINARY,),
        "restart": restart,
        "grid": not grid_off,
        "initial": options.write_initial_file,
        "reports": (*DEFAULT_REPORTS, WellTable()) if wants_wells else DEFAULT_REPORTS,
    }
    return OutputPlan(**{**settings, **changes})
