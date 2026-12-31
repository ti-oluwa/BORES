"""Debug log of the wells a step opened or shut, with the reason when the solver or a limit did it."""

import logging

from bores.solvers.workspace import SolverWorkspace
from bores.types import IntArray, Integer, Number, OneDimension
from bores.wells.base import CompletionStatus
from bores.wells.controls import EconomicQuantity, LimitKind
from bores.wells.runtime.compile import (
    ECONOMIC_QUANTITY_FROM_TAG,
    UNSET_INT,
    get_well_open_status,
)

__all__ = ["is_logging_changes", "log_well_changes", "read_open_statuses"]

logger = logging.getLogger(__name__)

STATUS_VERBS = {
    CompletionStatus.OPEN: "opened",
    CompletionStatus.SHUT: "shut",
    CompletionStatus.STOP: "stopped",
}
"""What is said of a well that went to each status."""

QUANTITY_LABELS = {
    EconomicQuantity.WATER_CUT: "WCUT",
    EconomicQuantity.GOR: "GOR",
    EconomicQuantity.WATER_GAS_RATIO: "WGR",
    EconomicQuantity.OIL_RATE: "oil rate",
    EconomicQuantity.GAS_RATE: "gas rate",
}
"""How the economic limits are named in the log."""


def is_logging_changes() -> bool:
    """
    :returns: Whether the debug log of this module is on, which the run asks once a step before it
        reads any status.
    """
    return logger.isEnabledFor(logging.DEBUG)


def read_open_statuses(*, workspace: SolverWorkspace) -> IntArray[OneDimension] | None:
    """
    Copies the open status of every well.

    :param workspace: The solver workspace.
    :returns: The statuses, `None` for a run without wells.
    """
    terms = workspace.wells
    return None if terms is None else terms.compiled.open_statuses.copy()


def describe_limit_violation(*, workspace: SolverWorkspace, row: Integer) -> str | None:
    """
    Says which economic limit a well was shut by, with the value the step flowed at.

    :param workspace: The solver workspace, whose well rates are those the step flowed at.
    :param row: The well's row.
    :returns: Such as `"WCUT 0.91 > 0.9"`, or `None` if the well has no active economic limit.
    """
    terms = workspace.wells
    assert terms is not None
    limit_row = int(terms.workspace.active_limit_rows[row])
    limits = terms.compiled.controls.limits
    if limit_row == UNSET_INT or limits.kinds[limit_row] != LimitKind.ECONOMIC:
        return None

    quantity = ECONOMIC_QUANTITY_FROM_TAG[int(limits.quantities[limit_row])]
    oil = abs(float(terms.workspace.surface_oil_rates[row]))
    water = abs(float(terms.workspace.surface_water_rates[row]))
    gas = abs(float(terms.workspace.surface_gas_rates[row]))
    inf = float("inf")
    if quantity is EconomicQuantity.OIL_RATE:
        return f"{QUANTITY_LABELS[quantity]} {oil:g} < {float(limits.min_values[limit_row]):g}"
    if quantity is EconomicQuantity.GAS_RATE:
        return f"{QUANTITY_LABELS[quantity]} {gas:g} < {float(limits.min_values[limit_row]):g}"
    if quantity is EconomicQuantity.WATER_CUT:
        value = water / (oil + water) if oil + water > 0 else 0.0
    elif quantity is EconomicQuantity.GOR:
        value = gas / oil if oil > 0 else (inf if gas > 0 else 0.0)
    else:
        value = water / gas if gas > 0 else (inf if water > 0 else 0.0)
    return f"{QUANTITY_LABELS[quantity]} {value:g} > {float(limits.max_values[limit_row]):g}"


def log_well_changes(
    *,
    workspace: SolverWorkspace,
    before: IntArray[OneDimension],
    after: IntArray[OneDimension],
    time: Number,
    by_solver: bool,
) -> None:
    """
    Logs, at DEBUG, each well whose open status differs between two readings. The caller reads
    the statuses only when DEBUG is on.

    :param workspace: The solver workspace.
    :param before: The statuses before.
    :param after: The statuses after.
    :param time: The simulation time reached, in days.
    :param by_solver: Whether the solver's step made the change (an economic limit or a group
        shut-in) and not a schedule action.
    """
    terms = workspace.wells
    if terms is None:
        return

    names = terms.compiled.names
    for row in (before != after).nonzero()[0].tolist():
        status = get_well_open_status(tag=int(after[row]))
        if not by_solver:
            cause = "by the schedule"
        else:
            violation = describe_limit_violation(workspace=workspace, row=row)
            cause = (
                f"by an economic limit ({violation})"
                if violation is not None
                else "by a group limit"
            )
        logger.debug("Well %s %s %s at t=%g d.", names[row], STATUS_VERBS[status], cause, time)
