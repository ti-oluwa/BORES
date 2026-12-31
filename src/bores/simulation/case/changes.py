"""
Debug log of the wells a step's solve opened or shut, and the connections it closed or reopened,
with the economic limit or the group limit that did it. What a schedule action changes is logged
by the action, through `bores.schedule.changes`.
"""

import numpy as np

from bores.grids.base import Grid
from bores.schedule.changes import log_change
from bores.solvers.workspace import SolverWorkspace
from bores.types import IntArray, Integer, Number, OneDimension
from bores.wells.base import CompletionStatus
from bores.wells.changes import describe_cells
from bores.wells.controls import EconomicQuantity, LimitKind
from bores.wells.runtime.compile import (
    ECONOMIC_QUANTITY_FROM_TAG,
    UNSET_INT,
    get_well_open_status,
)

__all__ = [
    "log_connection_changes",
    "log_limit_changes",
    "read_connection_statuses",
    "read_open_statuses",
]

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
    EconomicQuantity.LIQUID_INJECTION_RATE: "injection rate",
    EconomicQuantity.GAS_INJECTION_RATE: "injection rate",
}
"""How the economic limits are named in the log."""


def read_open_statuses(*, workspace: SolverWorkspace) -> IntArray[OneDimension] | None:
    """
    Copies the open status of every well.

    :param workspace: The solver workspace.
    :returns: The statuses, `None` for a run without wells.
    """
    terms = workspace.wells
    return None if terms is None else terms.compiled.open_statuses.copy()


def read_connection_statuses(*, workspace: SolverWorkspace) -> IntArray[OneDimension] | None:
    """
    Copies the open status of every connection.

    :param workspace: The solver workspace.
    :returns: The statuses, `None` for a run without wells.
    """
    terms = workspace.wells
    return None if terms is None else terms.compiled.perforations.completion_statuses.copy()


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

    quantity = ECONOMIC_QUANTITY_FROM_TAG[int(limits.quantities[limit_row])]  # type: ignore[arg-type]
    oil = abs(float(terms.workspace.surface_oil_rates[row]))
    water = abs(float(terms.workspace.surface_water_rates[row]))
    gas = abs(float(terms.workspace.surface_gas_rates[row]))
    inf = float("inf")
    if quantity in (
        EconomicQuantity.LIQUID_INJECTION_RATE,
        EconomicQuantity.GAS_INJECTION_RATE,
    ):
        injected = oil + water + gas
        return (
            f"{QUANTITY_LABELS[quantity]} {injected:g} < {float(limits.min_values[limit_row]):g}"
        )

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


def log_limit_changes(
    *,
    workspace: SolverWorkspace,
    before: IntArray[OneDimension],
    after: IntArray[OneDimension],
    time: Number,
    time_unit: str,
) -> None:
    """
    Logs, at DEBUG, each well whose open status differs between two readings taken either side of
    a solve, with the economic limit or group limit that did it. The caller reads the statuses
    only when `is_logging_changes()`.

    :param workspace: The solver workspace.
    :param before: The statuses before the solve.
    :param after: The statuses after it.
    :param time: The simulation time reached.
    :param time_unit: The label of the unit of `time`.
    """
    terms = workspace.wells
    if terms is None:
        return

    names = terms.compiled.names
    for row in (before != after).nonzero()[0].tolist():
        status = get_well_open_status(tag=int(after[row]))
        violation = describe_limit_violation(workspace=workspace, row=row)
        log_change(
            subject=f"Well {names[row]}",
            change=STATUS_VERBS[status],
            time=time,
            time_unit=time_unit,
            cause=f"an economic limit ({violation})" if violation is not None else "a group limit",
        )


def log_connection_changes(
    *,
    workspace: SolverWorkspace,
    before: IntArray[OneDimension],
    after: IntArray[OneDimension],
    grid: Grid,
    time: Number,
    time_unit: str,
) -> None:
    """
    Logs, at DEBUG, each well that had connections closed or reopened between two readings taken
    either side of a solve, with the connections (the first few, and the count) and the economic
    limit that was violated. The caller reads the statuses only when `is_logging_changes()`.

    :param workspace: The solver workspace.
    :param before: The connection statuses before the solve.
    :param after: The statuses after it.
    :param grid: The grid, which turns a connection's cell into its position.
    :param time: The simulation time reached.
    :param time_unit: The label of the unit of `time`.
    """
    terms = workspace.wells
    if terms is None:
        return

    changed = np.flatnonzero(before != after)
    if changed.shape[0] == 0:
        return

    perforations = terms.compiled.perforations
    names = terms.compiled.names
    rows_of_wells = np.searchsorted(perforations.well_offsets, changed, side="right") - 1
    for well_row in np.unique(rows_of_wells).tolist():
        violation = describe_limit_violation(workspace=workspace, row=well_row)
        well_changed = changed[rows_of_wells == well_row]
        cause = "a workover" if violation is None else f"a workover ({violation})"
        if (
            violation is None
            and (perforations.connection_limit_actions[well_changed] != UNSET_INT).any()
        ):
            cause = "an economic limit of the connection"

        for opened, verb in ((True, "reopened"), (False, "closed")):
            moved = well_changed[(after[well_changed] == 1) == opened]
            if moved.shape[0] == 0:
                continue

            cells = perforations.cell_indices[moved].tolist()
            where = describe_cells(cells=cells, grid=grid)
            log_change(
                subject=f"Well {names[well_row]}",
                change=f"connection {where} {verb}"
                if moved.shape[0] == 1
                else f"{moved.shape[0]} connections {verb} ({where})",
                time=time,
                time_unit=time_unit,
                cause=cause,
            )
