"""
Threshold pressures (`THPRES`) of the connections.

`build_threshold_pressures` gives every connection the threshold of the pair of equilibration
regions its two cells belong to, once, when the solver workspace is built. A pair the deck gives
without a pressure is left as `NaN`, and `resolve_default_threshold_pressures` then fills it with
the pressure difference the initial state has across the boundary of the two regions, the largest
potential difference of any phase over any connection between them, so that nothing flows across
the boundary at the start. The Newton loop only reads the result.
"""

import typing

import numpy as np

from bores.reservoir.equilibrium.threshold_pressures import RegionThresholdPressures, get_pair_keys
from bores.solvers.assembly.topology import ActiveCells, Connections
from bores.types import (
    IntCellArray,
    NumberArray,
    OneDimension,
    UnitSystem,
)

if typing.TYPE_CHECKING:
    from bores.solvers.workspace import SolverWorkspace

__all__ = ["build_threshold_pressures", "resolve_default_threshold_pressures"]


def build_threshold_pressures(
    *,
    connections: Connections,
    active: ActiveCells,
    equilibrium_region: IntCellArray | None,
    table: RegionThresholdPressures | None,
    unit_system: UnitSystem,
) -> NumberArray[OneDimension]:
    """
    The threshold pressure of every connection, from the regions of the cells it joins.

    :param connections: The connections of the model.
    :param active: The map between cells and rows.
    :param equilibrium_region: The equilibration region number of each cell, `None` if the model
        has none, in which case no connection has a threshold.
    :param table: The thresholds between pairs of regions, `None` for none.
    :param unit_system: The unit system the model runs in, which the thresholds are converted to.
    :returns: Shape `(n_connections,)`. The threshold of each connection, zero for one between
        cells of the same region or of a pair without a threshold, `NaN` where the deck defaults
        the threshold of the pair.
    """
    thresholds = np.zeros(connections.get_count(), dtype=np.float64)
    if table is None or equilibrium_region is None or thresholds.shape[0] == 0:
        return thresholds  # type: ignore[return-value]

    table = table.convert(unit_system)
    regions = np.asarray(equilibrium_region)[active.row_to_cell]
    keys = get_pair_keys(
        first=regions[connections.rows[:, 0]],  # type: ignore[arg-type]
        second=regions[connections.rows[:, 1]],  # type: ignore[arg-type]
    )
    position = np.searchsorted(table.pair_keys, keys)
    position = np.minimum(position, table.pair_keys.shape[0] - 1)
    joins_pair = table.pair_keys[position] == keys
    thresholds[joins_pair] = table.pressures[position[joins_pair]]
    return thresholds  # type: ignore[return-value]


def resolve_default_threshold_pressures(
    *,
    workspace: "SolverWorkspace",
    equilibrium_region: IntCellArray,
) -> None:
    """
    Fills the thresholds that the deck defaults with the initial pressure difference between the
    regions, in place.

    The threshold of a pair of regions is the largest absolute potential difference, over the
    phases of the model and the connections between the two regions, that the initial state has.
    Every connection between the two regions then gets that one value.

    :param workspace: The solver workspace at the initial state. Its properties are evaluated
        here.
    :param equilibrium_region: The equilibration region number of each cell.
    """
    from bores.solvers.assembly.properties import evaluate_properties

    connections = workspace.topology.connections
    thresholds = connections.threshold_pressure
    defaulted = np.isnan(thresholds)
    if not defaulted.any():
        return

    evaluate_properties(workspace=workspace)
    properties = workspace.properties
    rows = connections.rows[defaulted]
    owners = rows[:, 0]
    neighbours = rows[:, 1]
    largest = np.zeros(rows.shape[0], dtype=np.float64)
    for phase, equation in enumerate(workspace.phase_system.component_row):
        if equation < 0:
            continue
        potential = (
            properties.phase_pressures[owners, phase]
            - properties.phase_pressures[neighbours, phase]
            - 0.5
            * (properties.densities[owners, phase] + properties.densities[neighbours, phase])
            * connections.depth_difference[defaulted]
        )
        largest = np.maximum(largest, np.abs(potential))

    cell_regions = np.asarray(equilibrium_region)[workspace.topology.active.row_to_cell]
    keys = get_pair_keys(first=cell_regions[owners], second=cell_regions[neighbours])  # type: ignore[arg-type]
    pair_keys, inverse = np.unique(keys, return_inverse=True)
    pair_largest = np.zeros(pair_keys.shape[0], dtype=np.float64)
    np.maximum.at(pair_largest, inverse, largest)
    thresholds[defaulted] = pair_largest[inverse]
