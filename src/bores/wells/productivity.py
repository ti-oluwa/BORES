"""
The productivity index of a well, read from the conditions of the cells it perforates.

A run makes these conditions available to a schedule action under `CELL_CONDITIONS_KEY` in
`ScheduleContext.extra`, as a function of the cells asked for. `SetProductivityIndex` (`WELPI`)
reads them.
"""

import typing

import numpy as np

from bores.types import (
    Boolean,
    FluidPhase,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "CELL_CONDITIONS_KEY",
    "CellConditions",
    "ConditionsReader",
    "compute_productivity_index",
]


CELL_CONDITIONS_KEY = "cell_conditions"
"""The key of `ScheduleContext.extra` that holds the function reading the conditions of cells."""


class CellConditions(typing.NamedTuple):
    """The conditions of some cells, as the well connections in them see them."""

    mobilities: NumberArray[TwoDimensions]
    """Shape `(n_cells, 3)`. Relative permeability over viscosity of the oil, water and gas, zero
    for a phase the model does not have or a cell the solver has no row for."""

    volume_factors: NumberArray[TwoDimensions]
    """Shape `(n_cells, 3)`. Formation volume factor of the oil, water and gas, one for a phase the
    model does not have."""

    solution_gas_oil_ratios: NumberArray[OneDimension]
    """Shape `(n_cells,)`. Gas the oil holds, per volume of oil at the surface."""

    vaporized_oil_gas_ratios: NumberArray[OneDimension]
    """Shape `(n_cells,)`. Oil the gas holds, per volume of gas at the surface."""

    solution_gas_water_ratios: NumberArray[OneDimension]
    """Shape `(n_cells,)`. Gas the water holds, per volume of water at the surface."""

    vaporized_water_gas_ratios: NumberArray[OneDimension]
    """Shape `(n_cells,)`. Water the gas holds, per volume of gas at the surface."""


ConditionsReader: typing.TypeAlias = typing.Callable[[IntArray[OneDimension]], CellConditions]
"""A function that reads the conditions of the cells whose indices it is given, for the state the
run is at."""

OIL: Integer = 0
"""Column of the oil in the arrays of `CellConditions`."""

WATER: Integer = 1
"""Column of the water in the arrays of `CellConditions`."""

GAS: Integer = 2
"""Column of the gas in the arrays of `CellConditions`."""


def compute_productivity_index(
    *,
    conditions: CellConditions,
    well_indices: NumberArray[OneDimension],
    phases: typing.Sequence[FluidPhase],
    is_injector: Boolean,
    radial_flow_constant: Number,
    stb_to_volume_factor: Number,
) -> Number:
    """
    Computes how much a well flows at the surface for a unit of pressure difference between its
    connections' cells and its connections.

    A producer's index is the surface volume rate of the phases it is asked for, counting what a
    phase carries in another (the gas in solution in the oil, the oil in the vaporized gas), as
    the well's rate is. An injector's index is that of the phase it injects, which flows with the
    total mobility of the cell.

    :param conditions: The conditions of the cell of each connection, in the connections' order.
    :param well_indices: Shape `(n_connections,)`. The well index of each connection.
    :param phases: The phases the index is of: one, or oil and water for a liquid index.
    :param is_injector: Whether the well injects.
    :param radial_flow_constant: Multiplies a well index and a mobility into a reservoir volume
        rate for a unit of pressure.
    :param stb_to_volume_factor: Reservoir volume of one surface barrel of oil or water.
    :returns: The index, in surface volume per time per pressure, with gas by the volume it fills at
        the surface.
    """
    mobilities = conditions.mobilities
    factors = conditions.volume_factors
    oil = mobilities[:, OIL] / (factors[:, OIL] * stb_to_volume_factor)
    water = mobilities[:, WATER] / (factors[:, WATER] * stb_to_volume_factor)
    gas = mobilities[:, GAS] / factors[:, GAS]
    if is_injector:
        total = mobilities.sum(axis=1)
        (phase,) = phases
        stream = {
            FluidPhase.OIL: total / (factors[:, OIL] * stb_to_volume_factor),
            FluidPhase.WATER: total / (factors[:, WATER] * stb_to_volume_factor),
            FluidPhase.GAS: total / factors[:, GAS],
        }[phase]
    else:
        stream = np.zeros_like(oil)
        if FluidPhase.OIL in phases:
            stream += oil + gas * conditions.vaporized_oil_gas_ratios
        if FluidPhase.WATER in phases:
            stream += water + gas * conditions.vaporized_water_gas_ratios
        if FluidPhase.GAS in phases:
            stream += (
                gas
                + oil * conditions.solution_gas_oil_ratios
                + water * conditions.solution_gas_water_ratios
            )
    return float(radial_flow_constant * np.dot(well_indices, stream))
