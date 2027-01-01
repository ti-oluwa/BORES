"""
What a run knows that the state of its reservoir and its wells does not, and a group holds.
"""

import typing

import numpy as np

from bores.reservoir.equilibrium.threshold_pressures import get_pair_keys
from bores.types import (
    IntArray,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

if typing.TYPE_CHECKING:
    from bores.reservoir.boundary.compile import CompiledBoundaryConditions
    from bores.reservoir.boundary.workspace import AquiferWorkspace

__all__ = [
    "RestartAquifers",
    "RestartDetails",
    "build_threshold_pressure_matrix",
]


class RestartAquifers(typing.NamedTuple):
    """The analytic aquifers of a run at the time a group is written."""

    compiled: "CompiledBoundaryConditions"
    """The compiled boundary conditions, which hold the aquifers."""

    workspace: "AquiferWorkspace"
    """The state of the aquifers at the last accepted step."""

    flux_values: NumberArray[OneDimension]
    """The rate of each boundary face at the last accepted step, which the rate of an aquifer is
    the sum of."""


class RestartDetails(typing.NamedTuple):
    """What a run knows that the state of its reservoir and its wells does not."""

    water_relative_permeability: NumberArray[OneDimension] | None = None
    """`krw` of every cell, `None` to leave `WATKR` out."""

    oil_relative_permeability: NumberArray[OneDimension] | None = None
    """`kro` of every cell, `None` to leave `OILKR` out."""

    gas_relative_permeability: NumberArray[OneDimension] | None = None
    """`krg` of every cell, `None` to leave `GASKR` out."""

    maximum_water_capillary_pressure: NumberArray[OneDimension] | None = None
    """The largest oil-water capillary pressure of every cell's curve, as `SWATINIT` scaled it, in
    the unit of the model. `None` to leave `PPCW` out."""

    threshold_pressures: NumberArray[TwoDimensions] | None = None
    """Shape `(regions, regions)`, the threshold between each two equilibration regions, in the
    unit of the model. `None` to leave `THRESHPR` out."""

    aquifers: RestartAquifers | None = None
    """The analytic aquifers, `None` for a model without."""


def build_threshold_pressure_matrix(
    *,
    regions: IntArray[OneDimension],
    pair_keys: IntArray[OneDimension],
    pair_pressures: NumberArray[OneDimension],
    connection_regions: IntArray[TwoDimensions],
    connection_thresholds: NumberArray[OneDimension],
) -> NumberArray[TwoDimensions]:
    """
    Lays the threshold pressures out as a square of the equilibration regions.

    :param regions: The equilibration region of every cell, from 1.
    :param pair_keys: The pairs of regions the deck names, as `get_pair_keys` gives them.
    :param pair_pressures: The threshold of each pair, `NaN` where the deck defaults it.
    :param connection_regions: Shape `(connections, 2)`, the regions each connection joins.
    :param connection_thresholds: The threshold each connection was given, which is where a
        defaulted pair gets its value from.
    :returns: Shape `(regions, regions)`, symmetric, 0 for a pair without a threshold.
    """
    count = int(regions.max())
    matrix = np.zeros((count, count), dtype=np.float64)
    keys = get_pair_keys(first=connection_regions[:, 0], second=connection_regions[:, 1])  # type: ignore[arg-type]
    for key, pressure in zip(pair_keys.tolist(), pair_pressures.tolist(), strict=True):
        first, second = key >> 32, key & 0xFFFFFFFF
        if second > count:
            continue
        if np.isnan(pressure):
            joined = np.flatnonzero(keys == key)
            pressure = float(connection_thresholds[joined[0]]) if joined.shape[0] else 0.0
        matrix[first - 1, second - 1] = matrix[second - 1, first - 1] = pressure
    return matrix  # type: ignore[return-value]
