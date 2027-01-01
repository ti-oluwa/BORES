"""
What a restart group holds beyond the flowing solution and the wells: the threshold pressures
between equilibration regions and the records of the analytic aquifers.

The layout of the aquifer records is that of the files a reference simulator writes. An item
BORES has no value for is 0.

- `IAAQ`, 18 integers an aquifer: 0 connections, 1 water PVT table, 9 one for Carter-Tracy, 10 the
  influence table (1 for the built-in one, 0 for a table of the deck, whose number is not kept),
  11 one.
- `SAAQ`, 24 reals: 0 compressibility, 1 initial water volume (Fetkovich) or inner radius
  (Carter-Tracy), 2 productivity index or permeability, 3 time constant or porosity, 4 initial
  pressure, 5 datum depth, and for Carter-Tracy 6 thickness, 7 angle over 360, 8 water density,
  9 water viscosity.
- `XAAQ`, 10 doubles: 0 rate, 1 pressure of the aquifer (at its datum), 2 cumulative influx,
  3 area of all connections, and for Carter-Tracy 4 dimensionless time for each unit of time,
  5 influx constant, 8 dimensionless time, 9 dimensionless pressure.
- `ICAQ`, 7 integers a connection: `i`, `j`, `k`, the cell counted with `k` fastest, the face
  (1 to 6 for `I-`, `I+`, `J-`, `J+`, `K-`, `K+`) and two zeros.
- `SCAQ`, 2 reals a connection: the share of the influx and the share of the area.

`ICAQNUM` and `SCAQNUM` hold the number of the aquifer the record after them belongs to.
"""

import logging
import typing

import numpy as np

from bores.logs.utils import warn_once
from bores.outputs.records import ElementType, RecordWriter
from bores.outputs.units import FileQuantity
from bores.reservoir.boundary.aquifers import carter_tracy
from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.compile import CARTER_TRACY_AQUIFER_KIND
from bores.reservoir.equilibrium.threshold_pressures import get_pair_keys
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

if typing.TYPE_CHECKING:
    from bores.reservoir.boundary.compile import CompiledBoundaryConditions
    from bores.reservoir.boundary.workspace import AquiferWorkspace

__all__ = [
    "AQUIFER_ITEMS",
    "RestartAquifers",
    "RestartDetails",
    "build_threshold_pressure_matrix",
    "write_aquifers",
]

logger = logging.getLogger(__name__)

AQUIFER_ITEMS = (18, 24, 10, 7, 2)
"""Items of `IAAQ`, `SAAQ` and `XAAQ` for each aquifer, and of `ICAQ` and `SCAQ` for each
connection."""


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


def get_dimensionless_pressure(
    *, compiled: "CompiledBoundaryConditions", row: Integer, time: Number
) -> Number:
    """
    Gives the influence function of a Carter-Tracy aquifer at a dimensionless time, as its
    recurrence reads it.

    :param compiled: The compiled boundary conditions.
    :param row: The aquifer's row.
    :param time: The dimensionless time.
    :returns: `pD`, 0 at time 0.
    """
    aquifers = compiled.aquifers
    if not time > 0.0:
        return 0.0

    start, end = aquifers.influence_table_offsets[row], aquifers.influence_table_offsets[row + 1]
    if end > start:
        return carter_tracy.compute_tabulated_dimensionless_pressure(
            time,
            aquifers.influence_table_times[start:end],
            aquifers.influence_table_pressures[start:end],
        )[0]
    if aquifers.bounded[row] and time >= carter_tracy.compute_bounded_aquifer_threshold(
        r_ed=aquifers.dimensionless_radius_ratios[row]
    ):
        return carter_tracy.compute_finite_dimensionless_pressure(
            t_d=time,
            betas=aquifers.bessel_roots[row],
            pd_coefficients=aquifers.pd_coefficients[row],
            linear_coefficient=aquifers.linear_coefficients[row],
            constant_coefficient=aquifers.constant_coefficients[row],
        )
    return carter_tracy.compute_infinite_dimensionless_pressure(time)


def write_aquifers(
    *,
    writer: RecordWriter,
    aquifers: RestartAquifers,
    dimensions: tuple[Integer, Integer, Integer],
    factors: typing.Mapping[FileQuantity, Number],
) -> tuple[Integer, Integer]:
    """
    Adds the records of the analytic aquifers. An aquifer that lacks a physical property the
    records state (one given only by its calibrated constants) is left out, with a warning.

    :param writer: The writer of the restart file.
    :param aquifers: The aquifers at the time of the group.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param factors: The number to multiply each kind of quantity of the model by.
    :returns: The number of aquifers written and the most connections of one of them.
    """
    compiled, workspace = aquifers.compiled, aquifers.workspace
    table = compiled.aquifers
    nx, ny, nz = dimensions
    pressure_factor = factors[FileQuantity.PRESSURE]
    volume = factors[FileQuantity.RESERVOIR_VOLUME]
    time_factor = factors[FileQuantity.TIME]

    found: list[tuple[int, int, typing.Any]] = []
    for row, name in enumerate(compiled.aquifer_names):
        source = compiled.aquifer_sources.get(name)
        if source is None or source.condition.aquifer_id is None:
            continue
        condition = source.condition
        needed = (
            (
                condition.aquifer_compressibility,
                condition.inner_radius,
                condition.aquifer_permeability,
                condition.aquifer_porosity,
                condition.aquifer_thickness,
                condition.water_viscosity,
            )
            if isinstance(condition, CarterTracyAquifer)
            else (
                condition.aquifer_compressibility,
                condition.initial_aquifer_water_volume,
                condition.aquifer_productivity_index,
            )
        )
        if any(value is None for value in needed):
            warn_once(
                logger,
                "restart-aquifer-left-out",
                "The restart file leaves out %s, which has no physical properties to state.",
                name,
            )
            continue
        found.append((int(condition.aquifer_id), row, source))

    if not found:
        return 0, 0

    found.sort(key=lambda entry: entry[0])
    count = len(found)
    integers = np.zeros((count, AQUIFER_ITEMS[0]), dtype=np.int32)
    constants = np.zeros((count, AQUIFER_ITEMS[1]), dtype=np.float64)
    values = np.zeros((count, AQUIFER_ITEMS[2]), dtype=np.float64)
    most = max(
        int(table.region_offsets[row + 1] - table.region_offsets[row]) for _, row, _ in found
    )
    connection_integers = np.zeros((count, most, AQUIFER_ITEMS[3]), dtype=np.int32)
    connection_constants = np.zeros((count, most, AQUIFER_ITEMS[4]), dtype=np.float64)

    for at, (_, row, source) in enumerate(found):
        condition = source.condition
        start, end = int(table.region_offsets[row]), int(table.region_offsets[row + 1])
        size = end - start
        positions = table.face_positions[start:end]
        directions = np.array([source.directions[int(p)] for p in positions], dtype=np.int32)
        areas = np.array([source.areas[int(p)] for p in positions], dtype=np.float64)
        area = areas.sum()
        cells = table.owner_cells[start:end]
        i, j, k = cells % nx, (cells // nx) % ny, cells // (nx * ny)
        ordinal = (i * ny + j) * nz + k
        order = np.argsort(ordinal, kind="stable")
        block = connection_integers[at, :size]
        block[:, 0], block[:, 1], block[:, 2] = i[order] + 1, j[order] + 1, k[order] + 1
        block[:, 3] = ordinal[order] + 1
        block[:, 4] = directions[order]
        connection_constants[at, :size, 0] = table.face_weights[start:end][order]
        connection_constants[at, :size, 1] = areas[order] / area

        is_carter_tracy = table.kinds[row] == CARTER_TRACY_AQUIFER_KIND
        integers[at, 0] = size
        integers[at, 1] = condition.pvt_table_number or 1
        integers[at, 11] = 1
        compressibility = condition.aquifer_compressibility / pressure_factor
        datum_pressure = condition.initial_pressure
        constants[at, 0] = compressibility
        constants[at, 4] = datum_pressure * pressure_factor
        constants[at, 5] = condition.datum_depth if condition.datum_depth is not None else 0.0
        elapsed = float(workspace.previous_time[row] - workspace.origin_time[row])
        influx = float(workspace.previous_cumulative_influx[row])
        rate = float(aquifers.flux_values[positions].sum()) if elapsed > 0.0 else 0.0
        values[at, 0] = rate * factors[FileQuantity.RESERVOIR_RATE]
        values[at, 2] = influx * volume
        values[at, 3] = area
        if is_carter_tracy:
            integers[at, 9] = 1
            integers[at, 10] = 1 if condition.influence_table is None else 0
            constants[at, 1] = condition.inner_radius
            constants[at, 2] = condition.aquifer_permeability
            constants[at, 3] = condition.aquifer_porosity
            constants[at, 6] = condition.aquifer_thickness
            constants[at, 7] = condition.angle / 360.0
            constants[at, 8] = source.water_density
            constants[at, 9] = condition.water_viscosity
            scale = float(table.dimensionless_time_scales[row])
            dimensionless_time = float(workspace.previous_dimensionless_time[row])
            values[at, 1] = datum_pressure * pressure_factor
            values[at, 4] = scale / time_factor
            values[at, 5] = table.aquifer_constants[row] * volume / pressure_factor
            values[at, 8] = dimensionless_time
            values[at, 9] = get_dimensionless_pressure(
                compiled=compiled, row=row, time=dimensionless_time
            )
        else:
            water = condition.initial_aquifer_water_volume * volume
            index = (
                condition.aquifer_productivity_index
                * factors[FileQuantity.RESERVOIR_RATE]
                / pressure_factor
            )
            constants[at, 1] = water
            constants[at, 2] = index
            constants[at, 3] = water * compressibility / index if index else 0.0
            # The state holds the pressure at the connections, the file that at the datum
            offset = table.initial_pressures[row] - datum_pressure
            values[at, 1] = (workspace.previous_aquifer_pressure[row] - offset) * pressure_factor

    add = writer.add
    add(name="IAAQ", values=integers.reshape(-1), element_type=ElementType.INTEGER)
    add(name="SAAQ", values=constants.reshape(-1), element_type=ElementType.REAL)
    add(name="XAAQ", values=values.reshape(-1), element_type=ElementType.DOUBLE)
    for at, (number, _, _) in enumerate(found):
        add(name="ICAQNUM", values=[number], element_type=ElementType.INTEGER)
        add(
            name="ICAQ",
            values=connection_integers[at].reshape(-1),
            element_type=ElementType.INTEGER,
        )
        add(name="SCAQNUM", values=[number], element_type=ElementType.INTEGER)
        add(
            name="SCAQ",
            values=connection_constants[at].reshape(-1),
            element_type=ElementType.REAL,
        )
    return count, most
