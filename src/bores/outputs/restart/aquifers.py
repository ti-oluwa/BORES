"""
The records of the analytic aquifers.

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
from bores.outputs.restart.details import RestartAquifers
from bores.outputs.restart.layout import (
    AQUIFER_ITEMS,
    AquiferConstantItem,
    AquiferIntegerItem,
    AquiferValueItem,
)
from bores.outputs.units import FileQuantity
from bores.reservoir.boundary.aquifers import carter_tracy
from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.compile import CARTER_TRACY_AQUIFER_KIND
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

if typing.TYPE_CHECKING:
    from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
    from bores.reservoir.boundary.compile import AquiferSource, CompiledBoundaryConditions

__all__ = [
    "write_aquifers",
]

logger = logging.getLogger(__name__)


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
            t_d=time,
            times=aquifers.influence_table_times[start:end],  # type: ignore[arg-type]
            pressures=aquifers.influence_table_pressures[start:end],  # type: ignore[arg-type]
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


def select_aquifers(
    compiled: "CompiledBoundaryConditions",
) -> list[tuple[Integer, Integer, "AquiferSource"]]:
    """
    Picks the aquifers the records can state. One that lacks a physical property of theirs (one
    given only by its calibrated constants) is left out, with a warning.

    :param compiled: The compiled boundary conditions.
    :returns: The number, the row and the source of each aquifer, in the order of the numbers.
    """
    found: list[tuple[Integer, Integer, AquiferSource]] = []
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
        found.append((condition.aquifer_id, row, source))  # type: ignore[arg-type]

    found.sort(key=lambda entry: entry[0])
    return found


def fill_connections(
    *,
    compiled: "CompiledBoundaryConditions",
    row: Integer,
    source: "AquiferSource",
    dimensions: tuple[Integer, Integer, Integer],
    out_integers: IntArray[TwoDimensions],
    out_constants: NumberArray[TwoDimensions],
) -> Number:
    """
    Fills the `ICAQ` and `SCAQ` rows of one aquifer, its connections in the order of their cells
    with `k` fastest.

    :param compiled: The compiled boundary conditions.
    :param row: The aquifer's row.
    :param source: What the aquifer was compiled from.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param out_integers: Shape `(connections or more, 7)`, filled in place.
    :param out_constants: Shape `(connections or more, 2)`, filled in place.
    :returns: The area of all the connections.
    """
    table = compiled.aquifers
    nx, ny, nz = dimensions
    start, end = table.region_offsets[row], table.region_offsets[row + 1]
    positions = table.face_positions[start:end].tolist()
    directions = np.array([source.directions[position] for position in positions])
    areas = np.array([source.areas[position] for position in positions])
    area = areas.sum()

    cells = table.owner_cells[start:end]
    i, j, k = cells % nx, (cells // nx) % ny, cells // (nx * ny)
    ordinal = (i * ny + j) * nz + k
    order = np.argsort(ordinal, kind="stable")

    block = out_integers[: end - start]
    block[:, 0], block[:, 1], block[:, 2] = i[order] + 1, j[order] + 1, k[order] + 1
    block[:, 3] = ordinal[order] + 1
    block[:, 4] = directions[order]
    out_constants[: end - start, 0] = table.face_weights[start:end][order]
    out_constants[: end - start, 1] = areas[order] / area
    return area


def fill_carter_tracy(
    *,
    aquifers: RestartAquifers,
    row: Integer,
    source: "AquiferSource",
    factors: typing.Mapping[FileQuantity, Number],
    out_integers: IntArray[OneDimension],
    out_constants: NumberArray[OneDimension],
    out_values: NumberArray[OneDimension],
) -> None:
    """
    Fills what `IAAQ`, `SAAQ` and `XAAQ` hold of a Carter-Tracy aquifer alone.

    :param aquifers: The aquifers at the time of the group.
    :param row: The aquifer's row.
    :param source: What the aquifer was compiled from.
    :param factors: The number to multiply each kind of quantity of the model by.
    :param out_integers: The aquifer's `IAAQ`, filled in place.
    :param out_constants: The aquifer's `SAAQ`, filled in place.
    :param out_values: The aquifer's `XAAQ`, filled in place.
    """
    compiled, table = aquifers.compiled, aquifers.compiled.aquifers
    condition = typing.cast("CarterTracyAquifer", source.condition)
    pressure = factors[FileQuantity.PRESSURE]
    out_integers[AquiferIntegerItem.CARTER_TRACY] = 1
    out_integers[AquiferIntegerItem.BUILT_IN_INFLUENCE_TABLE] = condition.influence_table is None

    out_constants[AquiferConstantItem.INNER_RADIUS] = condition.inner_radius  # type: ignore[arg-type]
    out_constants[AquiferConstantItem.PERMEABILITY] = condition.aquifer_permeability  # type: ignore[arg-type]
    out_constants[AquiferConstantItem.POROSITY] = condition.aquifer_porosity  # type: ignore[arg-type]
    out_constants[AquiferConstantItem.THICKNESS] = condition.aquifer_thickness  # type: ignore[arg-type]
    out_constants[AquiferConstantItem.ANGLE_FRACTION] = condition.angle / 360.0
    out_constants[AquiferConstantItem.WATER_DENSITY] = source.water_density
    out_constants[AquiferConstantItem.WATER_VISCOSITY] = condition.water_viscosity  # type: ignore[arg-type]

    time = aquifers.workspace.previous_dimensionless_time[row]
    out_values[AquiferValueItem.PRESSURE] = condition.initial_pressure * pressure  # type: ignore[operator]
    out_values[AquiferValueItem.DIMENSIONLESS_TIME_SCALE] = (
        table.dimensionless_time_scales[row] / factors[FileQuantity.TIME]
    )
    out_values[AquiferValueItem.INFLUX_CONSTANT] = (
        table.aquifer_constants[row] * factors[FileQuantity.RESERVOIR_VOLUME] / pressure
    )
    out_values[AquiferValueItem.DIMENSIONLESS_TIME] = time
    out_values[AquiferValueItem.DIMENSIONLESS_PRESSURE] = get_dimensionless_pressure(
        compiled=compiled, row=row, time=time
    )


def fill_fetkovich(
    *,
    aquifers: RestartAquifers,
    row: Integer,
    source: "AquiferSource",
    factors: typing.Mapping[FileQuantity, Number],
    out_constants: NumberArray[OneDimension],
    out_values: NumberArray[OneDimension],
) -> None:
    """
    Fills what `SAAQ` and `XAAQ` hold of a Fetkovich aquifer alone.

    :param aquifers: The aquifers at the time of the group.
    :param row: The aquifer's row.
    :param source: What the aquifer was compiled from.
    :param factors: The number to multiply each kind of quantity of the model by.
    :param out_constants: The aquifer's `SAAQ`, filled in place.
    :param out_values: The aquifer's `XAAQ`, filled in place.
    """
    condition = typing.cast("FetkovichAquifer", source.condition)
    pressure = factors[FileQuantity.PRESSURE]
    water = condition.initial_aquifer_water_volume * factors[FileQuantity.RESERVOIR_VOLUME]  # type: ignore[operator]
    index = condition.aquifer_productivity_index * factors[FileQuantity.RESERVOIR_RATE] / pressure  # type: ignore[operator]
    out_constants[AquiferConstantItem.WATER_VOLUME] = water
    out_constants[AquiferConstantItem.PRODUCTIVITY_INDEX] = index
    out_constants[AquiferConstantItem.TIME_CONSTANT] = (
        water * out_constants[AquiferConstantItem.COMPRESSIBILITY] / index if index else 0.0
    )
    # The state holds the pressure at the connections, the file that at the datum
    offset = aquifers.compiled.aquifers.initial_pressures[row] - condition.initial_pressure
    out_values[AquiferValueItem.PRESSURE] = (
        aquifers.workspace.previous_aquifer_pressure[row] - offset
    ) * pressure


def write_aquifers(
    *,
    writer: RecordWriter,
    aquifers: RestartAquifers,
    dimensions: tuple[Integer, Integer, Integer],
    factors: typing.Mapping[FileQuantity, Number],
) -> tuple[Integer, Integer]:
    """
    Adds the records of the analytic aquifers.

    :param writer: The writer of the restart file.
    :param aquifers: The aquifers at the time of the group.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param factors: The number to multiply each kind of quantity of the model by.
    :returns: The number of aquifers written and the most connections of one of them.
    """
    compiled, workspace = aquifers.compiled, aquifers.workspace
    found = select_aquifers(compiled)
    if not found:
        return 0, 0

    table = compiled.aquifers
    count = len(found)
    integer_items, constant_items, value_items, connection_items, share_items = AQUIFER_ITEMS
    sizes = [table.region_offsets[row + 1] - table.region_offsets[row] for _, row, _ in found]
    most = max(sizes)
    integers = np.zeros((count, integer_items), dtype=np.int32)
    constants = np.zeros((count, constant_items), dtype=np.float64)
    values = np.zeros((count, value_items), dtype=np.float64)
    connection_integers = np.zeros((count, most, connection_items), dtype=np.int32)
    connection_constants = np.zeros((count, most, share_items), dtype=np.float64)

    pressure = factors[FileQuantity.PRESSURE]
    for at, (_, row, source) in enumerate(found):
        condition = source.condition
        values[at, AquiferValueItem.AREA] = fill_connections(
            compiled=compiled,
            row=row,
            source=source,
            dimensions=dimensions,
            out_integers=connection_integers[at],  # type: ignore[arg-type]
            out_constants=connection_constants[at],  # type: ignore[arg-type]
        )
        integers[at, AquiferIntegerItem.CONNECTIONS] = sizes[at]
        integers[at, AquiferIntegerItem.PVT_TABLE] = condition.pvt_table_number or 1
        integers[at, AquiferIntegerItem.ONE] = 1
        constants[at, AquiferConstantItem.COMPRESSIBILITY] = (
            condition.aquifer_compressibility / pressure  # type: ignore[operator]
        )
        constants[at, AquiferConstantItem.INITIAL_PRESSURE] = condition.initial_pressure * pressure  # type: ignore[operator]
        constants[at, AquiferConstantItem.DATUM_DEPTH] = condition.datum_depth or 0.0

        if workspace.previous_time[row] > workspace.origin_time[row]:
            positions = table.face_positions[
                table.region_offsets[row] : table.region_offsets[row + 1]
            ]
            values[at, AquiferValueItem.RATE] = (
                aquifers.flux_values[positions].sum() * factors[FileQuantity.RESERVOIR_RATE]
            )

        values[at, AquiferValueItem.CUMULATIVE_INFLUX] = (
            workspace.previous_cumulative_influx[row] * factors[FileQuantity.RESERVOIR_VOLUME]
        )
        if table.kinds[row] == CARTER_TRACY_AQUIFER_KIND:
            fill_carter_tracy(
                aquifers=aquifers,
                row=row,
                source=source,
                factors=factors,
                out_integers=integers[at],  # type: ignore[arg-type]
                out_constants=constants[at],  # type: ignore[arg-type]
                out_values=values[at],  # type: ignore[arg-type]
            )
        else:
            fill_fetkovich(
                aquifers=aquifers,
                row=row,
                source=source,
                factors=factors,
                out_constants=constants[at],  # type: ignore[arg-type]
                out_values=values[at],  # type: ignore[arg-type]
            )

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
            name="SCAQ", values=connection_constants[at].reshape(-1), element_type=ElementType.REAL
        )
    return count, most
