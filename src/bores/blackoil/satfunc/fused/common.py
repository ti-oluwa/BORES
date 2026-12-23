"""
What the fused backends share: the packed curves, the cache fields they write, the request they
are asked, the plans they keep and the checks that decide whether a region can be read.

A plan is what a backend works out from a region's tables alone, once: the curves packed into
flat arrays, the compiled mixing rule and the like. Plans are kept by the identity of the tables
and dropped with them (`get_fused_plan`).
"""

import typing
import weakref

import attrs
import numba
import numpy as np
import numpy.typing as npt

from bores.blackoil.interpolation import evaluate_hermite_point_and_slope
from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.blackoil.satfunc.relperm import scaled as scaled_relperm
from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable, validate_saturation_range
from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.common import fill_points, read_scaled_curve
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.errors import ValidationError
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    FluidPhase,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "CAPILLARY_PRESSURE_CURVES",
    "CHUNK_SIZE",
    "EMPTY_CELLS",
    "FIELD_COUNT",
    "NO_ENDPOINTS",
    "PARALLEL_CELLS",
    "RELPERM_CURVES",
    "RELPERM_FIELD_COUNT",
    "CurveRow",
    "FusedOutputs",
    "FusedRequest",
    "FusedResult",
    "PackedCurves",
    "are_contiguous_float64",
    "get_capillary_pressure_curve",
    "get_fused_plan",
    "get_gas_oil_rows",
    "get_oil_water_rows",
    "get_relperm_curve",
    "get_system_rows",
    "pack_curves",
    "raise_range_error",
    "read_curve",
    "read_curve_chunks",
    "read_curve_range",
    "read_packed_curve",
    "read_region_curve",
]

CHUNK_SIZE = 512
"""Cells read together, one curve at a time, so the per-curve work stays on plain arrays."""

PARALLEL_CELLS = 4096
"""Cells from which the chunks run in parallel. Fewer run in one chunk on the calling thread."""

RELPERM_CURVES = (
    scaling_common.WATER_RELPERM,
    scaling_common.OIL_WATER_RELPERM,
    scaling_common.GAS_RELPERM,
    scaling_common.OIL_GAS_RELPERM,
)
"""The four relative permeability curves of a table, in the order they are packed."""

CAPILLARY_PRESSURE_CURVES = (scaling_common.OIL_WATER_PC, scaling_common.GAS_OIL_PC)
"""The two capillary pressure curves, in the order they are packed."""

FIELD_COUNT = 20
"""Fields of a `SatFuncCache` the kernels write, in the order of `FusedOutputs`."""

RELPERM_FIELD_COUNT = 12
"""The three relative permeabilities and nine derivatives, which lead the cache's fields."""

NAN = np.nan
EMPTY_CELLS = np.zeros(0, dtype=np.int64)
SINGLE_NAN = np.full(1, NAN)
NO_ENDPOINTS = CellEndpoints(
    connate_water=SINGLE_NAN,
    critical_water=SINGLE_NAN,
    maximum_water=SINGLE_NAN,
    connate_gas=SINGLE_NAN,
    critical_gas=SINGLE_NAN,
    maximum_gas=SINGLE_NAN,
    critical_oil_water=SINGLE_NAN,
    critical_oil_gas=SINGLE_NAN,
    capillary_connate_water=SINGLE_NAN,
    capillary_connate_gas=SINGLE_NAN,
    maximum_water_relperm=SINGLE_NAN,
    water_relperm_at_critical_oil=SINGLE_NAN,
    maximum_oil_relperm=SINGLE_NAN,
    oil_relperm_at_critical_water=SINGLE_NAN,
    oil_relperm_at_critical_gas=SINGLE_NAN,
    maximum_gas_relperm=SINGLE_NAN,
    gas_relperm_at_critical_oil=SINGLE_NAN,
    maximum_oil_water_capillary_pressure=SINGLE_NAN,
    maximum_gas_oil_capillary_pressure=SINGLE_NAN,
    three_point=False,
)
"""Stands for the end-points of a region read as its tables are, which the kernel never reads."""


class FusedOutputs(typing.NamedTuple):
    """The cache fields the kernel writes, in the order of `SatFuncCache`."""

    krw: typing.Any
    kro: typing.Any
    krg: typing.Any
    dkrw_dsw: typing.Any
    dkro_dsw: typing.Any
    dkrg_dsw: typing.Any
    dkrw_dso: typing.Any
    dkro_dso: typing.Any
    dkrg_dso: typing.Any
    dkrw_dsg: typing.Any
    dkro_dsg: typing.Any
    dkrg_dsg: typing.Any
    pcow: typing.Any
    pcgo: typing.Any
    pcgw: typing.Any
    dpcow_dsw: typing.Any
    dpcow_dso: typing.Any
    dpcgo_dso: typing.Any
    dpcgo_dsg: typing.Any
    dpcgw_dsg: typing.Any


class PackedCurves(typing.NamedTuple):
    """The curves end to end, with where each one starts."""

    knots: NumberArray[OneDimension]
    """Saturation values at the knots of the packed curves."""
    values: NumberArray[OneDimension]
    """Curve values at the corresponding knots."""
    slopes: NumberArray[OneDimension]
    """Curve slopes at the corresponding knots."""
    starts: NumberArray[OneDimension]
    """Offset of each curve in the three arrays above, and the length of all of them."""
    numbers: typing.Any
    """One row of eight per curve: floor, whether the axis is the curve's own phase, low, middle,
    high, middle value, maximum, and what the axis adds up to."""


class FusedResult(typing.NamedTuple):
    """Which halves of a region the fused backends wrote."""

    relperm: Boolean
    """Whether the relative permeabilities and their derivatives were written."""

    capillary_pressure: Boolean
    """Whether the capillary pressures and their derivatives were written."""


@attrs.frozen(slots=True)
class FusedRequest:
    """One region of cells to be read, as the cache asks for it."""

    tables: SatFuncTables
    """The region's tables."""

    cells: IntCellArray | None
    """The grid cells of the region, or `None` when it is every cell."""

    water_saturation: CellArray
    """Water saturation of every grid cell."""

    oil_saturation: CellArray
    """Oil saturation of every grid cell."""

    gas_saturation: CellArray
    """Gas saturation of every grid cell."""

    fields: typing.Sequence[CellArray]
    """The cache's fields, in the order of `FusedOutputs`."""

    capillary_effects_enabled: Boolean
    """Whether the capillary pressures are written."""

    endpoints: CellEndpoints | None = None
    """The end-points that scale the region's drainage curves, or `None` for the tables' own."""

    imbibition_endpoints: CellEndpoints | None = None
    """The end-points that scale its imbibition curves."""

    axis_buffers: TableAxisBuffers | None = None
    """Scaling buffers, at least as large as the region."""

    history: typing.Mapping[str, CellArray | BooleanCellArray | None] = attrs.field(factory=dict)
    """The saturation history of every grid cell, by the keywords the cache gives the tables."""

    relperm_overrides: typing.Mapping[str, typing.Any] | None = None
    """The end-points an analytical relative permeability model is scaled by, as the keywords it takes."""

    capillary_pressure_overrides: typing.Mapping[str, typing.Any] | None = None
    """The end-points an analytical capillary pressure model is scaled by."""

    capillary_pressure_rock: typing.Mapping[str, typing.Any] | None = None
    """The porosity and permeability of the region's cells, for a capillary pressure model that
    depends on them."""

    @property
    def count(self) -> Integer:
        """Number of cells in the region."""
        return len(self.water_saturation) if self.cells is None else len(self.cells)

    @property
    def scaled(self) -> Boolean:
        """Whether the region's cells are scaled to end-points."""
        return self.endpoints is not None or self.imbibition_endpoints is not None

    @property
    def outputs(self) -> FusedOutputs:
        """The cache fields by name."""
        return FusedOutputs(*self.fields[:FIELD_COUNT])

    def get_cells(self) -> IntCellArray:
        """The region's cells as the kernels read them: empty for every cell, else `int64`."""
        if self.cells is None:
            return EMPTY_CELLS
        return self.cells if self.cells.dtype == np.int64 else self.cells.astype(np.int64)


def are_contiguous_float64(*arrays: npt.NDArray[typing.Any]) -> Boolean:
    """Whether every array is one-dimensional, `float64` and contiguous, as the kernels read them."""
    return all(
        array.dtype == np.float64 and array.ndim == 1 and array.flags.c_contiguous
        for array in arrays
    )


def are_readable(request: FusedRequest) -> Boolean:
    """Whether the request's saturations and cache fields are arrays the kernels can read."""
    return are_contiguous_float64(
        request.water_saturation,
        request.oil_saturation,
        request.gas_saturation,
        *request.fields[:FIELD_COUNT],
    )


FUSED_PLANS: dict[tuple[str, Integer, Boolean], typing.Any] = {}
"""Plans by what they are for and the identity of the tables, dropped with the tables."""


def get_fused_plan(
    *,
    kind: str,
    tables: SatFuncTables,
    scaled: Boolean,
    build: typing.Callable[[SatFuncTables, Boolean], typing.Any],
) -> typing.Any:
    """
    Returns the plan a backend works out for a region's tables, built on first use.

    :param kind: What the plan is for, so each backend and each half of a region has its own.
    :param tables: The region's tables.
    :param scaled: Whether the region's cells are scaled to end-points.
    :param build: Works the plan out, or returns `None` if the backend does not read the tables.
    :returns: The plan, or `None`.
    """
    key = (kind, id(tables), bool(scaled))
    if key in FUSED_PLANS:
        return FUSED_PLANS[key]
    plan = build(tables, scaled)
    FUSED_PLANS[key] = plan
    weakref.finalize(tables, FUSED_PLANS.pop, key, None)
    return plan


def raise_range_error(request: FusedRequest) -> None:
    """
    Raises what the tables raise for a saturation outside `[0, 1]`.

    :param request: The region whose cells a kernel found out of range.
    :raises ValidationError: Always.
    """
    mask = slice(None) if request.cells is None else request.cells
    validate_saturation_range(
        request.water_saturation[mask], request.oil_saturation[mask], request.gas_saturation[mask]
    )
    raise ValidationError("Saturations must be between 0 and 1.")


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def read_packed_curve(
    index: Integer,
    packed: PackedCurves,
    curve_ids: tuple[Integer, ...],
    scaled: Boolean,
    endpoints: CellEndpoints,
    first: Integer,
    points: NumberArray[TwoDimensions],
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """
    Reads one of the packed curves over a chunk, as the table has it or scaled to each cell's
    end-points.

    :param index: Which packed curve.
    :param packed: The packed curves.
    :param curve_ids: The curve id of each packed curve, which says how it is scaled.
    :param scaled: Whether the curves are scaled to `endpoints`.
    :param endpoints: The end-points to scale to, read only when `scaled`.
    :param first: Position in the region of the chunk's first cell.
    :param points: The chunk's end-point buffers.
    :param saturation: The saturation the curve is read at.
    :param value_out: Where the values go.
    :param slope_out: Where the slopes go.
    """
    p, e = packed.starts[index], packed.starts[index + 1]
    if scaled:
        fill_points(curve_id=curve_ids[index], first=first, endpoints=endpoints, points=points)
        read_scaled_curve(
            knots=packed.knots[p:e],  # type: ignore[arg-type]
            values=packed.values[p:e],  # type: ignore[arg-type]
            slopes=packed.slopes[p:e],  # type: ignore[arg-type]
            numbers=packed.numbers[index],
            curve_id=curve_ids[index],
            points=points,
            three_point=endpoints.three_point,
            saturation=saturation,
            value_out=value_out,
            slope_out=slope_out,
        )
    else:
        read_curve(
            knots=packed.knots[p:e],  # type: ignore[arg-type]
            values=packed.values[p:e],  # type: ignore[arg-type]
            slopes=packed.slopes[p:e],  # type: ignore[arg-type]
            numbers=packed.numbers[index],
            saturation=saturation,
            value_out=value_out,
            slope_out=slope_out,
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def read_curve(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    numbers: NumberArray[OneDimension],
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """
    Reads one curve over a chunk as the table has it: the value and its slope from one search.

    :param knots: Saturations of the curve's knots.
    :param values: The curve at the knots.
    :param slopes: Its slopes at the knots.
    :param numbers: The curve's row of `PackedCurves.numbers`.
    :param saturation: The chunk's saturation of the curve's own phase.
    :param value_out: Where the values go.
    :param slope_out: Where the slopes with respect to that saturation go.
    """
    floor = numbers[0]
    own = numbers[1] > 0.5
    top = numbers[7]
    floored = not np.isnan(floor)
    square = floor**2
    for i in range(saturation.shape[0]):
        axis = saturation[i] if own else min(max(top - saturation[i], 0.0), 1.0)
        value, slope = evaluate_hermite_point_and_slope(
            knots=knots,
            values=values,
            slopes=slopes,
            query=axis,
            bounded=True,
        )
        if floored:
            flat = np.sqrt(value**2 + square)
            slope = slope * value / flat
            value = flat
        value_out[i] = value
        slope_out[i] = slope if own else -slope


class CurveRow(typing.NamedTuple):
    """One curve as `PackedCurves` stores it."""

    knots: NumberArray[OneDimension]
    values: NumberArray[OneDimension]
    slopes: NumberArray[OneDimension]
    floor: Number
    axis_is_own: Boolean
    low: Number
    middle: Number
    high: Number
    middle_value: Number
    maximum: Number
    complement: Number


def get_relperm_curve(
    table: TwoPhaseRelPermTable,
    phase: FluidPhase,
    *,
    own_phase: FluidPhase,
    complement: Number,
    points: tuple[Number, Number, Number, Number] | None,
) -> CurveRow:
    """
    Reads one relative permeability curve of a two-phase table.

    :param table: The oil-water or the gas-oil table.
    :param phase: The phase whose curve it is.
    :param own_phase: The phase of the table's saturation axis the curve is read at.
    :param complement: What the axis adds up to when the curve's axis is the other phase.
    :param points: Low, middle and high saturation and the complement of the table's own end-points
        for a curve that is scaled, or `None` for one that is not.
    :returns: The curve.
    """
    cubic, floor = table.get_phase_curve(phase)
    axis_is_own = table.get_reference_axis_phase() == own_phase
    if points is None:
        return CurveRow(
            knots=cubic.x,
            values=cubic.values,
            slopes=cubic.slopes,
            floor=float(floor),
            axis_is_own=axis_is_own,
            low=NAN,
            middle=NAN,
            high=NAN,
            middle_value=NAN,
            maximum=NAN,
            complement=complement,
        )
    curve = scaled_relperm.make_table_curve(
        table=table,
        phase=phase,
        low=points[0],
        middle=points[1],
        high=points[2],
        complement=points[3],
    )
    low, middle, high, middle_value, maximum, complement = map(
        float,
        (
            curve.low,
            curve.middle,
            curve.high,
            curve.middle_value,
            curve.maximum,
            curve.complement,
        ),
    )
    return CurveRow(
        knots=cubic.x,
        values=cubic.values,
        slopes=cubic.slopes,
        floor=float(floor),
        axis_is_own=bool(curve.axis_is_own),
        low=low,
        middle=middle,
        high=high,
        middle_value=middle_value,
        maximum=maximum,
        complement=complement,
    )


def get_capillary_pressure_curve(
    table: TwoPhaseCapillaryPressureTable, own_phase: FluidPhase, connate_water: Number
) -> CurveRow:
    """
    Reads one capillary pressure curve of a two-phase table, with the table's own connate water.

    :param table: The oil-water or the gas-oil capillary pressure table.
    :param own_phase: Water for the oil-water curve, gas for the gas-oil one.
    :param connate_water: The capillary pressure table's connate water saturation.
    :returns: The curve.
    """
    cubic = table._interp
    reference = table.reference_saturation
    axis_is_own = table.get_reference_axis_phase() == own_phase
    complement = 1.0 - connate_water if own_phase == FluidPhase.GAS else 1.0
    if own_phase == FluidPhase.WATER:
        low = table.get_connate_water_saturation()
        high = float(reference[-1] if axis_is_own else 1.0 - reference[0])
    elif axis_is_own:
        low, high = reference[0], reference[-1]
    else:
        low = max(0.0, 1.0 - connate_water - reference[-1])
        high = 1.0 - connate_water - reference[0]
    return CurveRow(
        knots=cubic.x,
        values=cubic.values,
        slopes=cubic.slopes,
        floor=NAN,
        axis_is_own=axis_is_own,
        low=float(low),
        middle=NAN,
        high=float(high),
        middle_value=NAN,
        maximum=float(np.max(np.abs(table.capillary_pressure))),
        complement=float(complement),
    )


def join_curves(parts: typing.Sequence[NumberArray[OneDimension]]) -> NumberArray[OneDimension]:
    """Puts curves' arrays end to end."""
    return typing.cast("NumberArray[OneDimension]", np.concatenate(parts))


def pack_curves(rows: tuple[CurveRow, ...]) -> PackedCurves:
    """
    Packs curves into flat arrays.

    :param rows: The curves, in the order they are to be read.
    :returns: The packed curves.
    """
    return PackedCurves(
        knots=join_curves([row.knots for row in rows]),
        values=join_curves([row.values for row in rows]),
        slopes=join_curves([row.slopes for row in rows]),
        starts=typing.cast(
            "NumberArray[OneDimension]", np.cumsum([0] + [len(row.knots) for row in rows])
        ),
        numbers=np.array(
            [
                [
                    row.floor,
                    float(row.axis_is_own),
                    row.low,
                    row.middle,
                    row.high,
                    row.middle_value,
                    row.maximum,
                    row.complement,
                ]
                for row in rows
            ],
            dtype=np.float64,
        ),
    )


def get_oil_water_rows(
    *, table: TwoPhaseRelPermTable, with_points: Boolean
) -> tuple[CurveRow, CurveRow]:
    """
    Reads the water and the oil curve of an oil-water table, both over the water saturation.

    :param table: The oil-water table.
    :param with_points: Whether the curves also carry the table's end-points, to be scaled.
    :returns: The water curve and the oil curve.
    """
    water = oil = None
    if with_points:
        critical_water = table.get_critical_water_saturation()
        residual_oil = table.get_residual_oil_saturation_water()
        water = (
            critical_water,
            1.0 - residual_oil,
            table.get_maximum_water_saturation(),
            1.0,
        )
        oil = (
            residual_oil,
            1.0 - critical_water,
            1.0 - table.get_connate_water_saturation(),
            1.0,
        )
    return (
        get_relperm_curve(
            table=table,
            phase=FluidPhase.WATER,
            own_phase=FluidPhase.WATER,
            complement=1.0,
            points=water,
        ),
        get_relperm_curve(
            table=table,
            phase=FluidPhase.OIL,
            own_phase=FluidPhase.WATER,
            complement=1.0,
            points=oil,
        ),
    )


def get_gas_oil_rows(
    *, table: TwoPhaseRelPermTable, connate_water: Number, with_points: Boolean
) -> tuple[CurveRow, CurveRow]:
    """
    Reads the gas and the oil curve of a gas-oil table, both over the gas saturation.

    :param table: The gas-oil table.
    :param connate_water: Connate water saturation the table is read at.
    :param with_points: Whether the curves also carry the table's end-points, to be scaled.
    :returns: The gas curve and the oil curve.
    """
    gas = oil = None
    if with_points:
        critical_gas, maximum_gas, connate_gas, critical_oil = scaled_relperm.gas_oil_table_points(
            table=table, connate_water=connate_water
        )
        gas = (
            critical_gas,
            1.0 - critical_oil - connate_water,
            maximum_gas,
            1.0 - connate_water,
        )
        oil = (
            critical_oil,
            1.0 - critical_gas - connate_water,
            1.0 - connate_water - connate_gas,
            1.0 - connate_water,
        )
    return (
        get_relperm_curve(
            table=table,
            phase=FluidPhase.GAS,
            own_phase=FluidPhase.GAS,
            complement=1.0 - connate_water,
            points=gas,
        ),
        get_relperm_curve(
            table=table,
            phase=FluidPhase.OIL,
            own_phase=FluidPhase.GAS,
            complement=1.0 - connate_water,
            points=oil,
        ),
    )


def get_system_rows(
    *,
    oil_water: TwoPhaseRelPermTable,
    gas_oil: TwoPhaseRelPermTable,
    connate_water: Number,
    with_points: Boolean,
) -> tuple[CurveRow, CurveRow, CurveRow, CurveRow]:
    """
    Reads the four relative permeability curves of an oil-water and a gas-oil table.

    :param oil_water: The oil-water table.
    :param gas_oil: The gas-oil table.
    :param connate_water: Connate water saturation the gas-oil table is read at.
    :param with_points: Whether the curves also carry the table's end-points, to be scaled.
    :returns: Water, oil of the oil-water system, gas and oil of the gas-oil system.
    """
    water, oil_water_oil = get_oil_water_rows(table=oil_water, with_points=with_points)
    gas, gas_oil_oil = get_gas_oil_rows(
        table=gas_oil, connate_water=connate_water, with_points=with_points
    )
    return water, oil_water_oil, gas, gas_oil_oil


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def read_curve_range(
    index: Integer,
    packed: PackedCurves,
    curve_ids: tuple[Integer, ...],
    scaled: Boolean,
    endpoints: CellEndpoints,
    start: Integer,
    stop: Integer,
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """
    Reads one packed curve at the saturations of the cells `start` to `stop` of a region.

    :param index: Which packed curve.
    :param packed: The packed curves.
    :param curve_ids: The curve id of each packed curve.
    :param scaled: Whether the curves are scaled to `endpoints`.
    :param endpoints: The end-points to scale to, read only when `scaled`.
    :param start: Position in the region of the first cell.
    :param stop: Position after the last.
    :param saturation: The saturation of every cell of the region the curve is read at.
    :param value_out: Receives the values of every cell of the region.
    :param slope_out: Receives the slopes of every cell of the region.
    """
    read_packed_curve(
        index=index,
        packed=packed,
        curve_ids=curve_ids,
        scaled=scaled,
        endpoints=endpoints,
        first=start,
        points=np.empty((6, stop - start)),
        saturation=saturation[start:stop],  # type: ignore[arg-type]
        value_out=value_out[start:stop],  # type: ignore[arg-type]
        slope_out=slope_out[start:stop],  # type: ignore[arg-type]
    )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def read_curve_chunks(
    index: Integer,
    packed: PackedCurves,
    curve_ids: tuple[Integer, ...],
    scaled: Boolean,
    endpoints: CellEndpoints,
    count: Integer,
    chunk: Integer,
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """Runs `read_curve_range` over a region's chunks in parallel."""
    for k in numba.prange((count + chunk - 1) // chunk):  # type: ignore
        read_curve_range(
            index=index,
            packed=packed,
            curve_ids=curve_ids,
            scaled=scaled,
            endpoints=endpoints,
            start=k * chunk,
            stop=min((k + 1) * chunk, count),
            saturation=saturation,
            value_out=value_out,
            slope_out=slope_out,
        )


def read_region_curve(
    *,
    index: Integer,
    packed: PackedCurves,
    curve_ids: tuple[int, ...],
    endpoints: CellEndpoints | None,
    saturation: NumberArray[OneDimension],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Reads one packed curve at a saturation for every cell of a region, on the threads when the
    region is large.

    :param index: Which packed curve.
    :param packed: The packed curves.
    :param curve_ids: The curve id of each packed curve.
    :param endpoints: The end-points the curve is scaled to, or `None` for the table's own.
    :param saturation: The saturation of each cell of the region.
    :returns: The values and the slopes of every cell.
    """
    count = len(saturation)
    values = typing.cast("NumberArray[OneDimension]", np.empty(count))
    slopes = typing.cast("NumberArray[OneDimension]", np.empty(count))
    arguments = dict(
        index=index,
        packed=packed,
        curve_ids=curve_ids,
        scaled=endpoints is not None,
        endpoints=NO_ENDPOINTS if endpoints is None else endpoints,
        saturation=saturation,
        value_out=values,
        slope_out=slopes,
    )
    if count >= PARALLEL_CELLS:
        read_curve_chunks(count=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        read_curve_range(start=0, stop=count, **arguments)  # type: ignore[arg-type]
    return values, slopes
