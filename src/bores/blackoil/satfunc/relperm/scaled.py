"""Reads relative permeability tables through the end-points of each cell."""

import typing

import numpy as np

from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers, TableCurve
from bores.types import Boolean, FluidPhase, Number, NumberArray, OneDimension

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable

__all__ = [
    "query_scaled_gas_oil_system",
    "query_scaled_gas_water_system",
    "query_scaled_oil_water_system",
]


def read_table(
    table: "TwoPhaseRelPermTable",
    phase: FluidPhase,
    axis_saturation: NumberArray[OneDimension],
    *,
    derivative: Boolean,
) -> NumberArray[OneDimension]:
    """
    Reads the relative permeability of `phase` from a table, at saturations of the table's axis.

    :param table: Two-phase table.
    :param phase: The phase to read.
    :param axis_saturation: Saturation of the phase the table is indexed by.
    :param derivative: Return the slope along the axis instead of the value.
    :returns: A new array.
    """
    is_wetting = table.wetting_phase == phase
    if derivative:
        read = (
            table.get_wetting_phase_relative_permeability_derivative
            if is_wetting
            else table.get_non_wetting_phase_relative_permeability_derivative
        )
    else:
        read = (
            table.get_wetting_phase_relative_permeability
            if is_wetting
            else table.get_non_wetting_phase_relative_permeability
        )
    # Only the saturation of the phase the table is indexed by is read, so give it for both.
    return typing.cast(
        "NumberArray[OneDimension]",
        np.array(read(axis_saturation, non_wetting_saturation=axis_saturation), dtype=np.float64),
    )


def read_table_at(
    table: "TwoPhaseRelPermTable", phase: FluidPhase, own_saturation: Number, curve: TableCurve
) -> Number:
    """Reads the relative permeability of `phase` where its own saturation is `own_saturation`."""
    axis = own_saturation if curve.axis_is_own else curve.complement - own_saturation
    return read_table(table, phase, np.array([axis]), derivative=False)[0]  # type: ignore[return-value]


def make_table_curve(
    table: "TwoPhaseRelPermTable",
    phase: FluidPhase,
    *,
    low: Number,
    middle: Number,
    high: Number,
    complement: Number,
) -> TableCurve:
    """Completes a curve's saturations with the table's values at its middle and end points."""
    return table.remember(
        key=("curve", phase, low, middle, high, complement),
        compute=lambda: build_table_curve(
            table=table,
            phase=phase,
            low=low,
            middle=middle,
            high=high,
            complement=complement,
        ),
    )


def build_table_curve(
    table: "TwoPhaseRelPermTable",
    phase: FluidPhase,
    *,
    low: Number,
    middle: Number,
    high: Number,
    complement: Number,
) -> TableCurve:
    """Reads the table at a curve's middle and end points. See `make_table_curve`."""
    curve = TableCurve(
        low=low,
        middle=middle,
        high=high,
        middle_value=np.nan,
        maximum=np.nan,
        axis_is_own=table.get_reference_axis_phase() == phase,
        complement=complement,
    )
    return curve._replace(
        middle_value=read_table_at(
            table=table,
            phase=phase,
            own_saturation=middle,
            curve=curve,
        ),
        maximum=read_table_at(
            table=table,
            phase=phase,
            own_saturation=high,
            curve=curve,
        ),
    )


def scale_phase(
    *,
    table: "TwoPhaseRelPermTable",
    phase: FluidPhase,
    curve_id: int,
    saturation: NumberArray[OneDimension],
    curve: TableCurve,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean,
) -> NumberArray[OneDimension]:
    """
    Returns the relative permeability of a phase in each cell, or its slope with respect to the
    saturation `saturation` is.
    """
    size = saturation.shape[0]
    axis, axis_slope = axis_buffers.axis_saturation[:size], axis_buffers.axis_slope[:size]
    if np.dtype(table.dtype) != np.float64:
        return scale_phase_by_parts(
            table=table,
            phase=phase,
            curve_id=curve_id,
            saturation=saturation,
            curve=curve,
            endpoints=endpoints,
            axes=(axis, axis_slope),  # type: ignore[arg-type]
            derivative=derivative,
        )

    cubic, floor = table.get_phase_curve(phase)
    if size < scaling_common.PARALLEL_CELLS and curve_id <= scaling_common.OIL_GAS_RELPERM:
        # Few cells: the end-points are picked once, which is faster than reading them in the loop
        read_values, read_slopes = np.empty(size), np.empty(size)
        scaling_common.evaluate_scaled_curve_serial(
            knots=cubic.x,  # type: ignore[arg-type]
            values=cubic.values,  # type: ignore[arg-type]
            slopes=cubic.slopes,  # type: ignore[arg-type]
            numbers=np.array(  # type: ignore[arg-type]
                [
                    floor,
                    float(curve.axis_is_own),
                    curve.low,
                    curve.middle,
                    curve.high,
                    curve.middle_value,
                    curve.maximum,
                    curve.complement,
                ],
                dtype=np.float64,
            ),
            curve_id=curve_id,
            endpoints=endpoints,
            saturation=np.asarray(saturation, dtype=np.float64),  # type: ignore[arg-type]
            value_out=read_values,
            slope_out=read_slopes,
        )
        return read_slopes if derivative else read_values

    values, slopes = np.empty(size), np.empty(size if derivative else 0)
    evaluate = (
        scaling_common.evaluate_scaled_relperm_parallel
        if size >= scaling_common.PARALLEL_CELLS
        else scaling_common.evaluate_scaled_relperm_serial
    )
    evaluate(
        curve=curve_id,
        saturation=saturation,
        endpoints=endpoints,
        table_low=curve.low,
        table_middle=curve.middle,
        table_high=curve.high,
        table_maximum=curve.maximum,
        table_middle_value=curve.middle_value,
        complement=curve.complement,
        axis_is_own=curve.axis_is_own,
        epsilon=scaling_common.RANGE_EPSILON,
        knots=cubic.x,  # type: ignore[arg-type]
        values=cubic.values,  # type: ignore[arg-type]
        slopes=cubic.slopes,  # type: ignore[arg-type]
        floor=floor,
        with_derivative=derivative,
        out_axis=axis,  # type: ignore[arg-type]
        out_axis_slope=axis_slope,  # type: ignore[arg-type]
        out_value=values,
        out_slope=slopes,
    )
    return slopes if derivative else values


def scale_phase_by_parts(
    *,
    table: "TwoPhaseRelPermTable",
    phase: FluidPhase,
    curve_id: int,
    saturation: NumberArray[OneDimension],
    curve: TableCurve,
    endpoints: CellEndpoints,
    axes: tuple[NumberArray[OneDimension], NumberArray[OneDimension]],
    derivative: Boolean,
) -> NumberArray[OneDimension]:
    """
    Scales a phase's relative permeability by reading the table through its own methods, which
    cast to the table's dtype, for tables that are not double precision. See `scale_phase`.
    """
    axis, slope = axes
    size = saturation.shape[0]
    map_to_axis = (
        scaling_common.map_to_table_axis_parallel
        if size >= scaling_common.PARALLEL_CELLS
        else scaling_common.map_to_table_axis
    )
    map_to_axis(
        curve=curve_id,
        saturation=saturation,
        endpoints=endpoints,
        table_low=curve.low,
        table_middle=curve.middle,
        table_high=curve.high,
        complement=curve.complement,
        axis_is_own=curve.axis_is_own,
        epsilon=scaling_common.RANGE_EPSILON,
        out_axis=axis,  # type: ignore[arg-type]
        out_slope=slope,  # type: ignore[arg-type]
    )
    values = read_table(table, phase, axis, derivative=False)  # type: ignore[arg-type]
    slopes = read_table(table, phase, axis, derivative=True) if derivative else values  # type: ignore[arg-type]
    scaling_common.scale_relperm(
        curve=curve_id,
        relperm=values,
        derivative=slopes,
        axis_slope=slope,  # type: ignore[arg-type]
        axis_saturation=axis,  # type: ignore[arg-type]
        with_derivative=derivative,
        endpoints=endpoints,
        table_maximum=curve.maximum,
        table_middle_value=curve.middle_value,
        table_middle_saturation=curve.middle,
        complement=curve.complement,
        axis_is_own=curve.axis_is_own,
    )
    return slopes if derivative else values


def as_flat(values: typing.Any) -> tuple[NumberArray[OneDimension], tuple[int, ...]]:
    """Returns the values as a flat float64 array, and the shape to give the result."""
    array = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(array.reshape(-1)), array.shape  # type: ignore[return-value]


def query_scaled_oil_water_system(
    table: "TwoPhaseRelPermTable",
    water_saturation: typing.Any,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> tuple[typing.Any, typing.Any]:
    """
    Queries an oil-water table for cells with their own end-points: each phase at its own
    saturation mapped onto the table's range, then scaled to the cell's values.

    :param table: Oil-water table.
    :param water_saturation: Water saturation of the cells.
    :param endpoints: End-points of those cells, one value for each or one shared.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slopes with respect to water saturation.
    :returns: `(water, oil)` relative permeabilities or their slopes.
    """
    sw, shape = as_flat(water_saturation)
    swcr = table.get_critical_water_saturation()
    sowcr = table.get_residual_oil_saturation_water()
    water = make_table_curve(
        table=table,
        phase=FluidPhase.WATER,
        low=swcr,
        middle=1.0 - sowcr,
        high=table.get_maximum_water_saturation(),
        complement=1.0,
    )
    oil = make_table_curve(
        table=table,
        phase=FluidPhase.OIL,
        low=sowcr,
        middle=1.0 - swcr,
        high=1.0 - table.get_connate_water_saturation(),
        complement=1.0,
    )
    krw = scale_phase(
        table=table,
        phase=FluidPhase.WATER,
        curve_id=scaling_common.WATER_RELPERM,
        saturation=sw,
        curve=water,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    kro = scale_phase(
        table=table,
        phase=FluidPhase.OIL,
        curve_id=scaling_common.OIL_WATER_RELPERM,
        saturation=sw,
        curve=oil,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    return krw.reshape(shape), kro.reshape(shape)


def gas_oil_table_points(
    table: "TwoPhaseRelPermTable", connate_water: Number
) -> tuple[Number, Number, Number, Number]:
    """
    Returns where a gas-oil table's gas curve starts and ends and where its oil curve stops and
    starts, as gas saturations and oil saturations at the table's connate water. Worked out once
    for each connate water.

    :returns: `(critical_gas, maximum_gas, connate_gas, critical_oil)`.
    """
    return table.remember(
        key=("gas_oil_points", connate_water),
        compute=lambda: find_gas_oil_table_points(table=table, connate_water=connate_water),
    )


def find_gas_oil_table_points(
    table: "TwoPhaseRelPermTable", connate_water: Number
) -> tuple[Number, Number, Number, Number]:
    """
    Returns where a gas-oil table's gas curve starts and ends and where its oil curve stops and
    starts, as gas saturations and oil saturations at the table's connate water.

    :returns: `(critical_gas, maximum_gas, connate_gas, critical_oil)`.
    """
    reference = table.reference_saturation
    gas_axis = table.get_reference_axis_phase() == FluidPhase.GAS
    gas = table.get_gas_relative_permeability()
    oil = table.get_oil_relative_permeability()

    def gas_saturation(axis: Number) -> Number:
        return axis if gas_axis else 1.0 - connate_water - axis

    maximum_gas = gas_saturation(reference[-1] if gas_axis else reference[0])
    connate_gas = max(0.0, gas_saturation(reference[0] if gas_axis else reference[-1]))
    if gas_axis:
        start = table.get_reference_saturation_where_relperm_starts(gas)
        critical_gas = connate_gas if start is None else start
        stop = table.get_reference_saturation_where_relperm_stops(oil)
        critical_oil = max(0.0, 1.0 - connate_water - (reference[-1] if stop is None else stop))
    else:
        stop = table.get_reference_saturation_where_relperm_stops(gas)
        critical_gas = connate_gas if stop is None else max(0.0, gas_saturation(stop))
        start = table.get_reference_saturation_where_relperm_starts(oil)
        critical_oil = reference[0] if start is None else start
    return critical_gas, maximum_gas, connate_gas, critical_oil


def query_scaled_gas_oil_system(
    table: "TwoPhaseRelPermTable",
    gas_saturation: typing.Any,
    connate_water_saturation: Number,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> tuple[typing.Any, typing.Any]:
    """
    Queries a gas-oil table for cells with their own end-points, as `query_scaled_oil_water_system`
    does for the oil-water table. The oil saturation of a cell is `1 - SWL - Sg` with the cell's
    own connate water, which the table sees at its `connate_water_saturation`.

    :param table: Gas-oil table.
    :param gas_saturation: Gas saturation of the cells.
    :param connate_water_saturation: The connate water the table is read at.
    :param endpoints: End-points of those cells, one value for each or one shared.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slopes with respect to gas saturation.
    :returns: `(gas, oil)` relative permeabilities or their slopes.
    """
    sg, shape = as_flat(gas_saturation)
    swc = connate_water_saturation
    critical_gas, maximum_gas, connate_gas, critical_oil = gas_oil_table_points(
        table=table, connate_water=swc
    )
    gas = make_table_curve(
        table=table,
        phase=FluidPhase.GAS,
        low=critical_gas,
        middle=1.0 - critical_oil - swc,
        high=maximum_gas,
        complement=1.0 - swc,
    )
    oil = make_table_curve(
        table=table,
        phase=FluidPhase.OIL,
        low=critical_oil,
        middle=1.0 - critical_gas - swc,
        high=1.0 - swc - connate_gas,
        complement=1.0 - swc,
    )
    krg = scale_phase(
        table=table,
        phase=FluidPhase.GAS,
        curve_id=scaling_common.GAS_RELPERM,
        saturation=sg,
        curve=gas,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    kro = scale_phase(
        table=table,
        phase=FluidPhase.OIL,
        curve_id=scaling_common.OIL_GAS_RELPERM,
        saturation=sg,
        curve=oil,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    return krg.reshape(shape), kro.reshape(shape)


def query_scaled_gas_water_system(
    table: "TwoPhaseRelPermTable",
    water_saturation: typing.Any,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> tuple[typing.Any, typing.Any]:
    """
    Queries a gas-water table for cells with their own end-points, as `query_scaled_oil_water_system`
    does for the oil-water one: the water curve is a function of water saturation between `SWCR`
    and `SWU`, the gas curve of gas saturation `1 - Sw` between `SGCR` and `SGU`. `KRWR` is the
    water value at `1 - SGCR` and `KRGR` the gas value at `1 - SWCR`. A CO2 storage deck, whose
    brine is the water phase, is read the same way.

    :param table: Gas-water table.
    :param water_saturation: Water saturation of the cells.
    :param endpoints: End-points of those cells, one value for each or one shared.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slopes with respect to water saturation.
    :returns: `(water, gas)` relative permeabilities or their slopes.
    """
    sw, shape = as_flat(water_saturation)
    swcr = table.get_critical_water_saturation()
    sgcr = table.get_residual_gas_saturation()
    water = make_table_curve(
        table=table,
        phase=FluidPhase.WATER,
        low=swcr,
        middle=1.0 - sgcr,
        high=table.get_maximum_water_saturation(),
        complement=1.0,
    )
    gas = make_table_curve(
        table=table,
        phase=FluidPhase.GAS,
        low=sgcr,
        middle=1.0 - swcr,
        high=table.get_maximum_gas_saturation(),
        complement=1.0,
    )
    krw = scale_phase(
        table=table,
        phase=FluidPhase.WATER,
        curve_id=scaling_common.GAS_WATER_WATER_RELPERM,
        saturation=sw,
        curve=water,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    krg = scale_phase(
        table=table,
        phase=FluidPhase.GAS,
        curve_id=scaling_common.GAS_WATER_GAS_RELPERM,
        saturation=sw,
        curve=gas,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
    return krw.reshape(shape), krg.reshape(shape)
