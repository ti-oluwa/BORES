"""
Kernels that scale a saturation function to the end-points of a cell, as `ENDSCALE` does.

A curve is scaled in two steps. Its saturation is first mapped from the cell's range onto the
range of the table, piecewise linearly through the end-points, and the table is read at the
mapped saturation. The value that comes back is then scaled to the cell's maximum, or to the
values the cell gives at its critical saturations.
"""

import numba
import numpy as np

from bores.blackoil.interpolation import evaluate_hermite_point, evaluate_hermite_point_and_slope
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints
from bores.blackoil.satfunc.utils import element_at
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, TwoDimensions

__all__ = [
    "GAS_OIL_PC",
    "GAS_RELPERM",
    "GAS_WATER_GAS_RELPERM",
    "GAS_WATER_PC",
    "GAS_WATER_WATER_RELPERM",
    "OIL_GAS_RELPERM",
    "OIL_WATER_PC",
    "OIL_WATER_RELPERM",
    "RANGE_EPSILON",
    "WATER_RELPERM",
    "evaluate_scaled_curve_serial",
    "evaluate_scaled_relperm_parallel",
    "evaluate_scaled_relperm_serial",
    "fill_points",
    "map_saturation",
    "map_to_table_axis",
    "read_scaled_curve",
    "scale_capillary_pressure",
    "scale_relperm",
    "spread",
    "unmap_saturation",
]

RANGE_EPSILON = 1e-9
"""The width of a saturation range at or below which a curve is taken to have none."""

WATER_RELPERM = 0
"""The water relative permeability, a function of water saturation."""

OIL_WATER_RELPERM = 1
"""The oil relative permeability of the oil-water system, a function of oil saturation `1 - Sw`."""

GAS_RELPERM = 2
"""The gas relative permeability, a function of gas saturation."""

OIL_GAS_RELPERM = 3
"""The oil relative permeability of the gas-oil system, a function of oil saturation `1 - SWL - Sg`."""

OIL_WATER_PC = 4
"""The oil-water capillary pressure, a function of water saturation."""

GAS_OIL_PC = 5
"""The gas-oil capillary pressure, a function of gas saturation."""

GAS_WATER_WATER_RELPERM = 6
"""The water relative permeability of a gas-water system, a function of water saturation."""

GAS_WATER_GAS_RELPERM = 7
"""The gas relative permeability of a gas-water system, a function of gas saturation `1 - Sw`."""

GAS_WATER_PC = 8
"""The gas-water capillary pressure, a function of water saturation."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def map_saturation(
    saturation: Number,
    low: Number,
    middle: Number,
    high: Number,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    three_point: Boolean,
    epsilon: Number,
) -> tuple[Number, Number]:
    """
    Maps a saturation from the range of a cell onto the range of its table.

    The map is two-point, through `(low, high)` onto `(table_low, table_high)`, or three-point,
    through `(low, middle, high)` onto `(table_low, table_middle, table_high)`, in which case the
    slope at `middle` is that of the upper segment. A cell whose middle point is not strictly
    between its ends is two-point. A table's middle point may be one of its ends, as for a table
    whose oil is mobile down to no saturation at all: the cell's segment on that side then reads
    that one end of the table. The map is not clamped: the table holds its values constant beyond
    its ends.

    A range of no width has no slope, so the cell is a step from `table_low` to `table_high`.

    :param saturation: The saturation in the cell.
    :param low: Where the curve starts in the cell.
    :param middle: The middle point in the cell, or `NaN`.
    :param high: Where the curve ends in the cell.
    :param table_low: Where the curve starts in the table.
    :param table_middle: The middle point in the table, or `NaN`.
    :param table_high: Where the curve ends in the table.
    :param three_point: Whether to map through the middle point.
    :param epsilon: The width at or below which a range counts as having none.
    :returns: The saturation in the table, and the slope of the map.
    """
    if high - low <= epsilon:
        return (table_low if saturation <= low else table_high), 0.0
    if table_high - table_low <= epsilon:
        return table_low, 0.0
    if three_point and low < middle < high and table_low <= table_middle <= table_high:
        if saturation >= middle:
            slope = (table_high - table_middle) / (high - middle)
            return table_middle + (saturation - middle) * slope, slope

        slope = (table_middle - table_low) / (middle - low)
        return table_low + (saturation - low) * slope, slope

    slope = (table_high - table_low) / (high - low)
    return table_low + (saturation - low) * slope, slope


@numba.njit(cache=True, inline="always", error_model="numpy")
def get_curve_points(
    curve: Integer, endpoints: CellEndpoints, index: Integer
) -> tuple[Number, Number, Number, Number]:
    """
    Returns the start, middle and end of a curve in a cell, and the connate water that fixes its
    saturation frame, all read from the cell's end-points.
    """
    connate_water = element_at(array=endpoints.connate_water, index=index)
    if curve == WATER_RELPERM:
        return (
            element_at(array=endpoints.critical_water, index=index),
            1.0 - element_at(array=endpoints.critical_oil_water, index=index),
            element_at(array=endpoints.maximum_water, index=index),
            connate_water,
        )
    if curve == OIL_WATER_RELPERM:
        return (
            element_at(array=endpoints.critical_oil_water, index=index),
            1.0 - element_at(array=endpoints.critical_water, index=index),
            1.0 - connate_water,
            connate_water,
        )
    if curve == GAS_RELPERM:
        return (
            element_at(array=endpoints.critical_gas, index=index),
            1.0 - element_at(array=endpoints.critical_oil_gas, index=index) - connate_water,
            element_at(array=endpoints.maximum_gas, index=index),
            connate_water,
        )
    if curve == OIL_GAS_RELPERM:
        return (
            element_at(array=endpoints.critical_oil_gas, index=index),
            1.0 - element_at(array=endpoints.critical_gas, index=index) - connate_water,
            1.0 - connate_water - element_at(array=endpoints.connate_gas, index=index),
            connate_water,
        )
    if curve == OIL_WATER_PC or curve == GAS_WATER_PC:
        return (
            element_at(array=endpoints.capillary_connate_water, index=index),
            np.nan,
            element_at(array=endpoints.maximum_water, index=index),
            connate_water,
        )
    if curve == GAS_WATER_WATER_RELPERM:
        return (
            element_at(array=endpoints.critical_water, index=index),
            1.0 - element_at(array=endpoints.critical_gas, index=index),
            element_at(array=endpoints.maximum_water, index=index),
            connate_water,
        )
    if curve == GAS_WATER_GAS_RELPERM:
        return (
            element_at(array=endpoints.critical_gas, index=index),
            1.0 - element_at(array=endpoints.critical_water, index=index),
            element_at(array=endpoints.maximum_gas, index=index),
            connate_water,
        )
    return (
        element_at(array=endpoints.capillary_connate_gas, index=index),
        np.nan,
        element_at(array=endpoints.maximum_gas, index=index),
        connate_water,
    )


PARALLEL_CELLS = 4096
"""Cells at or above which a scaling kernel runs on all threads. Below it the serial loop wins."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def map_cell_to_table_axis(
    cell: Integer,
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    out_axis: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """Maps one cell's saturation onto the table's axis. See `map_to_table_axis`."""
    flips_phase = (
        curve == OIL_WATER_RELPERM or curve == OIL_GAS_RELPERM or curve == GAS_WATER_GAS_RELPERM
    )
    axis_sign = 1.0 if axis_is_own else -1.0
    query_sign = -1.0 if flips_phase else 1.0
    low, middle, high, connate_water = get_curve_points(
        curve=curve, endpoints=endpoints, index=cell
    )
    if curve == OIL_WATER_RELPERM or curve == GAS_WATER_GAS_RELPERM:
        own = 1.0 - saturation[cell]
    elif curve == OIL_GAS_RELPERM:
        own = 1.0 - connate_water - saturation[cell]
    else:
        own = saturation[cell]

    mapped, slope = map_saturation(
        saturation=own,
        low=low,
        middle=middle,
        high=high,
        table_low=table_low,
        table_middle=table_middle,
        table_high=table_high,
        three_point=endpoints.three_point,
        epsilon=epsilon,
    )
    out_axis[cell] = mapped if axis_is_own else complement - mapped
    out_slope[cell] = axis_sign * query_sign * slope


@numba.njit(cache=True, error_model="numpy")
def map_to_table_axis(
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    out_axis: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """
    Finds where to read the table for a curve, and how fast that moves with the saturation.

    The curve is a function of its own phase's saturation, which for the oil curves is derived
    from the saturation it is queried at: `1 - S` for oil-water, and `1 - SWL - S` for gas-oil.
    That saturation is mapped onto the table's range. If the table is indexed by another phase,
    the mapped saturation is subtracted from `complement`, which is `1` in the oil-water system
    and `1 - SWL` of the table in the gas-oil system.

    :param curve: Which curve, one of the curve ids of this module.
    :param saturation: Water saturation for the oil-water and gas-water curves, gas saturation
        for the others.
    :param endpoints: The end-points of the cells.
    :param table_low: Where the curve starts in the table.
    :param table_middle: The middle point of the curve in the table, or `NaN` for a capillary
        pressure curve.
    :param table_high: Where the curve ends in the table.
    :param complement: What the table's axis saturation adds up to with the curve's own phase.
    :param axis_is_own: Whether the table is indexed by the curve's own phase.
    :param epsilon: The width at or below which a range counts as having none.
    :param out_axis: Output, the saturation to read the table at.
    :param out_slope: Output, the derivative of `out_axis` with respect to `saturation`.
    """
    for cell in range(saturation.shape[0]):
        map_cell_to_table_axis(
            cell=cell,
            curve=curve,
            saturation=saturation,
            endpoints=endpoints,
            table_low=table_low,
            table_middle=table_middle,
            table_high=table_high,
            complement=complement,
            axis_is_own=axis_is_own,
            epsilon=epsilon,
            out_axis=out_axis,
            out_slope=out_slope,
        )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def map_to_table_axis_parallel(
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    out_axis: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """Maps every cell's saturation onto the table's axis, across the threads. See `map_to_table_axis`."""
    for cell in numba.prange(saturation.shape[0]):
        map_cell_to_table_axis(
            cell=cell,
            curve=curve,
            saturation=saturation,
            endpoints=endpoints,
            table_low=table_low,
            table_middle=table_middle,
            table_high=table_high,
            complement=complement,
            axis_is_own=axis_is_own,
            epsilon=epsilon,
            out_axis=out_axis,
            out_slope=out_slope,
        )


@numba.njit(cache=True, inline="always", error_model="numpy")
def scale_relperm_cell(
    i: Integer,
    curve: Integer,
    relperm: Number,
    derivative: Number,
    axis_slope: Number,
    axis_saturation: Number,
    with_derivative: Boolean,
    endpoints: CellEndpoints,
    table_maximum: Number,
    table_middle_value: Number,
    table_middle_saturation: Number,
    complement: Number,
    axis_is_own: Boolean,
) -> tuple[Number, Number]:
    """
    Scales one cell's table value and slope. See `scale_relperm`.

    :returns: The scaled relative permeability and its scaled slope, which is `derivative`
        unchanged when `with_derivative` is false.
    """
    if curve == WATER_RELPERM or curve == GAS_WATER_WATER_RELPERM:
        maximum = element_at(array=endpoints.maximum_water_relperm, index=i)
        middle = element_at(array=endpoints.water_relperm_at_critical_oil, index=i)
    elif curve == OIL_WATER_RELPERM:
        maximum = element_at(array=endpoints.maximum_oil_relperm, index=i)
        middle = element_at(array=endpoints.oil_relperm_at_critical_water, index=i)
    elif curve == GAS_RELPERM or curve == GAS_WATER_GAS_RELPERM:
        maximum = element_at(array=endpoints.maximum_gas_relperm, index=i)
        middle = element_at(array=endpoints.gas_relperm_at_critical_oil, index=i)
    else:
        maximum = element_at(array=endpoints.maximum_oil_relperm, index=i)
        middle = element_at(array=endpoints.oil_relperm_at_critical_gas, index=i)

    factor = 1.0
    if not np.isnan(maximum) or not np.isnan(middle):
        end_value = table_maximum if np.isnan(maximum) else maximum
        if not np.isnan(middle) and table_middle_value > 0.0:
            own = axis_saturation if axis_is_own else complement - axis_saturation
            if own <= table_middle_saturation:
                factor = middle / table_middle_value
                relperm = relperm * factor
            else:
                span = table_maximum - table_middle_value
                factor = (end_value - middle) / span if span != 0.0 else 1.0
                relperm = middle + (relperm - table_middle_value) * factor

        elif table_maximum > 0.0:
            factor = end_value / table_maximum
            relperm = relperm * factor

    if with_derivative:
        derivative = derivative * axis_slope * factor
    return relperm, derivative


@numba.njit(cache=True, error_model="numpy")
def scale_relperm(
    curve: Integer,
    relperm: NumberArray[OneDimension],
    derivative: NumberArray[OneDimension],
    axis_slope: NumberArray[OneDimension],
    axis_saturation: NumberArray[OneDimension],
    with_derivative: Boolean,
    endpoints: CellEndpoints,
    table_maximum: Number,
    table_middle_value: Number,
    table_middle_saturation: Number,
    complement: Number,
    axis_is_own: Boolean,
) -> None:
    """
    Scales the relative permeability that the table gave, and its slope, to the cell's values.

    A cell that gives only the maximum has its curve scaled to reach it. A cell that also gives
    the value at the critical saturation is scaled piecewise linearly through it: its two parts
    are each scaled to reach their ends. Where nothing is given, the relative permeability is
    left as it is, and so is the slope but for the slope of the saturation map.

    :param curve: Which relative permeability curve. In a gas-water system `KRWR` is the water
        value at `1 - SGCR` and `KRGR` the gas value at `1 - SWCR`.
    :param relperm: The table's value for each cell, scaled in place.
    :param derivative: The table's slope with respect to its axis. Scaled in place, to the slope
        with respect to the saturation the curve was queried at. Not read if `with_derivative`
        is false.
    :param axis_slope: The slope of the saturation map, from `map_to_table_axis`.
    :param axis_saturation: Where the table was read, from `map_to_table_axis`.
    :param with_derivative: Whether to scale `derivative`.
    :param endpoints: The end-points of the cells.
    :param table_maximum: The table's value at the end of the curve.
    :param table_middle_value: The table's value at its middle point.
    :param table_middle_saturation: The middle point of the curve in the table.
    :param complement: What the table's axis saturation adds up to with the curve's own phase.
    :param axis_is_own: Whether the table is indexed by the curve's own phase.
    """
    for i in range(relperm.shape[0]):
        scaled, scaled_slope = scale_relperm_cell(
            i=i,
            curve=curve,
            relperm=relperm[i],
            derivative=derivative[i],
            axis_slope=axis_slope[i],
            axis_saturation=axis_saturation[i],
            with_derivative=with_derivative,
            endpoints=endpoints,
            table_maximum=table_maximum,
            table_middle_value=table_middle_value,
            table_middle_saturation=table_middle_saturation,
            complement=complement,
            axis_is_own=axis_is_own,
        )
        relperm[i] = scaled
        if with_derivative:
            derivative[i] = scaled_slope


@numba.njit(cache=True, inline="always", error_model="numpy")
def evaluate_scaled_relperm_cell(
    cell: Integer,
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    table_maximum: Number,
    table_middle_value: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    floor: Number,
    with_derivative: Boolean,
    out_axis: NumberArray[OneDimension],
    out_axis_slope: NumberArray[OneDimension],
    out_value: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """
    Reads and scales one cell's relative permeability and, when asked, its slope: maps the
    saturation onto the table's axis, reads the cubic curve once, floors the value and slope the
    way `clamp_relperm` and `clamp_relperm_derivative` do, and scales them with `scale_relperm`.

    :param floor: The relative permeability floor, or `NaN` for none.
    :param knots: Axis of the table's curve.
    :param values: The curve's values at the knots.
    :param slopes: The curve's slopes at the knots.
    :param out_axis: Scratch, the saturation the table was read at.
    :param out_axis_slope: Scratch, the derivative of that saturation.
    :param out_value: Output, the scaled relative permeability.
    :param out_slope: Output, the scaled slope. Not written if `with_derivative` is false.
    """
    map_cell_to_table_axis(
        cell=cell,
        curve=curve,
        saturation=saturation,
        endpoints=endpoints,
        table_low=table_low,
        table_middle=table_middle,
        table_high=table_high,
        complement=complement,
        axis_is_own=axis_is_own,
        epsilon=epsilon,
        out_axis=out_axis,
        out_slope=out_axis_slope,
    )
    axis = out_axis[cell]
    if with_derivative:
        raw, raw_slope = evaluate_hermite_point_and_slope(
            knots=knots,
            values=values,
            slopes=slopes,
            query=axis,
            bounded=True,
        )
    else:
        raw = evaluate_hermite_point(
            knots=knots,
            values=values,
            slopes=slopes,
            query=axis,
            derivative=False,
            bounded=True,
        )
        raw_slope = 0.0

    if not np.isnan(floor):
        flat = np.sqrt(raw**2 + floor**2)
        raw_slope = raw_slope * raw / flat
        raw = flat

    scaled, scaled_slope = scale_relperm_cell(
        i=cell,
        curve=curve,
        relperm=raw,
        derivative=raw_slope,
        axis_slope=out_axis_slope[cell],
        axis_saturation=axis,
        with_derivative=with_derivative,
        endpoints=endpoints,
        table_maximum=table_maximum,
        table_middle_value=table_middle_value,
        table_middle_saturation=table_middle,
        complement=complement,
        axis_is_own=axis_is_own,
    )
    out_value[cell] = scaled
    if with_derivative:
        out_slope[cell] = scaled_slope


@numba.njit(cache=True, error_model="numpy")
def evaluate_scaled_relperm_serial(
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    table_maximum: Number,
    table_middle_value: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    floor: Number,
    with_derivative: Boolean,
    out_axis: NumberArray[OneDimension],
    out_axis_slope: NumberArray[OneDimension],
    out_value: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """Reads and scales the relative permeability of every cell, on one thread."""
    for cell in range(saturation.shape[0]):
        evaluate_scaled_relperm_cell(
            cell=cell,
            curve=curve,
            saturation=saturation,
            endpoints=endpoints,
            table_low=table_low,
            table_middle=table_middle,
            table_high=table_high,
            table_maximum=table_maximum,
            table_middle_value=table_middle_value,
            complement=complement,
            axis_is_own=axis_is_own,
            epsilon=epsilon,
            knots=knots,
            values=values,
            slopes=slopes,
            floor=floor,
            with_derivative=with_derivative,
            out_axis=out_axis,
            out_axis_slope=out_axis_slope,
            out_value=out_value,
            out_slope=out_slope,
        )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_scaled_relperm_parallel(
    curve: Integer,
    saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    table_maximum: Number,
    table_middle_value: Number,
    complement: Number,
    axis_is_own: Boolean,
    epsilon: Number,
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    floor: Number,
    with_derivative: Boolean,
    out_axis: NumberArray[OneDimension],
    out_axis_slope: NumberArray[OneDimension],
    out_value: NumberArray[OneDimension],
    out_slope: NumberArray[OneDimension],
) -> None:
    """Reads and scales the relative permeability of every cell, across the threads."""
    for cell in numba.prange(saturation.shape[0]):
        evaluate_scaled_relperm_cell(
            cell=cell,
            curve=curve,
            saturation=saturation,
            endpoints=endpoints,
            table_low=table_low,
            table_middle=table_middle,
            table_high=table_high,
            table_maximum=table_maximum,
            table_middle_value=table_middle_value,
            complement=complement,
            axis_is_own=axis_is_own,
            epsilon=epsilon,
            knots=knots,
            values=values,
            slopes=slopes,
            floor=floor,
            with_derivative=with_derivative,
            out_axis=out_axis,
            out_axis_slope=out_axis_slope,
            out_value=out_value,
            out_slope=out_slope,
        )


@numba.njit(cache=True, error_model="numpy")
def scale_capillary_pressure(
    curve: Integer,
    capillary_pressure: NumberArray[OneDimension],
    derivative: NumberArray[OneDimension],
    axis_slope: NumberArray[OneDimension],
    with_derivative: Boolean,
    endpoints: CellEndpoints,
    table_maximum: Number,
) -> None:
    """
    Scales the capillary pressure that the table gave, and its slope, to the cell's maximum.

    :param curve: `OIL_WATER_PC`, `GAS_OIL_PC` or `GAS_WATER_PC`, the last taking `PCW` too.
    :param capillary_pressure: The table's value for each cell, scaled in place.
    :param derivative: The table's slope with respect to its axis. Scaled in place, to the slope
        with respect to the saturation the curve was queried at. Not read if `with_derivative`
        is false.
    :param axis_slope: The slope of the saturation map, from `map_to_table_axis`.
    :param with_derivative: Whether to scale `derivative`.
    :param endpoints: The end-points of the cells.
    :param table_maximum: The largest absolute value on the table.
    """
    for i in range(capillary_pressure.shape[0]):
        if curve == OIL_WATER_PC or curve == GAS_WATER_PC:
            maximum = element_at(array=endpoints.maximum_oil_water_capillary_pressure, index=i)
        else:
            maximum = element_at(array=endpoints.maximum_gas_oil_capillary_pressure, index=i)

        factor = 1.0
        if not np.isnan(maximum) and table_maximum > 0.0:
            factor = maximum / table_maximum
            capillary_pressure[i] = capillary_pressure[i] * factor

        if with_derivative:
            derivative[i] = derivative[i] * axis_slope[i] * factor


@numba.njit(cache=True, inline="always", error_model="numpy")
def unmap_saturation(
    table_saturation: Number,
    low: Number,
    middle: Number,
    high: Number,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    three_point: Boolean,
    epsilon: Number,
) -> Number:
    """
    Maps a saturation of a table back onto the range of a cell, undoing `map_saturation`.

    A cell range of no width maps the whole table onto its one point, and a table range of no
    width maps onto where the cell's range starts.

    :param table_saturation: The saturation in the table.
    :param low: Where the curve starts in the cell.
    :param middle: The middle point in the cell, or `NaN`.
    :param high: Where the curve ends in the cell.
    :param table_low: Where the curve starts in the table.
    :param table_middle: The middle point in the table, or `NaN`.
    :param table_high: Where the curve ends in the table.
    :param three_point: Whether the map goes through the middle point.
    :param epsilon: The width at or below which a range counts as having none.
    :returns: The saturation in the cell.
    """
    if high - low <= epsilon:
        return low if table_saturation <= table_low else high

    if table_high - table_low <= epsilon:
        return low

    if three_point and low < middle < high and table_low <= table_middle <= table_high:
        # A segment of the table with no width is reached where the cell's middle point is
        if table_saturation >= table_middle:
            if table_high - table_middle <= epsilon:
                return middle

            return middle + (table_saturation - table_middle) * (high - middle) / (
                table_high - table_middle
            )

        if table_middle - table_low <= epsilon:
            return low

        return low + (table_saturation - table_low) * (middle - low) / (table_middle - table_low)
    return low + (table_saturation - table_low) * (high - low) / (table_high - table_low)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def spread(
    array: NumberArray[OneDimension], first: Integer, out: NumberArray[OneDimension]
) -> None:
    """
    Copies a chunk of per-cell values into a buffer, or repeats the one value all cells share.

    :param array: Values of every cell of the region, or one value for all of them.
    :param first: Position in the region of the chunk's first cell.
    :param out: The chunk's buffer.
    """
    if array.shape[0] == 1:
        out[:] = array[0]
    else:
        for k in range(out.shape[0]):
            out[k] = array[first + k]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def fill_points(
    curve_id: Integer,
    first: Integer,
    endpoints: CellEndpoints,
    points: NumberArray[TwoDimensions],
) -> None:
    """
    Picks a curve's end-points of the chunk's cells once, so the cell loop reads plain arrays.

    :param curve_id: Which of the six curves.
    :param first: Position in the region of the chunk's first cell.
    :param endpoints: The region's end-points.
    :param points: Six rows to fill: low, middle, high, connate water, maximum and the value at
        the middle point.
    """
    low, mid, high, cw, mx, md = points[0], points[1], points[2], points[3], points[4], points[5]
    e = endpoints
    spread(e.connate_water, first, cw)
    if curve_id == WATER_RELPERM:
        spread(e.critical_water, first, low)
        spread(e.critical_oil_water, first, mid)
        mid[:] = 1.0 - mid
        spread(e.maximum_water, first, high)
        spread(e.maximum_water_relperm, first, mx)
        spread(e.water_relperm_at_critical_oil, first, md)
    elif curve_id == OIL_WATER_RELPERM:
        spread(e.critical_oil_water, first, low)
        spread(e.critical_water, first, mid)
        mid[:] = 1.0 - mid
        high[:] = 1.0 - cw
        spread(e.maximum_oil_relperm, first, mx)
        spread(e.oil_relperm_at_critical_water, first, md)
    elif curve_id == GAS_RELPERM:
        spread(e.critical_gas, first, low)
        spread(e.critical_oil_gas, first, mid)
        mid[:] = 1.0 - mid - cw
        spread(e.maximum_gas, first, high)
        spread(e.maximum_gas_relperm, first, mx)
        spread(e.gas_relperm_at_critical_oil, first, md)
    elif curve_id == OIL_GAS_RELPERM:
        spread(e.critical_oil_gas, first, low)
        spread(e.critical_gas, first, mid)
        mid[:] = 1.0 - mid - cw
        spread(e.connate_gas, first, high)
        high[:] = 1.0 - cw - high
        spread(e.maximum_oil_relperm, first, mx)
        spread(e.oil_relperm_at_critical_gas, first, md)
    elif curve_id == OIL_WATER_PC:
        spread(e.capillary_connate_water, first, low)
        mid[:] = np.nan
        spread(e.maximum_water, first, high)
        spread(e.maximum_oil_water_capillary_pressure, first, mx)
        md[:] = np.nan
    else:
        spread(e.capillary_connate_gas, first, low)
        mid[:] = np.nan
        spread(e.maximum_gas, first, high)
        spread(e.maximum_gas_oil_capillary_pressure, first, mx)
        md[:] = np.nan


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def read_scaled_curve(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    numbers: NumberArray[OneDimension],
    curve_id: Integer,
    points: NumberArray[TwoDimensions],
    three_point: Boolean,
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """
    Reads one curve over a chunk, each cell's curve scaled to its own end-points.

    :param knots: Saturations of the curve's knots.
    :param values: The curve at the knots.
    :param slopes: Its slopes at the knots.
    :param numbers: The curve's row of `PackedCurves.numbers`.
    :param curve_id: Which of the six curves.
    :param points: The chunk's end-points, from `fill_points`.
    :param three_point: Whether the saturation is mapped through three points, not two.
    :param saturation: The chunk's saturation of the phase the curve is read at.
    :param value_out: Where the values go.
    :param slope_out: Where the slopes with respect to that saturation go.
    """
    floor = numbers[0]
    is_own = numbers[1] > 0.5
    is_pc = curve_id == OIL_WATER_PC or curve_id == GAS_OIL_PC
    t_low, t_mid, t_high = numbers[2], numbers[3], numbers[4]
    t_mid_value, t_max, complement = numbers[5], numbers[6], numbers[7]
    flips = curve_id == OIL_WATER_RELPERM or curve_id == OIL_GAS_RELPERM
    sign = (1.0 if is_own else -1.0) * (-1.0 if flips else 1.0)
    low, mid, high, cw, mx, md = points[0], points[1], points[2], points[3], points[4], points[5]
    floored = not np.isnan(floor)
    square = floor**2
    for k in range(saturation.shape[0]):
        own = saturation[k]
        if curve_id == OIL_WATER_RELPERM:
            own = 1.0 - own
        elif curve_id == OIL_GAS_RELPERM:
            own = 1.0 - cw[k] - own

        mapped, m = map_saturation(
            saturation=own,
            low=low[k],
            middle=mid[k],
            high=high[k],
            table_low=t_low,
            table_middle=t_mid,
            table_high=t_high,
            three_point=three_point,
            epsilon=RANGE_EPSILON,
        )
        axis = mapped if is_own else complement - mapped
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

        maximum, middle = mx[k], md[k]
        factor = 1.0
        if is_pc:
            if not np.isnan(maximum) and t_max > 0.0:
                factor = maximum / t_max
                value = value * factor
        elif not np.isnan(maximum) or not np.isnan(middle):
            end = t_max if np.isnan(maximum) else maximum
            if not np.isnan(middle) and t_mid_value > 0.0:
                if (axis if is_own else complement - axis) <= t_mid:
                    factor = middle / t_mid_value
                    value = value * factor
                else:
                    span = t_max - t_mid_value
                    factor = (end - middle) / span if span != 0.0 else 1.0
                    value = middle + (value - t_mid_value) * factor
            elif t_max > 0.0:
                factor = end / t_max
                value = value * factor
        value_out[k] = value
        slope_out[k] = slope * (sign * m) * factor


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def evaluate_scaled_curve_serial(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    numbers: NumberArray[OneDimension],
    curve_id: Integer,
    endpoints: CellEndpoints,
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """
    Reads and scales one curve for cells from the first, on one thread, from plain arrays.

    The end-points are picked once for all the cells, so the cell loop reads no array of the
    `CellEndpoints`, which is slow, and this is faster than `evaluate_scaled_relperm_serial`.

    :param knots: Axis of the table's curve.
    :param values: The curve's values at the knots.
    :param slopes: The curve's slopes at the knots.
    :param numbers: The curve's row of the packed numbers: floor, whether the axis is the
        curve's own phase, low, middle, high, middle value, maximum and complement of the table.
    :param curve_id: Which curve.
    :param endpoints: The cells' end-points, one value for all or one for each.
    :param saturation: The saturation each cell's curve is read at.
    :param value_out: Where the scaled values go.
    :param slope_out: Where the scaled slopes go.
    """
    points = np.empty((6, saturation.shape[0]))
    fill_points(curve_id, 0, endpoints, points)
    read_scaled_curve(
        knots=knots,
        values=values,
        slopes=slopes,
        numbers=numbers,
        curve_id=curve_id,
        points=points,
        three_point=endpoints.three_point,
        saturation=saturation,
        value_out=value_out,
        slope_out=slope_out,
    )
