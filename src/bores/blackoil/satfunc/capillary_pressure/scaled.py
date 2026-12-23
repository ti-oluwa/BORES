"""Reads capillary pressure tables through the end-points of each cell."""

import typing

import numpy as np

from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers
from bores.types import Boolean, FluidPhase, Integer, Number

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable

__all__ = [
    "query_scaled_gas_oil_capillary_pressure",
    "query_scaled_gas_water_capillary_pressure",
    "query_scaled_oil_water_capillary_pressure",
]


def scale_curve(
    *,
    table: "TwoPhaseCapillaryPressureTable",
    curve_id: Integer,
    saturation: typing.Any,
    low: Number,
    high: Number,
    axis_is_own: Boolean,
    complement: Number,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean,
) -> typing.Any:
    """
    Returns the capillary pressure of the cells, or its slope with respect to `saturation`.

    :param table: The table.
    :param curve_id: `OIL_WATER_PC` or `GAS_OIL_PC`.
    :param saturation: Water saturation for the oil-water curve, gas saturation for the other.
    :param low: Where the table's curve starts, in the saturation of the phase it is a function of.
    :param high: Where the table's curve ends.
    :param axis_is_own: Whether the table is indexed by that phase.
    :param complement: What the table's axis saturation adds up to with it.
    :param endpoints: End-points of the cells, one value for each or one shared.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slope instead of the value.
    """
    array = np.asarray(saturation, dtype=np.float64)
    flat = np.ascontiguousarray(array.reshape(-1))
    size = flat.shape[0]
    axis, slope = axis_buffers.axis_saturation[:size], axis_buffers.axis_slope[:size]
    map_to_axis = (
        scaling_common.map_to_table_axis_parallel
        if size >= scaling_common.PARALLEL_CELLS
        else scaling_common.map_to_table_axis
    )
    map_to_axis(
        curve=curve_id,
        saturation=flat,  # type: ignore[arg-type]
        endpoints=endpoints,
        table_low=low,
        table_middle=np.nan,
        table_high=high,
        complement=complement,
        axis_is_own=axis_is_own,
        epsilon=scaling_common.RANGE_EPSILON,
        out_axis=axis,  # type: ignore[arg-type]
        out_slope=slope,  # type: ignore[arg-type]
    )
    # Only the saturation of the phase the table is indexed by is read, so give it for both.
    values = np.array(
        table.get_capillary_pressure(wetting_saturation=axis, non_wetting_saturation=axis),
        dtype=np.float64,
    )
    slopes = (
        np.array(
            table.get_capillary_pressure_derivative(
                wetting_saturation=axis, non_wetting_saturation=axis
            ),
            dtype=np.float64,
        )
        if derivative
        else values
    )
    scaling_common.scale_capillary_pressure(
        curve=curve_id,
        capillary_pressure=values,  # type: ignore[arg-type]
        derivative=slopes,  # type: ignore[arg-type]
        axis_slope=slope,  # type: ignore[arg-type]
        with_derivative=derivative,
        endpoints=endpoints,
        table_maximum=float(np.max(np.abs(table.capillary_pressure))),
    )
    return (slopes if derivative else values).reshape(array.shape)


def query_scaled_oil_water_capillary_pressure(
    table: "TwoPhaseCapillaryPressureTable",
    water_saturation: typing.Any,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> typing.Any:
    """
    Queries an oil-water table for cells with their own end-points: the water saturation is mapped
    from the cell's `SWLPC` to `SWU` onto the table's range, and the pressure scaled to `PCW`.

    :param table: Oil-water capillary pressure table.
    :param water_saturation: Water saturation of the cells.
    :param endpoints: End-points of those cells.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slope with respect to water saturation.
    :returns: Capillary pressure, or its slope.
    """
    reference = table.reference_saturation
    axis_is_own = table.get_reference_axis_phase() == FluidPhase.WATER
    return scale_curve(
        table=table,
        curve_id=scaling_common.OIL_WATER_PC,
        saturation=water_saturation,
        low=table.get_connate_water_saturation(),
        high=float(reference[-1] if axis_is_own else 1.0 - reference[0]),
        axis_is_own=axis_is_own,
        complement=1.0,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )


def query_scaled_gas_oil_capillary_pressure(
    table: "TwoPhaseCapillaryPressureTable",
    gas_saturation: typing.Any,
    connate_water_saturation: Number,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> typing.Any:
    """
    Queries a gas-oil table for cells with their own end-points: the gas saturation is mapped from
    the cell's `SGLPC` to `SGU` onto the table's range, and the pressure scaled to `PCG`.

    :param table: Gas-oil capillary pressure table.
    :param gas_saturation: Gas saturation of the cells.
    :param connate_water_saturation: The connate water the table is read at.
    :param endpoints: End-points of those cells.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slope with respect to gas saturation.
    :returns: Capillary pressure, or its slope.
    """
    reference = table.reference_saturation
    swc = connate_water_saturation
    axis_is_own = table.get_reference_axis_phase() == FluidPhase.GAS
    if axis_is_own:
        low, high = reference[0], reference[-1]
    else:
        low, high = max(0.0, 1.0 - swc - reference[-1]), 1.0 - swc - reference[0]
    return scale_curve(
        table=table,
        curve_id=scaling_common.GAS_OIL_PC,
        saturation=gas_saturation,
        low=low,
        high=high,
        axis_is_own=axis_is_own,
        complement=1.0 - swc,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )


def query_scaled_gas_water_capillary_pressure(
    table: "TwoPhaseCapillaryPressureTable",
    water_saturation: typing.Any,
    *,
    endpoints: CellEndpoints,
    axis_buffers: TableAxisBuffers,
    derivative: Boolean = False,
) -> typing.Any:
    """
    Queries a gas-water table for cells with their own end-points. The gas-water pressure is a
    function of water saturation, as the oil-water one is: the saturation is mapped from the
    cell's `SWLPC` to `SWU` onto the table's range, and the pressure scaled to `PCW`, which is
    the maximum water capillary pressure of a gas-water system too.

    :param table: Gas-water capillary pressure table.
    :param water_saturation: Water saturation of the cells.
    :param endpoints: End-points of those cells.
    :param axis_buffers: Buffers at least as large as the number of cells.
    :param derivative: Return the slope with respect to water saturation.
    :returns: Capillary pressure, or its slope.
    """
    reference = table.reference_saturation
    axis_is_own = table.get_reference_axis_phase() == FluidPhase.WATER
    return scale_curve(
        table=table,
        curve_id=scaling_common.GAS_WATER_PC,
        saturation=water_saturation,
        low=table.get_connate_water_saturation(),
        high=float(reference[-1] if axis_is_own else 1.0 - reference[0]),
        axis_is_own=axis_is_own,
        complement=1.0,
        endpoints=endpoints,
        axis_buffers=axis_buffers,
        derivative=derivative,
    )
