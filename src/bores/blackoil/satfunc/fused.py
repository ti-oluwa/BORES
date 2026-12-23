"""
One compiled pass over a region's cells for tabular three-phase saturation functions.

A `ThreePhaseRelPermTable` of two plain `TwoPhaseRelPermTable`s with a built-in mixing rule (or
none), and a tabular `ThreePhaseCapillaryPressureTable` if there is one, read the six curves
(water, oil-water oil, gas, gas-oil oil, and the two capillary pressures), mix the oil curves and
write every field of the `SatFuncCache` in one parallel kernel. The results equal those of the
tables' own `evaluate_with_derivatives` bit for bit, scaled by end-points or not.

What it does not read falls back to the tables: hysteresis, Corey and LET models, capillary
pressure models, custom mixing rules, gas-water tables and anything that is not `float64`.

Each curve is read for a chunk of cells at a time, from plain arrays, because reading the arrays
of a `NamedTuple` inside the cell loop is slow, and the six curves are packed into one set of
flat arrays with offsets. Neither `fastmath` nor a different order of operations is used: both
break the bit equality with the tables.
"""

import typing
import weakref

import attrs
import numba
import numpy as np
import numpy.typing as npt

from bores.blackoil.interpolation import evaluate_hermite_point_and_slope
from bores.blackoil.satfunc.capillary_pressure.tables import (
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
)
from bores.blackoil.satfunc.relperm import mixing_rules
from bores.blackoil.satfunc.relperm import scaled as scaled_relperm
from bores.blackoil.satfunc.relperm.tables import (
    ThreePhaseRelPermTable,
    TwoPhaseRelPermTable,
    validate_saturation_range,
)
from bores.blackoil.satfunc.scaling import kernels as scaling_kernels
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.blackoil.satfunc.utils import element_at
from bores.constants import c
from bores.errors import ValidationError
from bores.types import (
    Boolean,
    FluidPhase,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = ["evaluate_fused", "get_fused_plan"]

CHUNK_SIZE = 512
"""Cells read together, one curve at a time, so the per-curve work stays on plain arrays."""

PARALLEL_CELLS = 4096
"""Cells from which the chunks run in parallel. Fewer run in one chunk on the calling thread."""

NO_RULE = 9
"""The rule id of a table with no mixing rule: the smaller oil curve, ties to the oil-water one."""

CURVES = (
    scaling_kernels.WATER,
    scaling_kernels.OIL_WATER,
    scaling_kernels.GAS,
    scaling_kernels.OIL_GAS,
    scaling_kernels.OIL_WATER_PC,
    scaling_kernels.GAS_OIL_PC,
)
"""The six curves in the order they are packed."""

FIELD_COUNT = 20
"""Fields of a `SatFuncCache` the kernel writes, in the order of `FusedOutputs`."""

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
    """The six curves end to end, with where each one starts."""

    knots: NumberArray[OneDimension]
    values: NumberArray[OneDimension]
    slopes: NumberArray[OneDimension]
    starts: NumberArray[OneDimension]
    """Offset of each curve in the three arrays above, and the length of all of them."""
    numbers: typing.Any
    """One row of eight per curve: floor, whether the axis is the curve's own phase, low, middle,
    high, middle value, maximum, and what the axis adds up to."""


@attrs.frozen(slots=True)
class FusedPlan:
    """What the kernel needs from a region's tables, worked out once."""

    plain: PackedCurves
    """The curves read as the tables are."""

    scaled: PackedCurves | None
    """The curves read with each cell's end-points, or `None` for a region that is not scaled."""

    rule_id: Integer
    """The compiled mixing rule."""

    reads_at_oil_saturation: Boolean
    """Whether the oil curves are read at the oil saturation, as `eclipse_rule` does."""

    connate_water: Number
    """Connate water saturation of the relative permeability table."""

    mixing_inputs: dict[str, NumberArray[OneDimension]]
    """What the rule reads besides the curves, for cells read as the tables are."""

    has_capillary_pressure: Boolean
    """Whether the region has a capillary pressure table."""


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
    if curve_id == scaling_kernels.WATER:
        spread(e.critical_water, first, low)
        spread(e.critical_oil_water, first, mid)
        mid[:] = 1.0 - mid
        spread(e.maximum_water, first, high)
        spread(e.maximum_water_relperm, first, mx)
        spread(e.water_relperm_at_critical_oil, first, md)
    elif curve_id == scaling_kernels.OIL_WATER:
        spread(e.critical_oil_water, first, low)
        spread(e.critical_water, first, mid)
        mid[:] = 1.0 - mid
        high[:] = 1.0 - cw
        spread(e.maximum_oil_relperm, first, mx)
        spread(e.oil_relperm_at_critical_water, first, md)
    elif curve_id == scaling_kernels.GAS:
        spread(e.critical_gas, first, low)
        spread(e.critical_oil_gas, first, mid)
        mid[:] = 1.0 - mid - cw
        spread(e.maximum_gas, first, high)
        spread(e.maximum_gas_relperm, first, mx)
        spread(e.gas_relperm_at_critical_oil, first, md)
    elif curve_id == scaling_kernels.OIL_GAS:
        spread(e.critical_oil_gas, first, low)
        spread(e.critical_gas, first, mid)
        mid[:] = 1.0 - mid - cw
        spread(e.connate_gas, first, high)
        high[:] = 1.0 - cw - high
        spread(e.maximum_oil_relperm, first, mx)
        spread(e.oil_relperm_at_critical_gas, first, md)
    elif curve_id == scaling_kernels.OIL_WATER_PC:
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
    is_pc = curve_id == scaling_kernels.OIL_WATER_PC or curve_id == scaling_kernels.GAS_OIL_PC
    t_low, t_mid, t_high = numbers[2], numbers[3], numbers[4]
    t_mid_value, t_max, complement = numbers[5], numbers[6], numbers[7]
    flips = curve_id == scaling_kernels.OIL_WATER or curve_id == scaling_kernels.OIL_GAS
    sign = (1.0 if is_own else -1.0) * (-1.0 if flips else 1.0)
    low, mid, high, cw, mx, md = points[0], points[1], points[2], points[3], points[4], points[5]
    floored = not np.isnan(floor)
    square = floor**2
    for k in range(saturation.shape[0]):
        own = saturation[k]
        if curve_id == scaling_kernels.OIL_WATER:
            own = 1.0 - own
        elif curve_id == scaling_kernels.OIL_GAS:
            own = 1.0 - cw[k] - own

        mapped, m = scaling_kernels.map_saturation(
            saturation=own,
            low=low[k],
            middle=mid[k],
            high=high[k],
            table_low=t_low,
            table_middle=t_mid,
            table_high=t_high,
            three_point=three_point,
            epsilon=scaling_kernels.RANGE_EPSILON,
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


@numba.njit(cache=True, inline="always", error_model="numpy")
def mix_oil_curves(
    rule: Integer,
    kro_w: Number,
    kro_g: Number,
    krw: Number,
    krg: Number,
    kr_max: Number,
    sw: Number,
    so: Number,
    sg: Number,
    swc: Number,
    sorw: Number,
    sorg: Number,
    minimum_mobile_pore_space: Number,
) -> tuple[Number, tuple[Number, ...]]:
    """
    Mixes the two oil curves with a built-in rule, and returns the oil relative permeability and
    its seven partial derivatives.

    :param rule: The rule id, `NO_RULE` for none. An id that is none of those would act as none.
    :returns: The oil relative permeability and the partials of the rule.
    """
    if rule == mixing_rules.BAKER_LINEAR_RULE:
        return (
            mixing_rules._baker_value(
                kro_w=kro_w,
                kro_g=kro_g,
                water_saturation=sw,
                gas_saturation=sg,
                irreducible_water_saturation=swc,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
            mixing_rules._baker_derivatives(
                kro_w=kro_w,
                kro_g=kro_g,
                water_saturation=sw,
                gas_saturation=sg,
                irreducible_water_saturation=swc,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
        )
    if rule == mixing_rules.STONE_II_RULE:
        return (
            mixing_rules._stone_II_value(
                kro_w=kro_w,
                kro_g=kro_g,
                krw=krw,
                krg=krg,
                kr_max=kr_max,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
            mixing_rules._stone_II_derivatives(
                kro_w=kro_w,
                kro_g=kro_g,
                krw=krw,
                krg=krg,
                kr_max=kr_max,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
        )
    if rule == mixing_rules.STONE_I_RULE:
        return (
            mixing_rules._stone_I_value(
                kro_w=kro_w,
                kro_g=kro_g,
                kr_max=kr_max,
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                irreducible_water_saturation=swc,
                residual_oil_saturation_water=sorw,
                residual_oil_saturation_gas=sorg,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
            mixing_rules._stone_I_derivatives(
                kro_w=kro_w,
                kro_g=kro_g,
                kr_max=kr_max,
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                irreducible_water_saturation=swc,
                residual_oil_saturation_water=sorw,
                residual_oil_saturation_gas=sorg,
                minimum_mobile_pore_space=minimum_mobile_pore_space,
            ),
        )
    if rule == mixing_rules.MIN_RULE:
        return min(kro_w, kro_g), mixing_rules._min_derivatives(kro_w=kro_w, kro_g=kro_g)
    # No rule: a tie goes to the oil-water curve
    weight = 1.0 if kro_w <= kro_g else 0.0
    return min(kro_w, kro_g), (weight, 1.0 - weight, 0.0, 0.0, 0.0, 0.0, 0.0)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def evaluate_chunk(
    start: Integer,
    stop: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    has_capillary_pressure: Boolean,
    rule: Integer,
    at_oil: Boolean,
    table_connate_water: Number,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    scaled: Boolean,
    endpoints: CellEndpoints,
    saturation_epsilon: Number,
    minimum_mobile_pore_space: Number,
    out: FusedOutputs,
) -> Integer:
    """
    Evaluates the cells `start` to `stop` of a region and writes their cache fields.

    :param start: Position in the region of the chunk's first cell.
    :param stop: Position after its last.
    :param cells: Grid cell of each position in the region, or empty when the region is every cell.
    :param sw_all: Water saturation of every grid cell.
    :param so_all: Oil saturation of every grid cell.
    :param sg_all: Gas saturation of every grid cell.
    :param packed: The six curves.
    :param has_capillary_pressure: Whether to read the capillary pressure curves.
    :param rule: The compiled mixing rule.
    :param at_oil: Whether both oil curves are read at the oil saturation.
    :param table_connate_water: Connate water of a region read as its tables are.
    :param kr_max: What the Stone rules read, one value or one per position.
    :param swc_input: The same for connate water.
    :param sorw_input: The same for residual oil to water.
    :param sorg_input: The same for residual oil to gas.
    :param scaled: Whether the curves are scaled to `endpoints`.
    :param endpoints: The region's end-points, indexed by position in the region.
    :param saturation_epsilon: Tolerance for a saturation sum to count as 1.
    :param minimum_mobile_pore_space: Passed to the mixing rule.
    :param out: The cache fields.
    :returns: How many cells have a saturation outside `[0, 1]`, in which case nothing of the
        chunk is written.
    """
    n = stop - start
    every = cells.shape[0] == 0
    bad = 0
    buffers = np.empty((21, n))
    points = np.empty((6, n))
    at = np.empty(n, dtype=np.int64)
    for k in range(n):
        cell = start + k if every else cells[start + k]
        at[k] = cell
        w, o, g = sw_all[cell], so_all[cell], sg_all[cell]
        buffers[0, k] = w
        buffers[1, k] = g
        scale = 1.0
        if w < 0 or w > 1 or o < 0 or o > 1 or g < 0 or g > 1:
            bad += 1
        total = w + o + g

        if abs(total - 1.0) > saturation_epsilon and total > 0.0:
            w = w / total
            o = o / total
            g = g / total
            scale = 1.0 / total
        buffers[2, k] = w
        buffers[3, k] = o
        buffers[4, k] = g
        buffers[5, k] = scale

    if bad:
        return bad
    if at_oil:
        # Both oil curves are read at the cell's oil saturation
        connate = buffers[20]
        if scaled:
            spread(endpoints.connate_water, start, connate)
        else:
            connate[:] = table_connate_water
        for k in range(n):
            above = max(buffers[2, k], connate[k])
            moves = 1.0 if buffers[2, k] > connate[k] else 0.0
            buffers[18, k] = above + buffers[4, k]
            buffers[19, k] = buffers[4, k] + above - connate[k]
            buffers[20, k] = moves

    for j in range(6 if has_capillary_pressure else 4):
        axis = buffers[(2, 18 if at_oil else 2, 4, 19 if at_oil else 4, 0, 1)[j]]
        p, e = packed.starts[j], packed.starts[j + 1]
        if scaled:
            fill_points(
                curve_id=CURVES[j],
                first=start,
                endpoints=endpoints,
                points=points,
            )
            read_scaled_curve(
                knots=packed.knots[p:e],  # type: ignore[arg-type]
                values=packed.values[p:e],  # type: ignore[arg-type]
                slopes=packed.slopes[p:e],  # type: ignore[arg-type]
                numbers=packed.numbers[j],
                curve_id=CURVES[j],
                points=points,
                three_point=endpoints.three_point,
                saturation=axis,
                value_out=buffers[6 + 2 * j],
                slope_out=buffers[7 + 2 * j],
            )
        else:
            read_curve(
                knots=packed.knots[p:e],  # type: ignore[arg-type]
                values=packed.values[p:e],  # type: ignore[arg-type]
                slopes=packed.slopes[p:e],  # type: ignore[arg-type]
                numbers=packed.numbers[j],
                saturation=axis,
                value_out=buffers[6 + 2 * j],
                slope_out=buffers[7 + 2 * j],
            )

    for k in range(n):
        i = start + k
        cell = at[k]
        scale = buffers[5, k]
        krw, dkrw = buffers[6, k], buffers[7, k]
        kow, dkow = buffers[8, k], buffers[9, k]
        krg, dkrg = buffers[10, k], buffers[11, k]
        kog, dkog = buffers[12, k], buffers[13, k]
        kro, d = mix_oil_curves(
            rule=rule,
            kro_w=kow,
            kro_g=kog,
            krw=krw,
            krg=krg,
            kr_max=element_at(array=kr_max, index=i),
            sw=buffers[2, k],
            so=buffers[3, k],
            sg=buffers[4, k],
            swc=element_at(array=swc_input, index=i),
            sorw=element_at(array=sorw_input, index=i),
            sorg=element_at(array=sorg_input, index=i),
            minimum_mobile_pore_space=minimum_mobile_pore_space,
        )
        out.krw[cell] = krw
        out.kro[cell] = kro
        out.krg[cell] = krg
        out.dkrw_dsw[cell] = dkrw * scale
        out.dkrw_dso[cell] = 0.0
        out.dkrw_dsg[cell] = 0.0
        out.dkrg_dsw[cell] = 0.0
        out.dkrg_dso[cell] = 0.0
        out.dkrg_dsg[cell] = dkrg * scale
        out.dkro_dso[cell] = d[5] * scale
        if at_oil:
            # Each oil curve moves with Sw (above connate) and with Sg
            moves = buffers[20, k]
            out.dkro_dsw[cell] = (
                d[0] * (dkow * moves) + d[1] * (dkog * moves) + d[2] * dkrw + d[4]
            ) * scale
            out.dkro_dsg[cell] = (d[0] * dkow + d[1] * dkog + d[3] * dkrg + d[6]) * scale
        else:
            out.dkro_dsw[cell] = (d[0] * dkow + d[2] * dkrw + d[4]) * scale
            out.dkro_dsg[cell] = (d[1] * dkog + d[3] * dkrg + d[6]) * scale

    if has_capillary_pressure:
        for k in range(n):
            cell = at[k]
            out.pcow[cell] = buffers[14, k]
            out.dpcow_dsw[cell] = buffers[15, k]
            out.pcgo[cell] = buffers[16, k]
            out.dpcgo_dsg[cell] = buffers[17, k]
            out.dpcow_dso[cell] = 0.0
            out.dpcgo_dso[cell] = 0.0
            out.pcgw[cell] = 0.0
            out.dpcgw_dsg[cell] = 0.0
    return bad


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_chunks(
    n: Integer,
    chunk: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    has_capillary_pressure: Boolean,
    rule: Integer,
    at_oil: Boolean,
    table_connate_water: Number,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    scaled: Boolean,
    endpoints: CellEndpoints,
    saturation_epsilon: Number,
    minimum_mobile_pore_space: Number,
    out: FusedOutputs,
) -> Integer:
    """
    Runs `evaluate_chunk` over the region's chunks in parallel. Takes what it takes, and returns
    how many cells have a saturation out of range, all chunks together.
    """
    bad = 0
    for k in numba.prange((n + chunk - 1) // chunk):
        bad += evaluate_chunk(
            start=k * chunk,
            stop=min((k + 1) * chunk, n),
            cells=cells,
            sw_all=sw_all,
            so_all=so_all,
            sg_all=sg_all,
            packed=packed,
            has_capillary_pressure=has_capillary_pressure,
            rule=rule,
            at_oil=at_oil,
            table_connate_water=table_connate_water,
            kr_max=kr_max,
            swc_input=swc_input,
            sorw_input=sorw_input,
            sorg_input=sorg_input,
            scaled=scaled,
            endpoints=endpoints,
            saturation_epsilon=saturation_epsilon,
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            out=out,
        )
    return bad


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


def pack_curves(rows: tuple[CurveRow, ...]) -> PackedCurves:
    """
    Packs the six curves into flat arrays.

    :param rows: The six curves, in the order of `CURVES`.
    :returns: The packed curves.
    """
    return PackedCurves(
        knots=np.concatenate([row.knots for row in rows]),  # type: ignore[arg-type]
        values=np.concatenate([row.values for row in rows]),  # type: ignore[arg-type]
        slopes=np.concatenate([row.slopes for row in rows]),  # type: ignore[arg-type]
        starts=np.cumsum([0] + [len(row.knots) for row in rows]),  # type: ignore[arg-type]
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


def resolve_rule(rule: typing.Any) -> tuple[Integer, Boolean] | None:
    """
    Finds the compiled form of a mixing rule.

    Matched on the rule's functions, so a rule made from a built-in's own pair (`eclipse_rule`
    shares Baker's) is covered, with the flag that says where it reads the oil curves.

    :param rule: The table's mixing rule, or `None`.
    :returns: The rule id and whether the oil curves are read at the oil saturation, or `None` for
        a rule with no compiled form.
    """
    if rule is None:
        return NO_RULE, False
    for _, rule_id, func, dfunc in mixing_rules.BUILTIN_RULES:
        if getattr(rule, "func", None) is func and getattr(rule, "_dfunc", None) is dfunc:
            return rule_id, bool(rule.reads_at_oil_saturation)
    return None


def can_fuse(tables: SatFuncTables) -> Boolean:
    """
    Tells whether a region's tables are read by the kernel.

    :param tables: The region's saturation function tables.
    :returns: `True` for plain float64 tables with a built-in rule or none, and a plain capillary
        pressure table or none.
    """
    relperm = tables.relative_permeability
    capillary_pressure = tables.capillary_pressure
    if (
        not isinstance(relperm, ThreePhaseRelPermTable)
        or type(relperm) is not ThreePhaseRelPermTable
    ):
        return False
    oil_water, gas_oil = relperm.oil_water_table, relperm.gas_oil_table
    if not (type(oil_water) is type(gas_oil) is TwoPhaseRelPermTable):
        return False
    if any(np.dtype(t.dtype) != np.float64 for t in (relperm, oil_water, gas_oil)):
        return False
    if resolve_rule(relperm.mixing_rule) is None:
        return False
    if capillary_pressure is None:
        return True
    return isinstance(capillary_pressure, ThreePhaseCapillaryPressureTable) and all(
        np.dtype(t.dtype) == np.float64
        for t in (
            capillary_pressure,
            capillary_pressure.oil_water_table,
            capillary_pressure.gas_oil_table,
        )
    )


def build_plan(tables: SatFuncTables, *, scaled: Boolean) -> FusedPlan:
    """
    Works out what the kernel reads from a region's tables.

    :param tables: The region's tables, which `can_fuse`.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan.
    """
    relperm = typing.cast(ThreePhaseRelPermTable, tables.relative_permeability)
    capillary_pressure = typing.cast(
        ThreePhaseCapillaryPressureTable | None, tables.capillary_pressure
    )
    oil_water, gas_oil = relperm.oil_water_table, relperm.gas_oil_table
    connate_water = float(relperm.get_connate_water_saturation())
    resolved = resolve_rule(relperm.mixing_rule)
    assert resolved is not None

    def build_rows(*, with_points: Boolean) -> tuple[CurveRow, ...]:
        water = oil_water_oil = gas = gas_oil_oil = None
        if with_points:
            critical_water = oil_water.get_critical_water_saturation()
            residual_oil = oil_water.get_residual_oil_saturation_water()
            critical_gas, maximum_gas, connate_gas, critical_oil = (
                scaled_relperm.gas_oil_table_points(table=gas_oil, connate_water=connate_water)
            )
            water = (
                critical_water,
                1.0 - residual_oil,
                oil_water.get_maximum_water_saturation(),
                1.0,
            )
            oil_water_oil = (
                residual_oil,
                1.0 - critical_water,
                1.0 - oil_water.get_connate_water_saturation(),
                1.0,
            )
            gas = (
                critical_gas,
                1.0 - critical_oil - connate_water,
                maximum_gas,
                1.0 - connate_water,
            )
            gas_oil_oil = (
                critical_oil,
                1.0 - critical_gas - connate_water,
                1.0 - connate_water - connate_gas,
                1.0 - connate_water,
            )

        relperm_rows = (
            get_relperm_curve(
                table=oil_water,
                phase=FluidPhase.WATER,
                own_phase=FluidPhase.WATER,
                complement=1.0,
                points=water,
            ),
            get_relperm_curve(
                table=oil_water,
                phase=FluidPhase.OIL,
                own_phase=FluidPhase.WATER,
                complement=1.0,
                points=oil_water_oil,
            ),
            get_relperm_curve(
                table=gas_oil,
                phase=FluidPhase.GAS,
                own_phase=FluidPhase.GAS,
                complement=1.0 - connate_water,
                points=gas,
            ),
            get_relperm_curve(
                table=gas_oil,
                phase=FluidPhase.OIL,
                own_phase=FluidPhase.GAS,
                complement=1.0 - connate_water,
                points=gas_oil_oil,
            ),
        )
        if capillary_pressure is None:
            return (*relperm_rows, relperm_rows[0], relperm_rows[0])

        capillary_connate_water = capillary_pressure.get_connate_water_saturation()
        return (
            *relperm_rows,
            get_capillary_pressure_curve(
                table=capillary_pressure.oil_water_table,
                own_phase=FluidPhase.WATER,
                connate_water=capillary_connate_water,
            ),
            get_capillary_pressure_curve(
                table=capillary_pressure.gas_oil_table,
                own_phase=FluidPhase.GAS,
                connate_water=capillary_connate_water,
            ),
        )

    return FusedPlan(
        plain=pack_curves(build_rows(with_points=False)),
        scaled=pack_curves(build_rows(with_points=True)) if scaled else None,
        rule_id=resolved[0],
        reads_at_oil_saturation=resolved[1],
        connate_water=connate_water,
        mixing_inputs={  # type: ignore[arg-type]
            name: np.array([value], dtype=np.float64)
            for name, value in relperm.get_mixing_inputs(None).items()
        },
        has_capillary_pressure=capillary_pressure is not None,
    )


PLANS: dict[tuple[Integer, Boolean], FusedPlan | None] = {}
"""Plans by table identity, dropped with the tables."""


def get_fused_plan(tables: SatFuncTables, *, scaled: Boolean) -> FusedPlan | None:
    """
    Returns the plan for a region's tables, built on first use, or `None` if the kernel does not
    read them.

    :param tables: The region's tables.
    :param scaled: Whether the region's cells are scaled to end-points.
    :returns: The plan, or `None`.
    """
    key = (id(tables), bool(scaled))
    if key in PLANS:
        return PLANS[key]

    plan = build_plan(tables, scaled=scaled) if can_fuse(tables) else None
    PLANS[key] = plan
    weakref.finalize(tables, PLANS.pop, key, None)
    return plan


def is_contiguous_float64(array: npt.NDArray[typing.Any]) -> Boolean:
    """Whether an array is one-dimensional, `float64` and contiguous, as the kernel reads it."""
    return array.dtype == np.float64 and array.ndim == 1 and array.flags.c_contiguous


def evaluate_fused(
    *,
    tables: SatFuncTables,
    cells: IntCellArray | None,
    water_saturation: NumberArray[OneDimension],
    oil_saturation: NumberArray[OneDimension],
    gas_saturation: NumberArray[OneDimension],
    endpoints: CellEndpoints | None,
    fields: typing.Sequence[NumberArray[OneDimension]],
    capillary_effects_enabled: Boolean,
) -> Boolean:
    """
    Evaluates a region into the cache fields in one compiled pass, if the kernel reads its tables.

    :param tables: The region's tables.
    :param cells: The grid cells of the region, or `None` when it is every cell.
    :param water_saturation: Water saturation of every grid cell.
    :param oil_saturation: Oil saturation of every grid cell.
    :param gas_saturation: Gas saturation of every grid cell.
    :param endpoints: The end-points that scale the region's curves, or `None` for none.
    :param fields: The first twenty fields of the `SatFuncCache`, in its order.
    :param capillary_effects_enabled: Whether the capillary pressures are written.
    :returns: `True` if the region was written, `False` if the tables must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    scaled = endpoints is not None
    plan = get_fused_plan(tables, scaled=scaled)
    if plan is None:
        return False
    if not all(
        is_contiguous_float64(array)
        for array in (water_saturation, oil_saturation, gas_saturation, *fields[:FIELD_COUNT])
    ):
        return False
    packed = plan.scaled if scaled else plan.plain
    assert packed is not None

    relperm = typing.cast(ThreePhaseRelPermTable, tables.relative_permeability)
    inputs = plan.mixing_inputs
    if endpoints is not None:
        inputs = {
            name: np.atleast_1d(np.asarray(value, dtype=np.float64))
            for name, value in relperm.get_mixing_inputs(endpoints).items()
        }
    if cells is not None and cells.dtype != np.int64:
        cells = cells.astype(np.int64)

    count = len(water_saturation) if cells is None else len(cells)
    arguments = dict(
        cells=EMPTY_CELLS if cells is None else cells,
        sw_all=water_saturation,
        so_all=oil_saturation,
        sg_all=gas_saturation,
        packed=packed,
        has_capillary_pressure=bool(capillary_effects_enabled and plan.has_capillary_pressure),
        rule=plan.rule_id,
        at_oil=plan.reads_at_oil_saturation,
        table_connate_water=plan.connate_water,
        kr_max=inputs["kr_max"],
        swc_input=inputs["irreducible_water_saturation"],
        sorw_input=inputs["residual_oil_saturation_water"],
        sorg_input=inputs["residual_oil_saturation_gas"],
        scaled=scaled,
        endpoints=endpoints if endpoints is not None else NO_ENDPOINTS,
        saturation_epsilon=c.SATURATION_EPSILON,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
        out=FusedOutputs(
            krw=fields[0],
            kro=fields[1],
            krg=fields[2],
            dkrw_dsw=fields[3],
            dkro_dsw=fields[4],
            dkrg_dsw=fields[5],
            dkrw_dso=fields[6],
            dkro_dso=fields[7],
            dkrg_dso=fields[8],
            dkrw_dsg=fields[9],
            dkro_dsg=fields[10],
            dkrg_dsg=fields[11],
            pcow=fields[12],
            pcgo=fields[13],
            pcgw=fields[14],
            dpcow_dsw=fields[15],
            dpcow_dso=fields[16],
            dpcgo_dso=fields[17],
            dpcgo_dsg=fields[18],
            dpcgw_dsg=fields[19],
        ),
    )
    if count >= PARALLEL_CELLS:
        bad = evaluate_chunks(n=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        bad = evaluate_chunk(start=0, stop=count, **arguments)  # type: ignore[arg-type]

    if bad:
        # Raise what the tables raise
        mask = slice(None) if cells is None else cells
        validate_saturation_range(
            water_saturation[mask], oil_saturation[mask], gas_saturation[mask]
        )
        raise ValidationError("Saturations must be between 0 and 1.")
    return True
