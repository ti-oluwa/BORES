"""
Carlson hysteresis, read in one compiled pass over a region's cells.

A Carlson table reads the drainage curves, its wetting
phases on their imbibition curves when `wetting_phase_uses_imbibition` is set, and for a
non-wetting phase (gas, and oil over water in a water-wet system) its imbibition curve at the
saturation translated by the cell's reversal, which is a step in the cell's history. Packed, that
is six curves: the four of a tabular region, and the imbibition oil-in-water and gas ones that
scan. How far a cell is translated depends on its reversal and its end-points alone, so it comes
from the table's own cache (`CarlsonRelPermTable.get_translation`) and a chunk only moves the
saturation by it. The result equals the table's `evaluate_with_derivatives` bit for bit, scaled
by end-points or not.

Capillary pressure is read by the capillary pressure backends, whatever the relative permeability table is.
"""

import typing

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.fused.common import (
    CHUNK_SIZE,
    NO_ENDPOINTS,
    PARALLEL_CELLS,
    FusedOutputs,
    FusedRequest,
    PackedCurves,
    are_contiguous_float64,
    are_readable,
    get_fused_plan,
    get_system_rows,
    pack_curves,
    read_packed_curve,
)
from bores.blackoil.satfunc.fused.hysteresis.common import (
    NO_VALUES,
    get_backing_systems,
    mix_cell_relperms,
)
from bores.blackoil.satfunc.relperm.hysteresis.carlson import (
    CarlsonRelPermTable,
    translate_cell,
    translate_scanning_saturation,
)
from bores.blackoil.satfunc.relperm.mixing_rules import (
    BAKER_LINEAR_RULE,
    ECLIPSE_RULE,
    get_builtin_rule_id,
)
from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.blackoil.satfunc.utils import element_at
from bores.constants import c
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

__all__ = ["evaluate_carlson_relperm_table"]

HYSTERESIS_CURVES = (
    scaling_common.WATER_RELPERM,
    scaling_common.OIL_WATER_RELPERM,
    scaling_common.GAS_RELPERM,
    scaling_common.OIL_GAS_RELPERM,
    scaling_common.OIL_WATER_RELPERM,
    scaling_common.GAS_RELPERM,
)
"""The six packed curves: the four of a tabular region, then oil and gas on imbibition."""


@attrs.frozen(slots=True)
class CarlsonRelPermTablePlan:
    """What the kernel needs from a region's Carlson table, worked out once."""

    plain: PackedCurves
    """The six curves read as the tables are."""

    scaled: PackedCurves | None
    """The six curves read with each cell's end-points, or `None` for a region not scaled."""

    rule_id: Integer
    """The compiled mixing rule."""

    reads_at_oil_saturation: Boolean
    """Whether the oil curves are read at the oil saturation, as `eclipse_rule` does."""

    water_uses_imbibition: Boolean
    """Whether water, the wetting phase of the oil-water system, follows its imbibition curve."""

    oil_uses_imbibition: Boolean
    """Whether oil of the gas-oil system follows its imbibition curve."""

    oil_can_scan: Boolean
    """Whether oil over water has an imbibition curve to scan on: water-wet, with a table."""

    gas_can_scan: Boolean
    """Whether gas has an imbibition curve to scan on: non-wetting, with a table."""


@numba.njit(cache=True, inline="always", error_model="numpy", boundscheck=False)
def read_scanning_curve(
    index: Integer,
    packed: PackedCurves,
    scaled: Boolean,
    endpoints: CellEndpoints,
    first: Integer,
    points: NumberArray[TwoDimensions],
    saturation: NumberArray[OneDimension],
    value_out: NumberArray[OneDimension],
    slope_out: NumberArray[OneDimension],
) -> None:
    """Reads one of the six curves over a chunk, as `read_packed_curve` does for these curves."""
    read_packed_curve(
        index=index,
        packed=packed,
        curve_ids=HYSTERESIS_CURVES,
        scaled=scaled,
        endpoints=endpoints,
        first=first,
        points=points,
        saturation=saturation,
        value_out=value_out,
        slope_out=slope_out,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def evaluate_carlson_chunk(
    start: Integer,
    stop: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    rule: Integer,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    scaled: Boolean,
    drainage: CellEndpoints,
    imbibition: CellEndpoints,
    water_uses_imbibition: Boolean,
    oil_uses_imbibition: Boolean,
    scan_oil: Boolean,
    scan_gas: Boolean,
    minimum_water: NumberArray[OneDimension],
    gas_reversal: NumberArray[OneDimension],
    oil_axis: NumberArray[OneDimension],
    oil_shift: NumberArray[OneDimension],
    oil_scale: NumberArray[OneDimension],
    gas_axis: NumberArray[OneDimension],
    gas_shift: NumberArray[OneDimension],
    gas_scale: NumberArray[OneDimension],
    saturation_epsilon: Number,
    minimum_mobile_pore_space: Number,
    at_oil: Boolean,
    out: FusedOutputs,
) -> None:
    """
    Evaluates the cells `start` to `stop` of a region and writes their cache fields.

    :param start: Position in the region of the chunk's first cell.
    :param stop: Position after its last.
    :param cells: Grid cell of each position in the region, or empty when the region is every cell.
    :param sw_all: Water saturation of every grid cell.
    :param so_all: Oil saturation of every grid cell.
    :param sg_all: Gas saturation of every grid cell.
    :param packed: The eight curves.
    :param rule: The compiled mixing rule.
    :param kr_max: What the Stone rules read, one value or one per position.
    :param swc_input: The same for connate water.
    :param sorw_input: The same for residual oil to water.
    :param sorg_input: The same for residual oil to gas.
    :param scaled: Whether the curves are scaled to the end-points.
    :param drainage: The region's drainage end-points, indexed by position in the region.
    :param imbibition: Its imbibition end-points.
    :param water_uses_imbibition: Whether water reads its imbibition curve.
    :param oil_uses_imbibition: Whether oil of the gas-oil system reads its imbibition curve.
    :param scan_oil: Whether oil over water scans.
    :param scan_gas: Whether gas scans.
    :param minimum_water: Minimum water saturation of every grid cell, where oil peaked.
    :param gas_reversal: Gas saturation at the reversal of every grid cell.
    :param oil_axis: Oil saturations the translation is tabulated at, for a region not scaled.
    :param oil_shift: The oil translation there, or each position's translation when scaled.
    :param oil_scale: The oil vertical factor there, or each position's when scaled.
    :param gas_axis: As `oil_axis` for gas.
    :param gas_shift: As `oil_shift` for gas.
    :param gas_scale: As `oil_scale` for gas.
    :param saturation_epsilon: Tolerance for a saturation sum to count as 1.
    :param minimum_mobile_pore_space: Passed to the mixing rule.
    :param at_oil: Whether both oil curves are read at the oil saturation, as `eclipse_rule`
        does: the oil-water one at `Sw + Sg` and the gas-oil one at `Sg + Sw - swc`, with `Sw`
        held at connate `swc` where it is below.
    :param out: The cache fields.
    """
    n = stop - start
    every = cells.shape[0] == 0
    buffers = np.empty((24, n))
    points = np.empty((6, n))
    at = np.empty(n, dtype=np.int64)
    for k in range(n):
        cell = start + k if every else cells[start + k]
        at[k] = cell
        w, o, g = sw_all[cell], so_all[cell], sg_all[cell]
        buffers[0, k] = w
        buffers[1, k] = g
        total = w + o + g
        if abs(total - 1.0) > saturation_epsilon and total > 0.0:
            w = w / total
            o = o / total
            g = g / total
        buffers[2, k] = w
        buffers[3, k] = o
        buffers[4, k] = g
        if scan_oil:
            buffers[18, k] = minimum_water[cell]
        if scan_gas:
            buffers[19, k] = gas_reversal[cell]
        if at_oil:
            connate = element_at(array=swc_input, index=start + k)
            above = max(w, connate)
            buffers[14, k] = above + g
            buffers[15, k] = g + above - connate
            buffers[16, k] = 1.0 if w > connate else 0.0

    # The saturations the two oil curves are read at
    oil_water = buffers[14] if at_oil else buffers[2]
    gas_oil = buffers[15] if at_oil else buffers[4]

    # The drainage curves, and the wetting phases on their imbibition curves when they use them
    read_scanning_curve(
        index=0,
        packed=packed,
        scaled=scaled,
        endpoints=imbibition if water_uses_imbibition else drainage,
        first=start,
        points=points,
        saturation=buffers[2],
        value_out=buffers[6],
        slope_out=buffers[7],
    )
    read_scanning_curve(
        index=1,
        packed=packed,
        scaled=scaled,
        endpoints=drainage,
        first=start,
        points=points,
        saturation=oil_water,
        value_out=buffers[8],
        slope_out=buffers[9],
    )
    read_scanning_curve(
        index=2,
        packed=packed,
        scaled=scaled,
        endpoints=drainage,
        first=start,
        points=points,
        saturation=buffers[4],
        value_out=buffers[10],
        slope_out=buffers[11],
    )
    read_scanning_curve(
        index=3,
        packed=packed,
        scaled=scaled,
        endpoints=imbibition if oil_uses_imbibition else drainage,
        first=start,
        points=points,
        saturation=gas_oil,
        value_out=buffers[12],
        slope_out=buffers[13],
    )
    # Oil over water scans on the translated water saturation, gas on the translated gas
    # saturation, and each is a step in its history
    for side in range(2):
        if not (scan_oil if side == 0 else scan_gas):
            continue
        # The history is the phase's own, and the curve may be read elsewhere
        saturation = buffers[2] if side == 0 else buffers[4]
        argument = oil_water if side == 0 else buffers[4]
        reversal = buffers[18] if side == 0 else buffers[19]
        translated = buffers[20]
        factor = buffers[21]
        if scaled:
            shift = oil_shift if side == 0 else gas_shift
            vertical = oil_scale if side == 0 else gas_scale
            for k in range(n):
                translated[k] = translate_cell(
                    saturation=argument[k], shift=shift[start + k], reflect=side == 0
                )
                factor[k] = vertical[start + k]
        elif side == 0:
            translate_scanning_saturation(
                size=n,
                saturation=argument,
                reversal_saturation=reversal,
                shift_axis=oil_axis,
                shift=oil_shift,
                vertical_scale=oil_scale,
                reflect=True,
                out_saturation=translated,
                out_vertical_scale=factor,
            )
        else:
            translate_scanning_saturation(
                size=n,
                saturation=saturation,
                reversal_saturation=reversal,
                shift_axis=gas_axis,
                shift=gas_shift,
                vertical_scale=gas_scale,
                reflect=False,
                out_saturation=translated,
                out_vertical_scale=factor,
            )

        read_scanning_curve(
            index=4 + side,
            packed=packed,
            scaled=scaled,
            endpoints=imbibition,
            first=start,
            points=points,
            saturation=translated,
            value_out=buffers[22],
            slope_out=buffers[23],
        )
        values = buffers[8] if side == 0 else buffers[10]
        slopes = buffers[9] if side == 0 else buffers[11]
        for k in range(n):
            on = saturation[k] > reversal[k] if side == 0 else saturation[k] < reversal[k]
            weight = 1.0 if on else 0.0
            drainage_value = values[k]
            drainage_slope = slopes[k]
            scanning_value = buffers[22, k] * factor[k]
            scanning_slope = buffers[23, k] * factor[k]
            values[k] = drainage_value + (scanning_value - drainage_value) * weight
            slopes[k] = (
                drainage_slope
                + (scanning_slope - drainage_slope) * weight
                + (scanning_value - drainage_value) * 0.0
            )

    for k in range(n):
        i = start + k
        cell = at[k]
        krw, dkrw = buffers[6, k], buffers[7, k]
        kro_water, dkro_water = buffers[8, k], buffers[9, k]
        krg, dkrg = buffers[10, k], buffers[11, k]
        kro_gas, dkro_gas = buffers[12, k], buffers[13, k]
        cell_kr_max = element_at(array=kr_max, index=i)
        cell_swc = element_at(array=swc_input, index=i)
        cell_sorw = element_at(array=sorw_input, index=i)
        cell_sorg = element_at(array=sorg_input, index=i)
        moves = buffers[16, k] if at_oil else 1.0
        mix_cell_relperms(
            out=out,
            cell=cell,
            rule=rule,
            krw=krw,
            dkrw=dkrw,
            kro_water=kro_water,
            dkro_water=dkro_water,
            kro_gas=kro_gas,
            dkro_gas=dkro_gas,
            krg=krg,
            dkrg=dkrg,
            kr_max=cell_kr_max,
            swc=cell_swc,
            sorw=cell_sorw,
            sorg=cell_sorg,
            sw=buffers[2, k],
            so=buffers[3, k],
            sg=buffers[4, k],
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            at_oil=at_oil,
            moves=moves,
        )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_carlson_chunks(
    n: Integer,
    chunk: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    rule: Integer,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    scaled: Boolean,
    drainage: CellEndpoints,
    imbibition: CellEndpoints,
    water_uses_imbibition: Boolean,
    oil_uses_imbibition: Boolean,
    scan_oil: Boolean,
    scan_gas: Boolean,
    minimum_water: NumberArray[OneDimension],
    gas_reversal: NumberArray[OneDimension],
    oil_axis: NumberArray[OneDimension],
    oil_shift: NumberArray[OneDimension],
    oil_scale: NumberArray[OneDimension],
    gas_axis: NumberArray[OneDimension],
    gas_shift: NumberArray[OneDimension],
    gas_scale: NumberArray[OneDimension],
    saturation_epsilon: Number,
    minimum_mobile_pore_space: Number,
    at_oil: Boolean,
    out: FusedOutputs,
) -> None:
    """Runs `evaluate_carlson_chunk` over the region's chunks in parallel."""
    for k in numba.prange((n + chunk - 1) // chunk):  # type: ignore
        evaluate_carlson_chunk(
            start=k * chunk,
            stop=min((k + 1) * chunk, n),
            cells=cells,
            sw_all=sw_all,
            so_all=so_all,
            sg_all=sg_all,
            packed=packed,
            rule=rule,
            kr_max=kr_max,
            swc_input=swc_input,
            sorw_input=sorw_input,
            sorg_input=sorg_input,
            scaled=scaled,
            drainage=drainage,
            imbibition=imbibition,
            water_uses_imbibition=water_uses_imbibition,
            oil_uses_imbibition=oil_uses_imbibition,
            scan_oil=scan_oil,
            scan_gas=scan_gas,
            minimum_water=minimum_water,
            gas_reversal=gas_reversal,
            oil_axis=oil_axis,
            oil_shift=oil_shift,
            oil_scale=oil_scale,
            gas_axis=gas_axis,
            gas_shift=gas_shift,
            gas_scale=gas_scale,
            saturation_epsilon=saturation_epsilon,
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            at_oil=at_oil,
            out=out,
        )


def build_carlson_relperm_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> CarlsonRelPermTablePlan | None:
    """
    Works out what the kernel reads from a region's Carlson table.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan, or `None` if the kernel does not read the table: it is not a tabulated
        Carlson table, its rule is not a built-in or a backing table is not
        a plain float64 one.
    """
    relperm = tables.relative_permeability
    if type(relperm) is not CarlsonRelPermTable or not relperm.has_tabular_curves():
        return None
    rule_id = get_builtin_rule_id(relperm.mixing_rule)
    if rule_id is None:
        return None
    # `eclipse_rule` is Baker's formula with the oil curves read elsewhere
    at_oil = rule_id == ECLIPSE_RULE
    if at_oil:
        rule_id = BAKER_LINEAR_RULE
    backing = (
        relperm.oil_water_drainage_table,
        relperm.gas_oil_drainage_table,
        relperm.oil_water_imbibition_table,
        relperm.gas_oil_imbibition_table,
    )
    if any(table is not None and get_backing_systems(table) is None for table in backing):
        return None

    connate_water = float(relperm.get_connate_water_saturation())
    drainage_water = get_backing_systems(relperm.oil_water_drainage_table)
    drainage_gas = get_backing_systems(relperm.gas_oil_drainage_table)
    assert drainage_water is not None and drainage_gas is not None
    water_table, gas_table = relperm.oil_water_imbibition_table, relperm.gas_oil_imbibition_table
    imbibition_water = None if water_table is None else get_backing_systems(water_table)
    imbibition_gas = None if gas_table is None else get_backing_systems(gas_table)

    oil_is_non_wetting = relperm.get_oil_water_wetting_phase() == FluidPhase.WATER
    gas_is_non_wetting = relperm.get_gas_oil_wetting_phase() != FluidPhase.GAS
    # Water and oil follow their imbibition curves only where their systems have one
    water_uses_imbibition = bool(
        relperm.wetting_phase_uses_imbibition
        and imbibition_water is not None
        and oil_is_non_wetting
    )
    oil_uses_imbibition = bool(
        relperm.wetting_phase_uses_imbibition and imbibition_gas is not None and gas_is_non_wetting
    )

    def pack(*, with_points: Boolean) -> PackedCurves:
        drainage_rows = get_system_rows(
            oil_water=drainage_water[0],
            gas_oil=drainage_gas[1],
            connate_water=connate_water,
            with_points=with_points,
        )
        water_system = imbibition_water or drainage_water
        gas_system = imbibition_gas or drainage_gas
        water_rows = get_system_rows(
            oil_water=water_system[0],
            gas_oil=drainage_gas[1],
            connate_water=connate_water,
            with_points=with_points,
        )
        gas_rows = get_system_rows(
            oil_water=drainage_water[0],
            gas_oil=gas_system[1],
            connate_water=connate_water,
            with_points=with_points,
        )
        return pack_curves((
            water_rows[0] if water_uses_imbibition else drainage_rows[0],
            drainage_rows[1],
            drainage_rows[2],
            gas_rows[3] if oil_uses_imbibition else drainage_rows[3],
            water_rows[1],
            gas_rows[2],
        ))

    return CarlsonRelPermTablePlan(
        plain=pack(with_points=False),
        scaled=pack(with_points=True) if scaled else None,
        rule_id=rule_id,
        reads_at_oil_saturation=at_oil,
        water_uses_imbibition=water_uses_imbibition,
        oil_uses_imbibition=oil_uses_imbibition,
        oil_can_scan=imbibition_water is not None and oil_is_non_wetting,
        gas_can_scan=imbibition_gas is not None and gas_is_non_wetting,
    )


def evaluate_carlson_relperm_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region's relative permeabilities into the cache fields in one compiled pass, if
    the kernel reads its table.

    The saturation history comes from `request.history`: `max_water_saturation`,
    `min_water_saturation`, `water_imbibition_flag`, `max_gas_saturation`, `gas_imbibition_flag`
    and `gas_reversal_saturation`, each `None` when not tracked, in which case the phase it
    belongs to is not scanned, as the table does.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    """
    scaled = request.scaled
    plan = get_fused_plan(
        kind="hysteresis-relperm",
        tables=request.tables,
        scaled=scaled,
        build=build_carlson_relperm_table_plan,
    )
    if plan is None or not are_readable(request):
        return False

    relperm = typing.cast(CarlsonRelPermTable, request.tables.relative_permeability)
    cells = request.cells
    count = request.count
    history = request.history
    max_water = history.get("max_water_saturation")
    water_flag = history.get("water_imbibition_flag")
    minimum_water = history.get("min_water_saturation")
    max_gas = history.get("max_gas_saturation")
    gas_flag = history.get("gas_imbibition_flag")
    gas_peak = history.get("gas_reversal_saturation")
    if gas_peak is None:
        gas_peak = max_gas
    scan_oil = bool(
        plan.oil_can_scan
        and max_water is not None
        and water_flag is not None
        and minimum_water is not None
    )
    scan_gas = bool(plan.gas_can_scan and max_gas is not None and gas_flag is not None)
    if not all(
        array is None or are_contiguous_float64(array)
        for array in (minimum_water if scan_oil else None, gas_peak if scan_gas else None)
    ):
        return False

    drainage = imbibition = NO_ENDPOINTS
    frame = None
    oil_shift = oil_scale = gas_shift = gas_scale = NO_VALUES
    if scaled:
        frame = relperm.resolve_frame(
            size=count,
            endpoints=request.endpoints,
            imbibition_endpoints=request.imbibition_endpoints,
            axis_buffers=request.axis_buffers,
        )
        assert frame is not None
        drainage, imbibition = frame.drainage, frame.imbibition
        for use, gas, peak in ((scan_oil, False, minimum_water), (scan_gas, True, gas_peak)):
            if not use:
                continue
            assert peak is not None
            reversal = typing.cast(
                "NumberArray[OneDimension]", peak if cells is None else peak[cells]
            )
            shift, factor = relperm.get_translation(
                frame=frame, size=count, reversal_saturation=reversal, gas=gas
            )
            if gas:
                gas_shift, gas_scale = shift, factor
            else:
                oil_shift, oil_scale = shift, factor
    else:
        oil_shift, oil_scale = relperm.oil_shift, relperm.oil_scale
        gas_shift, gas_scale = relperm.gas_shift, relperm.gas_scale

    kr_max, connate, residual_water, residual_gas = (
        np.atleast_1d(np.asarray(value, dtype=np.float64))
        for value in relperm.get_mixing_endpoints(frame)
    )
    packed = plan.scaled if scaled else plan.plain
    assert packed is not None
    arguments = dict(
        cells=request.get_cells(),
        sw_all=request.water_saturation,
        so_all=request.oil_saturation,
        sg_all=request.gas_saturation,
        packed=packed,
        rule=plan.rule_id,
        kr_max=kr_max,
        swc_input=connate,
        sorw_input=residual_water,
        sorg_input=residual_gas,
        scaled=scaled,
        drainage=drainage,
        imbibition=imbibition,
        water_uses_imbibition=plan.water_uses_imbibition,
        oil_uses_imbibition=plan.oil_uses_imbibition,
        scan_oil=scan_oil,
        scan_gas=scan_gas,
        minimum_water=minimum_water if scan_oil else NO_VALUES,
        gas_reversal=gas_peak if scan_gas else NO_VALUES,
        oil_axis=relperm.oil_shift_axis,
        oil_shift=oil_shift,
        oil_scale=oil_scale,
        gas_axis=relperm.gas_shift_axis,
        gas_shift=gas_shift,
        gas_scale=gas_scale,
        saturation_epsilon=c.SATURATION_EPSILON,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
        at_oil=plan.reads_at_oil_saturation,
        out=request.outputs,
    )
    if count >= PARALLEL_CELLS:
        evaluate_carlson_chunks(n=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        evaluate_carlson_chunk(start=0, stop=count, **arguments)  # type: ignore[arg-type]
    return True
