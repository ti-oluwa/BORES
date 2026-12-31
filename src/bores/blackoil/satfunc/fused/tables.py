"""
The tables backend: tabular tables read in one compiled pass over a region's cells.

A `ThreePhaseRelPermTable` of two plain `TwoPhaseRelPermTable`s with a built-in mixing rule,
`eclipse_rule` or none reads its four curves (water, oil-water oil, gas, gas-oil oil), mixes the
oil curves and writes the twelve relative permeability fields of the `SatFuncCache`. A plain
`ThreePhaseCapillaryPressureTable` reads its two curves and writes the eight capillary pressure
fields. The two are separate passes, so either is read without the other. The results equal those
of the tables' own `evaluate_with_derivatives` bit for bit, scaled by end-points or not.

A `TwoPhaseRelPermTable` or `TwoPhaseCapillaryPressureTable` that is the whole table of a region
(oil-water, gas-oil or gas-water) is read by its own backends further down, which read its curves
at the saturation of the table's axis and write only what the table produces. A gas-water table
whose cells have end-points of their own falls back: the scaled point reader (`fill_points`) has
no end-points for the gas-water curve ids.

Each curve is read for a chunk of cells at a time, from plain arrays, because reading the arrays
of a `NamedTuple` inside the cell loop is slow, and the curves are packed into one set of flat
arrays with offsets. Neither `fastmath` nor a different order of operations is used: both break
the bit equality with the tables.
"""

import typing

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.capillary_pressure.tables import (
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
)
from bores.blackoil.satfunc.fused.common import (
    CAPILLARY_PRESSURE_CURVES,
    CHUNK_SIZE,
    FIELD_COUNT,
    NO_ENDPOINTS,
    PARALLEL_CELLS,
    RELPERM_CURVES,
    RELPERM_FIELD_COUNT,
    FusedOutputs,
    FusedRequest,
    PackedCurves,
    are_readable,
    get_capillary_pressure_curve,
    get_fused_plan,
    get_gas_oil_rows,
    get_oil_water_rows,
    get_relperm_curve,
    get_system_rows,
    pack_curves,
    raise_range_error,
    read_packed_curve,
    read_region_curve,
)
from bores.blackoil.satfunc.relperm import mixing_rules
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.common import spread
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
)

__all__ = [
    "evaluate_capillary_pressure_table",
    "evaluate_relperm_table",
    "evaluate_two_phase_capillary_pressure_table",
    "evaluate_two_phase_relperm_table",
]

UNIT_EXPONENT = np.ones(1, dtype=np.float64)
"""The exponent of a rule that takes none."""

NO_RULE = 9
"""The rule id of a table with no mixing rule: the smaller oil curve, ties to the oil-water one."""


@attrs.frozen(slots=True)
class RelPermTablePlan:
    """What the relative permeability kernel needs from a region's tables, worked out once."""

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


@attrs.frozen(slots=True)
class CapillaryPressureTablePlan:
    """What the capillary pressure kernel needs from a region's table, worked out once."""

    packed: PackedCurves
    """The oil-water and the gas-oil curve."""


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
    exponent: Number,
) -> tuple[Number, tuple[Number, ...]]:
    """
    Mixes the two oil curves with a built-in rule, and returns the oil relative permeability and
    its seven partial derivatives.

    `eclipse_rule` has no branch of its own: it is Baker's formula with the oil curves read at the
    oil saturation instead of the water and gas ones, which the readers do before this is called
    (see `resolve_mixing_rule_id`), so it takes the Baker branch.

    :param rule: The rule id, `NO_RULE` for none. An id that is none of those would act as none.
    :param exponent: The exponent of `stone_I_rule`, 1 for the other rules.
    :returns: The oil relative permeability and the partials of the rule.
    """
    # `eclipse_rule` arrives here as this id too, with its oil curves read at the oil saturation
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
                exponent=exponent,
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
                exponent=exponent,
            ),
        )
    if rule == mixing_rules.MIN_RULE:
        return min(kro_w, kro_g), mixing_rules._min_derivatives(kro_w=kro_w, kro_g=kro_g)
    # No rule: a tie goes to the oil-water curve
    weight = 1.0 if kro_w <= kro_g else 0.0
    return min(kro_w, kro_g), (weight, 1.0 - weight, 0.0, 0.0, 0.0, 0.0, 0.0)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def evaluate_relperm_table_chunk(
    start: Integer,
    stop: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    rule: Integer,
    at_oil: Boolean,
    table_connate_water: Number,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    exponent_input: NumberArray[OneDimension],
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
    :param packed: The four relative permeability curves.
    :param rule: The compiled mixing rule.
    :param at_oil: Whether both oil curves are read at the oil saturation.
    :param table_connate_water: Connate water of a region read as its tables are.
    :param kr_max: What the Stone rules read, one value or one per position.
    :param swc_input: The same for connate water.
    :param sorw_input: The same for residual oil to water.
    :param sorg_input: The same for residual oil to gas.
    :param exponent_input: The same for the exponent of `stone_I_rule`.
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
            spread(array=endpoints.connate_water, first=start, out=connate)
        else:
            connate[:] = table_connate_water
        for k in range(n):
            above = max(buffers[2, k], connate[k])
            moves = 1.0 if buffers[2, k] > connate[k] else 0.0
            buffers[18, k] = above + buffers[4, k]
            buffers[19, k] = buffers[4, k] + above - connate[k]
            buffers[20, k] = moves

    for j in range(4):
        axis = buffers[(2, 18 if at_oil else 2, 4, 19 if at_oil else 4)[j]]
        read_packed_curve(
            index=j,
            packed=packed,
            curve_ids=RELPERM_CURVES,
            scaled=scaled,
            endpoints=endpoints,
            first=start,
            points=points,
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
            exponent=element_at(array=exponent_input, index=i),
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

    return bad


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_relperm_table_chunks(
    n: Integer,
    chunk: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    rule: Integer,
    at_oil: Boolean,
    table_connate_water: Number,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    exponent_input: NumberArray[OneDimension],
    scaled: Boolean,
    endpoints: CellEndpoints,
    saturation_epsilon: Number,
    minimum_mobile_pore_space: Number,
    out: FusedOutputs,
) -> Integer:
    """
    Runs `evaluate_relperm_table_chunk` over the region's chunks in parallel. Takes what it takes, and returns
    how many cells have a saturation out of range, all chunks together.
    """
    bad = 0
    for k in numba.prange((n + chunk - 1) // chunk):  # type: ignore
        bad += evaluate_relperm_table_chunk(
            start=k * chunk,
            stop=min((k + 1) * chunk, n),
            cells=cells,
            sw_all=sw_all,
            so_all=so_all,
            sg_all=sg_all,
            packed=packed,
            rule=rule,
            at_oil=at_oil,
            table_connate_water=table_connate_water,
            kr_max=kr_max,
            swc_input=swc_input,
            sorw_input=sorw_input,
            sorg_input=sorg_input,
            exponent_input=exponent_input,
            scaled=scaled,
            endpoints=endpoints,
            saturation_epsilon=saturation_epsilon,
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            out=out,
        )
    return bad


def resolve_mixing_rule_id(rule: typing.Any) -> tuple[Integer, Boolean] | None:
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


def can_fuse_relperm_table(tables: SatFuncTables) -> Boolean:
    """
    Tells whether a region's relative permeability table is read by the kernel.

    :param tables: The region's saturation function tables.
    :returns: `True` for a plain float64 table of two plain float64 tables, with a built-in rule or
        none.
    """
    relperm = tables.relative_permeability
    if type(relperm) is not ThreePhaseRelPermTable:
        return False
    oil_water, gas_oil = relperm.oil_water_table, relperm.gas_oil_table
    if not (type(oil_water) is type(gas_oil) is TwoPhaseRelPermTable):
        return False
    if any(np.dtype(t.dtype) != np.float64 for t in (relperm, oil_water, gas_oil)):
        return False
    return resolve_mixing_rule_id(relperm.mixing_rule) is not None


def can_fuse_capillary_pressure_table(tables: SatFuncTables) -> Boolean:
    """
    Tells whether a region's capillary pressure table is read by the kernel.

    :param tables: The region's saturation function tables.
    :returns: `True` for a plain float64 tabular capillary pressure table.
    """
    capillary_pressure = tables.capillary_pressure
    return type(capillary_pressure) is ThreePhaseCapillaryPressureTable and all(
        np.dtype(t.dtype) == np.float64
        for t in (
            capillary_pressure,
            capillary_pressure.oil_water_table,
            capillary_pressure.gas_oil_table,
        )
    )


def build_relperm_table_plan(tables: SatFuncTables, scaled: Boolean) -> RelPermTablePlan | None:
    """
    Works out what the kernel reads from a region's relative permeability table.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan, or `None` if the kernel does not read the table.
    """
    if not can_fuse_relperm_table(tables):
        return None
    relperm = typing.cast(ThreePhaseRelPermTable, tables.relative_permeability)
    oil_water, gas_oil = relperm.oil_water_table, relperm.gas_oil_table
    connate_water = float(relperm.get_connate_water_saturation())
    resolved = resolve_mixing_rule_id(relperm.mixing_rule)
    assert resolved is not None

    def pack(*, with_points: Boolean) -> PackedCurves:
        return pack_curves(
            get_system_rows(
                oil_water=oil_water,
                gas_oil=gas_oil,
                connate_water=connate_water,
                with_points=with_points,
            )
        )

    return RelPermTablePlan(
        plain=pack(with_points=False),
        scaled=pack(with_points=True) if scaled else None,
        rule_id=resolved[0],
        reads_at_oil_saturation=resolved[1],
        connate_water=connate_water,
        mixing_inputs={
            name: typing.cast("NumberArray[OneDimension]", np.array([value], dtype=np.float64))
            for name, value in relperm.get_mixing_inputs(None).items()
        },
    )


def build_capillary_pressure_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> CapillaryPressureTablePlan | None:
    """
    Works out what the kernel reads from a region's capillary pressure table.

    :param tables: The region's tables.
    :param scaled: Whether the cells are scaled, which the curves do not depend on.
    :returns: The plan, or `None` if the kernel does not read the table.
    """
    if not can_fuse_capillary_pressure_table(tables):
        return None
    capillary_pressure = typing.cast(ThreePhaseCapillaryPressureTable, tables.capillary_pressure)
    connate_water = capillary_pressure.get_connate_water_saturation()
    return CapillaryPressureTablePlan(
        packed=pack_curves((
            get_capillary_pressure_curve(
                table=capillary_pressure.oil_water_table,
                own_phase=FluidPhase.WATER,
                connate_water=connate_water,
            ),
            get_capillary_pressure_curve(
                table=capillary_pressure.gas_oil_table,
                own_phase=FluidPhase.GAS,
                connate_water=connate_water,
            ),
        ))
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def evaluate_capillary_pressure_table_chunk(
    start: Integer,
    stop: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    scaled: Boolean,
    endpoints: CellEndpoints,
    out: FusedOutputs,
) -> Integer:
    """
    Reads the capillary pressures of the cells `start` to `stop` of a region and writes them.

    :param start: Position in the region of the chunk's first cell.
    :param stop: Position after its last.
    :param cells: Grid cell of each position in the region, or empty when the region is every cell.
    :param sw_all: Water saturation of every grid cell.
    :param so_all: Oil saturation of every grid cell.
    :param sg_all: Gas saturation of every grid cell.
    :param packed: The oil-water and the gas-oil curve.
    :param scaled: Whether the curves are scaled to `endpoints`.
    :param endpoints: The region's end-points, indexed by position in the region.
    :param out: The cache fields.
    :returns: How many cells have a saturation outside `[0, 1]`, in which case nothing of the
        chunk is written.
    """
    n = stop - start
    every = cells.shape[0] == 0
    bad = 0
    buffers = np.empty((6, n))
    points = np.empty((6, n))
    at = np.empty(n, dtype=np.int64)
    for k in range(n):
        cell = start + k if every else cells[start + k]
        at[k] = cell
        w, o, g = sw_all[cell], so_all[cell], sg_all[cell]
        if w < 0 or w > 1 or o < 0 or o > 1 or g < 0 or g > 1:
            bad += 1
        buffers[0, k] = w
        buffers[1, k] = g
    if bad:
        return bad
    for j in range(2):
        read_packed_curve(
            index=j,
            packed=packed,
            curve_ids=CAPILLARY_PRESSURE_CURVES,
            scaled=scaled,
            endpoints=endpoints,
            first=start,
            points=points,
            saturation=buffers[j],
            value_out=buffers[2 + 2 * j],
            slope_out=buffers[3 + 2 * j],
        )
    for k in range(n):
        cell = at[k]
        out.pcow[cell] = buffers[2, k]
        out.dpcow_dsw[cell] = buffers[3, k]
        out.pcgo[cell] = buffers[4, k]
        out.dpcgo_dsg[cell] = buffers[5, k]
        out.dpcow_dso[cell] = 0.0
        out.dpcgo_dso[cell] = 0.0
        out.pcgw[cell] = 0.0
        out.dpcgw_dsg[cell] = 0.0
    return bad


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_capillary_pressure_table_chunks(
    n: Integer,
    chunk: Integer,
    cells: IntCellArray,
    sw_all: NumberArray[OneDimension],
    so_all: NumberArray[OneDimension],
    sg_all: NumberArray[OneDimension],
    packed: PackedCurves,
    scaled: Boolean,
    endpoints: CellEndpoints,
    out: FusedOutputs,
) -> Integer:
    """Runs `evaluate_capillary_pressure_table_chunk` over the region's chunks in parallel."""
    bad = 0
    for k in numba.prange((n + chunk - 1) // chunk):  # type: ignore
        bad += evaluate_capillary_pressure_table_chunk(
            start=k * chunk,
            stop=min((k + 1) * chunk, n),
            cells=cells,
            sw_all=sw_all,
            so_all=so_all,
            sg_all=sg_all,
            packed=packed,
            scaled=scaled,
            endpoints=endpoints,
            out=out,
        )
    return bad


def evaluate_relperm_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region's relative permeabilities into the cache fields, if the kernel reads its
    table.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    scaled = request.endpoints is not None
    plan = get_fused_plan(
        kind="relperm-table",
        tables=request.tables,
        scaled=scaled,
        build=build_relperm_table_plan,
    )
    if plan is None or not are_readable(request):
        return False
    packed = plan.scaled if scaled else plan.plain
    assert packed is not None

    relperm = typing.cast(ThreePhaseRelPermTable, request.tables.relative_permeability)
    inputs = plan.mixing_inputs
    if request.endpoints is not None:
        inputs = {
            name: np.atleast_1d(np.asarray(value, dtype=np.float64))
            for name, value in relperm.get_mixing_inputs(request.endpoints).items()
        }
    arguments = dict(
        cells=request.get_cells(),
        sw_all=request.water_saturation,
        so_all=request.oil_saturation,
        sg_all=request.gas_saturation,
        packed=packed,
        rule=plan.rule_id,
        at_oil=plan.reads_at_oil_saturation,
        table_connate_water=plan.connate_water,
        kr_max=inputs["kr_max"],
        swc_input=inputs["irreducible_water_saturation"],
        sorw_input=inputs["residual_oil_saturation_water"],
        sorg_input=inputs["residual_oil_saturation_gas"],
        exponent_input=inputs.get("stone_exponent", UNIT_EXPONENT),
        scaled=scaled,
        endpoints=request.endpoints if request.endpoints is not None else NO_ENDPOINTS,
        saturation_epsilon=c.SATURATION_EPSILON,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
        out=request.outputs,
    )
    count = request.count
    if count >= PARALLEL_CELLS:
        bad = evaluate_relperm_table_chunks(n=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        bad = evaluate_relperm_table_chunk(start=0, stop=count, **arguments)  # type: ignore[arg-type]
    if bad:
        raise_range_error(request)
    return True


def evaluate_capillary_pressure_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region's capillary pressures into the cache fields, if the kernel reads its table.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    if request.capillary_pressure_overrides is not None:
        return False
    scaled = request.endpoints is not None
    plan = get_fused_plan(
        kind="capillary-pressure-table",
        tables=request.tables,
        scaled=scaled,
        build=build_capillary_pressure_table_plan,
    )
    if plan is None or not are_readable(request):
        return False

    arguments = dict(
        cells=request.get_cells(),
        sw_all=request.water_saturation,
        so_all=request.oil_saturation,
        sg_all=request.gas_saturation,
        packed=plan.packed,
        scaled=scaled,
        endpoints=request.endpoints if request.endpoints is not None else NO_ENDPOINTS,
        out=request.outputs,
    )
    count = request.count
    if count >= PARALLEL_CELLS:
        bad = evaluate_capillary_pressure_table_chunks(n=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        bad = evaluate_capillary_pressure_table_chunk(start=0, stop=count, **arguments)  # type: ignore[arg-type]
    if bad:
        raise_range_error(request)
    return True


PHASE_ORDER = (FluidPhase.WATER, FluidPhase.OIL, FluidPhase.GAS)
"""The order of phases in the cache's relative permeability fields and of the saturations."""


@attrs.frozen
class TwoPhaseRelPermTablePlan:
    """What the backend needs from a region's two-phase table, worked out once."""

    plain: PackedCurves
    """The two curves of the table, to be read at its own axis saturation."""
    scaled: PackedCurves | None
    """The two curves with their end-points, for cells with their own end-points, if the system
    can be scaled here, else `None`."""
    phases: tuple[FluidPhase, FluidPhase]
    """The phases of the two curves, in the order they are packed."""
    axis: FluidPhase
    """The phase whose saturation the table's saturation axis stands for."""
    read_over: FluidPhase
    """The phase whose saturation a scaled system is read over."""
    curve_ids: tuple[int, int]
    """The curve ids of the two packed curves of a scaled system."""


def build_two_phase_relperm_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> TwoPhaseRelPermTablePlan | None:
    """
    Works out what the backend reads from a region's relative permeability table.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan, or `None` if the backend does not read the table.
    """
    table = tables.relative_permeability
    if type(table) is not TwoPhaseRelPermTable or np.dtype(table.dtype) != np.float64:
        return None
    wetting = typing.cast(FluidPhase, table.wetting_phase)
    non_wetting = typing.cast(FluidPhase, table.non_wetting_phase)
    present = {wetting, non_wetting}
    if len(present) != 2 or (FluidPhase.WATER not in present and FluidPhase.GAS not in present):
        return None
    axis = table.get_reference_axis_phase()
    phases = typing.cast(
        "tuple[FluidPhase, FluidPhase]", tuple(p for p in PHASE_ORDER if p in present)
    )
    plain = pack_curves(
        tuple(
            get_relperm_curve(
                table=table, phase=phase, own_phase=axis, complement=1.0, points=None
            )
            for phase in phases
        )
    )

    packed_scaled = None
    read_over = FluidPhase.WATER
    curve_ids = (scaling_common.WATER_RELPERM, scaling_common.OIL_WATER_RELPERM)
    if present == {FluidPhase.OIL, FluidPhase.WATER}:
        if scaled:
            packed_scaled = pack_curves(get_oil_water_rows(table=table, with_points=True))
    elif present == {FluidPhase.OIL, FluidPhase.GAS}:
        read_over = FluidPhase.GAS
        curve_ids = (scaling_common.OIL_GAS_RELPERM, scaling_common.GAS_RELPERM)
        if scaled:
            # Packed in the order of `phases`: oil, then gas
            gas_row, oil_row = get_gas_oil_rows(table=table, connate_water=0.0, with_points=True)
            packed_scaled = pack_curves((oil_row, gas_row))
    if scaled and packed_scaled is None:
        return None
    return TwoPhaseRelPermTablePlan(
        plain=plain,
        scaled=packed_scaled,
        phases=phases,
        axis=axis,
        read_over=read_over,
        curve_ids=curve_ids,
    )


def evaluate_two_phase_relperm_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region of a two-phase table into the cache fields, if the backend reads it.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    """
    scaled = request.endpoints is not None
    plan = get_fused_plan(
        kind="two-phase-relperm-table",
        tables=request.tables,
        scaled=scaled,
        build=build_two_phase_relperm_table_plan,
    )
    if plan is None or not are_readable(request):
        return False

    cells = request.cells
    saturations = {
        FluidPhase.WATER: request.water_saturation,
        FluidPhase.OIL: request.oil_saturation,
        FluidPhase.GAS: request.gas_saturation,
    }
    if cells is not None:
        saturations = {phase: array[cells] for phase, array in saturations.items()}
    if scaled:
        packed, curve_ids, endpoints = plan.scaled, plan.curve_ids, request.endpoints
        saturation = saturations[plan.read_over]
        sign = 1.0 if plan.axis == plan.read_over else -1.0
    else:
        packed, curve_ids, endpoints = plan.plain, (0, 0), None
        saturation = saturations[plan.axis]
        sign = 1.0
    assert packed is not None

    fields = request.fields
    for field in fields[:RELPERM_FIELD_COUNT]:
        if cells is None:
            field[:] = 0.0
        else:
            field[cells] = 0.0
    axis_position = PHASE_ORDER.index(plan.axis)
    for index, phase in enumerate(plan.phases):
        values, slopes = read_region_curve(
            index=index,
            packed=packed,
            curve_ids=curve_ids,
            endpoints=endpoints,
            saturation=typing.cast("NumberArray[OneDimension]", saturation),
        )
        position = PHASE_ORDER.index(phase)
        slot = 3 + 3 * axis_position + position
        for target, data in ((position, values), (slot, sign * slopes)):
            if cells is None:
                fields[target][:] = data
            else:
                fields[target][cells] = data
    return True


CAPILLARY_PRESSURE_FIELD_START = RELPERM_FIELD_COUNT
"""Where the capillary pressure fields start among the cache's fields."""

TWO_PHASE_PRESSURE_FIELDS = {"oil_water": 0, "gas_oil": 1, "gas_water": 2}
"""Where the pressure of each system is among the capillary pressure fields."""

TWO_PHASE_SLOPE_FIELDS = {
    ("oil_water", FluidPhase.WATER): 3,
    ("oil_water", FluidPhase.OIL): 4,
    ("gas_oil", FluidPhase.OIL): 5,
    ("gas_oil", FluidPhase.GAS): 6,
    ("gas_water", FluidPhase.GAS): 7,
}
"""Where the slope of each system against the saturation of each phase is among the capillary
pressure fields: `dpcow_dsw`, `dpcow_dso`, `dpcgo_dso`, `dpcgo_dsg` and `dpcgw_dsg`."""


@attrs.frozen
class TwoPhaseCapillaryPressureTablePlan:
    """What the backend needs from a region's two-phase capillary pressure table."""

    packed: PackedCurves
    """The table's curve, to be read at its own axis saturation, or scaled to end-points."""
    system: str
    """Which pressure the table gives: `oil_water`, `gas_oil` or `gas_water`."""
    axis: FluidPhase
    """The phase whose saturation the table's saturation axis stands for."""
    read_over: FluidPhase
    """The phase whose saturation a scaled table is read over."""
    curve_id: Integer
    """The curve id of a scaled table."""
    scalable: Boolean
    """Whether cells with end-points of their own are read here."""


def build_two_phase_capillary_pressure_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> TwoPhaseCapillaryPressureTablePlan | None:
    """
    Works out what the backend reads from a region's capillary pressure table.

    :param tables: The region's tables.
    :param scaled: Whether the cells have end-points of their own.
    :returns: The plan, or `None` if the backend does not read the table.
    """
    table = tables.capillary_pressure
    if type(table) is not TwoPhaseCapillaryPressureTable or np.dtype(table.dtype) != np.float64:
        return None
    present = {
        typing.cast(FluidPhase, table.wetting_phase),
        typing.cast(FluidPhase, table.non_wetting_phase),
    }
    axis = table.get_reference_axis_phase()
    if present == {FluidPhase.WATER, FluidPhase.OIL}:
        system, read_over = "oil_water", FluidPhase.WATER
        curve_id = scaling_common.OIL_WATER_PC
    elif present == {FluidPhase.OIL, FluidPhase.GAS}:
        system, read_over = "gas_oil", FluidPhase.GAS
        curve_id = scaling_common.GAS_OIL_PC
    elif present == {FluidPhase.WATER, FluidPhase.GAS} and (
        table.wetting_phase == FluidPhase.WATER
    ):
        system, read_over = "gas_water", FluidPhase.WATER
        curve_id = scaling_common.GAS_WATER_PC
    else:
        return None
    scalable = system != "gas_water"
    if scaled and not scalable:
        return None
    # Without end-points the curve is read at the saturation of the table's own axis. With them,
    # it is read over the saturation of the system, as the table does.
    packed = pack_curves((
        get_capillary_pressure_curve(
            table=table, own_phase=read_over if scaled else axis, connate_water=0.0
        ),
    ))
    return TwoPhaseCapillaryPressureTablePlan(
        packed=packed,
        system=system,
        axis=axis,
        read_over=read_over,
        curve_id=curve_id,
        scalable=scalable,
    )


def evaluate_two_phase_capillary_pressure_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region of a two-phase capillary pressure table into the cache fields, if the
    backend reads it.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    """
    if request.capillary_pressure_overrides is not None:
        return False
    scaled = request.endpoints is not None
    plan = get_fused_plan(
        kind="two-phase-capillary-pressure-table",
        tables=request.tables,
        scaled=scaled,
        build=build_two_phase_capillary_pressure_table_plan,
    )
    if plan is None or not are_readable(request):
        return False

    cells = request.cells
    saturations = {
        FluidPhase.WATER: request.water_saturation,
        FluidPhase.OIL: request.oil_saturation,
        FluidPhase.GAS: request.gas_saturation,
    }
    if cells is not None:
        saturations = {phase: array[cells] for phase, array in saturations.items()}
    if scaled:
        saturation = saturations[plan.read_over]
        endpoints = request.endpoints
        slope_phase = plan.axis
        sign = 1.0 if plan.axis == plan.read_over else -1.0
    else:
        saturation = saturations[plan.axis]
        endpoints = None
        slope_phase = plan.axis
        sign = 1.0
    if plan.system == "gas_water":
        # With no oil, `Sw = 1 - Sg`: a slope along the water axis is minus the one along gas
        slope_phase = FluidPhase.GAS
        sign = 1.0 if plan.axis == FluidPhase.GAS else -1.0
    values, slopes = read_region_curve(
        index=0,
        packed=plan.packed,
        curve_ids=(plan.curve_id,),
        endpoints=endpoints,
        saturation=typing.cast("NumberArray[OneDimension]", saturation),
    )

    fields = request.fields[CAPILLARY_PRESSURE_FIELD_START:FIELD_COUNT]
    for field in fields:
        if cells is None:
            field[:] = 0.0
        else:
            field[cells] = 0.0
    targets = (
        (TWO_PHASE_PRESSURE_FIELDS[plan.system], values),
        (TWO_PHASE_SLOPE_FIELDS[plan.system, slope_phase], sign * slopes),
    )
    for position, data in targets:
        if cells is None:
            fields[position][:] = data
        else:
            fields[position][cells] = data
    return True
