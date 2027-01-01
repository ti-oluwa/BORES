"""
What the hysteresis backends share: the mixing of the four curves into the cache fields, the
history a region carries and the check of the tables behind a hysteresis table.
"""

import typing

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.fused.common import (
    FusedOutputs,
    FusedRequest,
    PackedCurves,
    get_system_rows,
    pack_curves,
    raise_range_error,
)
from bores.blackoil.satfunc.relperm.hysteresis import (
    BlendedKilloughRelPermTable,
    CarlsonRelPermTable,
    KilloughRelPermTable,
)
from bores.blackoil.satfunc.relperm.hysteresis.common import (
    normalise_saturations,
    normalise_saturations_parallel,
    saturations_need_normalising,
)
from bores.blackoil.satfunc.relperm.mixing_rules import ECLIPSE_RULE, get_builtin_rule_id
from bores.blackoil.satfunc.relperm.models.common import rule_derivatives, rule_value
from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.blackoil.satfunc.utils import PARALLEL_SIZE_THRESHOLD
from bores.constants import c
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
)

__all__ = [
    "DRAINAGE_GAS",
    "DRAINAGE_GAS_OIL",
    "DRAINAGE_OIL_WATER",
    "DRAINAGE_WATER",
    "IMBIBITION_GAS",
    "IMBIBITION_GAS_OIL",
    "IMBIBITION_OIL_WATER",
    "IMBIBITION_WATER",
    "NO_VALUES",
    "SCANNING_CURVES",
    "ScanningRelPermTablePlan",
    "build_scanning_relperm_table_plan",
    "get_backing_systems",
    "get_region_flags",
    "get_region_history",
    "get_region_saturations",
    "mix_cell_relperms",
]

NO_VALUES = np.zeros(1)
"""Stands for a history array that is not read."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def mix_cell_relperms(
    out: FusedOutputs,
    cell: Integer,
    rule: Integer,
    krw: Number,
    dkrw: Number,
    kro_water: Number,
    dkro_water: Number,
    kro_gas: Number,
    dkro_gas: Number,
    krg: Number,
    dkrg: Number,
    kr_max: Number,
    swc: Number,
    sorw: Number,
    sorg: Number,
    sw: Number,
    so: Number,
    sg: Number,
    minimum_mobile_pore_space: Number,
    at_oil: Boolean,
    moves: Number,
) -> None:
    """
    Mixes one cell's four curves with the mixing rule and writes its nine relative permeability
    fields. The slopes are those of the curves with respect to their own saturation.

    :param out: The cache fields.
    :param cell: The grid cell written.
    :param rule: The compiled mixing rule.
    :param krw: Water relative permeability, and `dkrw` its slope.
    :param kro_water: Oil relative permeability in the oil-water system, and `dkro_water` its slope.
    :param kro_gas: Oil relative permeability in the gas-oil system, and `dkro_gas` its slope.
    :param krg: Gas relative permeability, and `dkrg` its slope.
    :param kr_max: What the Stone rules read.
    :param swc: The same for connate water.
    :param sorw: The same for residual oil to water.
    :param sorg: The same for residual oil to gas.
    :param sw: The cell's normalised water saturation.
    :param so: Its normalised oil saturation.
    :param sg: Its normalised gas saturation.
    :param minimum_mobile_pore_space: Passed to the mixing rule.
    :param at_oil: Whether both oil curves were read at the oil saturation, so that their slopes
        are with respect to that argument.
    :param moves: Then, `1.0` where the argument moves with `Sw` and `0.0` where it does not.
    """
    out.krw[cell] = krw
    out.krg[cell] = krg
    out.kro[cell] = rule_value(
        rule_id=rule,
        kro_w=kro_water,
        kro_g=kro_gas,
        krw=krw,
        krg=krg,
        kr_max=kr_max,
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        irreducible_water_saturation=swc,
        residual_oil_saturation_water=sorw,
        residual_oil_saturation_gas=sorg,
        minimum_mobile_pore_space=minimum_mobile_pore_space,
    )
    d = rule_derivatives(
        rule_id=rule,
        kro_w=kro_water,
        kro_g=kro_gas,
        krw=krw,
        krg=krg,
        kr_max=kr_max,
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        irreducible_water_saturation=swc,
        residual_oil_saturation_water=sorw,
        residual_oil_saturation_gas=sorg,
        minimum_mobile_pore_space=minimum_mobile_pore_space,
    )
    out.dkrw_dsw[cell] = dkrw
    out.dkrg_dsg[cell] = dkrg
    out.dkrw_dso[cell] = 0.0
    out.dkrw_dsg[cell] = 0.0
    out.dkrg_dsw[cell] = 0.0
    out.dkrg_dso[cell] = 0.0
    out.dkro_dso[cell] = d[5]
    if at_oil:
        slope = d[0] * dkro_water + d[1] * dkro_gas
        out.dkro_dsw[cell] = slope * moves + d[2] * dkrw + d[4]
        out.dkro_dsg[cell] = slope + d[3] * dkrg + d[6]
    else:
        out.dkro_dsw[cell] = d[0] * dkro_water + d[2] * dkrw + d[4]
        out.dkro_dsg[cell] = d[1] * dkro_gas + d[3] * dkrg + d[6]


def get_backing_systems(
    table: typing.Any,
) -> tuple[TwoPhaseRelPermTable, TwoPhaseRelPermTable] | None:
    """
    Reads the oil-water and the gas-oil table out of a backing table.

    :param table: A two-phase table, or a three-phase table of two.
    :returns: Its oil-water and gas-oil tables, or `None` if they are not plain float64 tables.
    """
    oil_water = getattr(table, "oil_water_table", table)
    gas_oil = getattr(table, "gas_oil_table", table)
    for system in (oil_water, gas_oil):
        if type(system) is not TwoPhaseRelPermTable or np.dtype(system.dtype) != np.float64:
            return None
    return oil_water, gas_oil


def get_region_history(request: FusedRequest, name: str) -> CellArray | None:
    """
    Returns one of a region's saturation history arrays for the cells of the region.

    :param request: The region.
    :param name: The history keyword, such as `min_water_saturation`.
    :returns: The array of the region's cells, or `None` when the history is not tracked.
    """
    array = typing.cast("CellArray | None", request.history.get(name))
    if array is None or request.cells is None:
        return array
    return typing.cast("CellArray", array[request.cells])


def get_region_flags(request: FusedRequest, name: str) -> BooleanCellArray | None:
    """
    Returns one of a region's imbibition flag arrays for the cells of the region.

    :param request: The region.
    :param name: The history keyword, such as `water_imbibition_flag`.
    :returns: The flags of the region's cells, or `None` when the history is not tracked.
    """
    flags = typing.cast("BooleanCellArray | None", request.history.get(name))
    if flags is None or request.cells is None:
        return flags
    return typing.cast("BooleanCellArray", flags[request.cells])


SCANNING_CURVES = (
    scaling_common.WATER_RELPERM,
    scaling_common.OIL_WATER_RELPERM,
    scaling_common.GAS_RELPERM,
    scaling_common.OIL_GAS_RELPERM,
    scaling_common.WATER_RELPERM,
    scaling_common.OIL_WATER_RELPERM,
    scaling_common.GAS_RELPERM,
    scaling_common.OIL_GAS_RELPERM,
)
"""The eight packed curves: water, oil-water oil, gas and gas-oil oil of the drainage tables,
then the same four of the imbibition tables."""

DRAINAGE_WATER, DRAINAGE_OIL_WATER, DRAINAGE_GAS, DRAINAGE_GAS_OIL = 0, 1, 2, 3
IMBIBITION_WATER, IMBIBITION_OIL_WATER, IMBIBITION_GAS, IMBIBITION_GAS_OIL = 4, 5, 6, 7


@attrs.frozen(slots=True)
class ScanningRelPermTablePlan:
    """What a scanning backend needs from a region's table, worked out once."""

    plain: PackedCurves
    """The eight curves read as the tables are."""

    scaled: PackedCurves | None
    """The eight curves read with each cell's end-points, or `None` for a region not scaled."""

    rule_id: Integer
    """The compiled mixing rule."""


def build_scanning_relperm_table_plan(
    *, tables: SatFuncTables, scaled: Boolean, table_type: type
) -> ScanningRelPermTablePlan | None:
    """
    Works out what a hysteresis backend reads from a region's table of the eight curves.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :param table_type: The class of the table the backend reads.
    :returns: The plan, or `None` if the backend does not read the table: it is not a tabulated
        table, its rule is not a built-in or is `eclipse_rule`, or a backing table is not
        a plain float64 one.
    """
    if type(tables.relative_permeability) is not table_type:
        return None
    relperm = typing.cast(
        "CarlsonRelPermTable | KilloughRelPermTable | BlendedKilloughRelPermTable",
        tables.relative_permeability,
    )
    if not relperm.has_tabular_curves():
        return None

    rule_id = get_builtin_rule_id(relperm.mixing_rule)
    if rule_id is None or rule_id == ECLIPSE_RULE:
        return None
    drainage_water = get_backing_systems(relperm.oil_water_drainage_table)
    drainage_gas = get_backing_systems(relperm.gas_oil_drainage_table)
    water_table, gas_table = relperm.oil_water_imbibition_table, relperm.gas_oil_imbibition_table
    imbibition_water = None if water_table is None else get_backing_systems(water_table)
    imbibition_gas = None if gas_table is None else get_backing_systems(gas_table)
    if drainage_water is None or drainage_gas is None:
        return None
    if (water_table is not None and imbibition_water is None) or (
        gas_table is not None and imbibition_gas is None
    ):
        return None

    connate_water = relperm.get_connate_water_saturation()

    def pack(*, with_points: Boolean) -> PackedCurves:
        drainage_rows = get_system_rows(
            oil_water=drainage_water[0],
            gas_oil=drainage_gas[1],
            connate_water=connate_water,
            with_points=with_points,
        )
        # A system without an imbibition table never scans, so its rows are never read
        imbibition_rows = get_system_rows(
            oil_water=(imbibition_water or drainage_water)[0],
            gas_oil=(imbibition_gas or drainage_gas)[1],
            connate_water=connate_water,
            with_points=with_points,
        )
        return pack_curves((*drainage_rows, *imbibition_rows))

    return ScanningRelPermTablePlan(
        plain=pack(with_points=False),
        scaled=pack(with_points=True) if scaled else None,
        rule_id=rule_id,
    )


def get_region_saturations(
    request: FusedRequest,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Returns a region's saturations, one value for each of its cells, normalised where they do not
    add up to one.

    :param request: The region.
    :returns: Water, oil and gas saturation.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    count = request.count
    cells = request.cells
    sw, so, sg = request.water_saturation, request.oil_saturation, request.gas_saturation
    if cells is not None:
        sw, so, sg = sw[cells], so[cells], sg[cells]
    # Out of range saturations raise what the tables raise, as the other backends do
    if np.any((sw < 0.0) | (sw > 1.0) | (so < 0.0) | (so > 1.0) | (sg < 0.0) | (sg > 1.0)):
        raise_range_error(request)

    if saturations_need_normalising(
        size=count,
        water_saturation=sw,  # type: ignore[arg-type]
        oil_saturation=so,  # type: ignore[arg-type]
        gas_saturation=sg,  # type: ignore[arg-type]
        saturation_epsilon=c.SATURATION_EPSILON,
    ):
        normalise = (
            normalise_saturations_parallel
            if count >= PARALLEL_SIZE_THRESHOLD
            else normalise_saturations
        )
        sw, so, sg = normalise(
            size=count,
            water_saturation=sw,  # type: ignore[arg-type]
            oil_saturation=so,  # type: ignore[arg-type]
            gas_saturation=sg,  # type: ignore[arg-type]
            saturation_epsilon=c.SATURATION_EPSILON,
        )

    return typing.cast(
        "tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]",
        (sw, so, sg),
    )
