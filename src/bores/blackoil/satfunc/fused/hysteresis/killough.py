"""
Killough hysteresis (`KilloughRelPermTable`), read through the chunked curve readers.

Killough's scheme works out, for each cell on a scanning curve, Land's trapped saturation, the
saturation the imbibition curve is stretched to and the scanning values from the curves at the
reversal, at the trapped saturation and at the stretched one. Those steps are the compiled
kernels of the table itself (`stretch_saturation_axis`, `scan_killough_curves`), so they are run
as they are, over the region. What is replaced is the reading of the curves: the table queries
its tables, and here eight packed curves (the drainage and the imbibition ones) are read at the
same saturations, in the same arithmetic, by the readers every other backend uses. Then the mixing
rule writes the cache fields in one pass. The result equals the table's `evaluate_with_derivatives`
bit for bit, scaled by end-points or not.

The reversal, the trapped saturation and the stretched saturation are different in every cell and
every call, so the region is read in stages (drainage curves, the three scanning reads, the
scan, the mix) rather than in one chunk loop as Carlson's is.
"""

import typing

import numba
import numpy as np

from bores.blackoil.satfunc.fused.common import (
    CHUNK_SIZE,
    PARALLEL_CELLS,
    FusedOutputs,
    FusedRequest,
    PackedCurves,
    are_readable,
    get_fused_plan,
    read_region_curve,
)
from bores.blackoil.satfunc.fused.hysteresis.common import (
    DRAINAGE_GAS,
    DRAINAGE_GAS_OIL,
    DRAINAGE_OIL_WATER,
    DRAINAGE_WATER,
    IMBIBITION_GAS,
    IMBIBITION_GAS_OIL,
    IMBIBITION_OIL_WATER,
    IMBIBITION_WATER,
    SCANNING_CURVES,
    ScanningRelPermTablePlan,
    build_scanning_relperm_table_plan,
    get_region_flags,
    get_region_history,
    get_region_saturations,
    mix_cell_relperms,
)
from bores.blackoil.satfunc.relperm.hysteresis.killough.scaled import (
    KilloughRelPermTable,
    scan_killough_curves,
    stretch_saturation_axis,
)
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

__all__ = ["evaluate_killough_relperm_table"]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def mix_killough_relperm_chunk(
    start: Integer,
    stop: Integer,
    cells: IntCellArray,
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    krw: NumberArray[OneDimension],
    dkrw: NumberArray[OneDimension],
    kro_water: NumberArray[OneDimension],
    dkro_water: NumberArray[OneDimension],
    kro_gas: NumberArray[OneDimension],
    dkro_gas: NumberArray[OneDimension],
    krg: NumberArray[OneDimension],
    dkrg: NumberArray[OneDimension],
    rule: Integer,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    minimum_mobile_pore_space: Number,
    out: FusedOutputs,
) -> None:
    """
    Mixes the curves of the cells `start` to `stop` of a region and writes their cache fields.

    :param start: Position in the region of the first cell.
    :param stop: Position after the last.
    :param cells: Grid cell of each position in the region, or empty when the region is every cell.
    :param sw: Normalised water saturation of each cell of the region.
    :param so: Normalised oil saturation of each cell.
    :param sg: Normalised gas saturation of each cell.
    :param krw: Water relative permeability of each cell, and `dkrw` its slope.
    :param kro_water: Oil relative permeability in the oil-water system, and `dkro_water` its slope.
    :param kro_gas: Oil relative permeability in the gas-oil system, and `dkro_gas` its slope.
    :param krg: Gas relative permeability, and `dkrg` its slope.
    :param rule: The compiled mixing rule.
    :param kr_max: What the Stone rules read, one value or one per cell.
    :param swc_input: The same for connate water.
    :param sorw_input: The same for residual oil to water.
    :param sorg_input: The same for residual oil to gas.
    :param minimum_mobile_pore_space: Passed to the mixing rule.
    :param out: The cache fields.
    """
    every = cells.shape[0] == 0
    for i in range(start, stop):
        cell = i if every else cells[i]
        mix_cell_relperms(
            out=out,
            cell=cell,
            rule=rule,
            krw=krw[i],
            dkrw=dkrw[i],
            kro_water=kro_water[i],
            dkro_water=dkro_water[i],
            kro_gas=kro_gas[i],
            dkro_gas=dkro_gas[i],
            krg=krg[i],
            dkrg=dkrg[i],
            kr_max=element_at(array=kr_max, index=i),
            swc=element_at(array=swc_input, index=i),
            sorw=element_at(array=sorw_input, index=i),
            sorg=element_at(array=sorg_input, index=i),
            sw=sw[i],
            so=so[i],
            sg=sg[i],
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            at_oil=False,
            moves=1.0,
        )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def mix_killough_relperm_chunks(
    n: Integer,
    chunk: Integer,
    cells: IntCellArray,
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    krw: NumberArray[OneDimension],
    dkrw: NumberArray[OneDimension],
    kro_water: NumberArray[OneDimension],
    dkro_water: NumberArray[OneDimension],
    kro_gas: NumberArray[OneDimension],
    dkro_gas: NumberArray[OneDimension],
    krg: NumberArray[OneDimension],
    dkrg: NumberArray[OneDimension],
    rule: Integer,
    kr_max: NumberArray[OneDimension],
    swc_input: NumberArray[OneDimension],
    sorw_input: NumberArray[OneDimension],
    sorg_input: NumberArray[OneDimension],
    minimum_mobile_pore_space: Number,
    out: FusedOutputs,
) -> None:
    """Runs `mix_killough_relperm_chunk` over the region's chunks in parallel."""
    for k in numba.prange((n + chunk - 1) // chunk):  # type: ignore
        mix_killough_relperm_chunk(
            start=k * chunk,
            stop=min((k + 1) * chunk, n),
            cells=cells,
            sw=sw,
            so=so,
            sg=sg,
            krw=krw,
            dkrw=dkrw,
            kro_water=kro_water,
            dkro_water=dkro_water,
            kro_gas=kro_gas,
            dkro_gas=dkro_gas,
            krg=krg,
            dkrg=dkrg,
            rule=rule,
            kr_max=kr_max,
            swc_input=swc_input,
            sorw_input=sorw_input,
            sorg_input=sorg_input,
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            out=out,
        )


def scan_killough_system(
    *,
    relperm: KilloughRelPermTable,
    packed: PackedCurves,
    endpoints: typing.Any,
    drainage_endpoints: CellEndpoints | None,
    imbibition_endpoints: CellEndpoints | None,
    gas: Boolean,
    saturation: NumberArray[OneDimension],
    reversal: NumberArray[OneDimension],
    drainage: tuple[NumberArray[OneDimension], ...],
) -> tuple[NumberArray[OneDimension], ...]:
    """
    Scans one two-phase system as `KilloughRelPermTable.scan_killough_system` does, reading its curves
    from the packed ones.

    :param relperm: The table.
    :param packed: The eight packed curves.
    :param endpoints: The system's `KilloughEndpoints`.
    :param drainage_endpoints: The end-points the drainage curves are scaled to, or `None`.
    :param imbibition_endpoints: The end-points the imbibition curves are scaled to, or `None`.
    :param gas: Whether the system is the gas-oil one, rather than oil over water.
    :param saturation: Each cell's gas saturation, or its water saturation for oil over water.
    :param reversal: Each cell's peak gas saturation, or its minimum water saturation.
    :param drainage: The drainage wetting and non-wetting relative permeability and their slopes,
        each with respect to the saturation given.
    :returns: The wetting and non-wetting relative permeability and their slopes, with respect to
        the saturation of the non-wetting phase.
    """
    size = len(saturation)
    trapped, mapped, scale, scanning = (np.empty(size) for _ in range(4))
    stretch_saturation_axis(
        size=size,
        saturation=saturation,
        reversal_saturation=reversal,
        non_wetting_is_complement=not gas,
        endpoints=endpoints,
        out_trapped_saturation=trapped,
        out_mapped_saturation=mapped,
        out_axis_scale=scale,
        out_is_scanning=scanning,
    )
    reversal_non_wetting = reversal if gas else 1.0 - reversal
    # The oil-water curves are read at water saturation, which is one minus the oil saturation
    to_axis = (lambda s: s) if gas else (lambda s: 1.0 - s)
    wet_drainage, non_wet_drainage = (
        (DRAINAGE_GAS_OIL, DRAINAGE_GAS) if gas else (DRAINAGE_WATER, DRAINAGE_OIL_WATER)
    )
    wet_imbibition, non_wet_imbibition = (
        (IMBIBITION_GAS_OIL, IMBIBITION_GAS) if gas else (IMBIBITION_WATER, IMBIBITION_OIL_WATER)
    )

    def read_relperm_curve(
        index: Integer, axis: NumberArray[OneDimension], scaling: CellEndpoints | None
    ):
        return read_region_curve(
            index=index,
            packed=packed,
            curve_ids=SCANNING_CURVES,
            endpoints=scaling,
            saturation=axis,
        )

    at_reversal = to_axis(reversal_non_wetting)
    wet_at_reversal, _ = read_relperm_curve(wet_drainage, at_reversal, drainage_endpoints)
    non_wet_at_reversal, _ = read_relperm_curve(non_wet_drainage, at_reversal, drainage_endpoints)
    wet_at_trapped, _ = read_relperm_curve(wet_drainage, to_axis(trapped), drainage_endpoints)
    mapped_axis = to_axis(mapped)
    wet_mapped, wet_mapped_slope = read_relperm_curve(
        wet_imbibition, mapped_axis, imbibition_endpoints
    )
    non_wet_mapped, non_wet_mapped_slope = read_relperm_curve(
        non_wet_imbibition, mapped_axis, imbibition_endpoints
    )
    if not gas:
        # The slopes of the oil-water curves are with respect to water, not to oil
        wet_mapped_slope, non_wet_mapped_slope = -wet_mapped_slope, -non_wet_mapped_slope

    wet, non_wet, wet_slope, non_wet_slope = drainage
    out = [np.empty(size) for _ in range(4)]
    scan_killough_curves(
        size=size,
        is_scanning=scanning,
        axis_scale=scale,
        trapped_saturation=trapped,
        drainage_non_wetting_relperm=non_wet,
        drainage_wetting_relperm=wet,
        drainage_non_wetting_relperm_slope=non_wet_slope,
        drainage_wetting_relperm_slope=wet_slope,
        reversal_drainage_non_wetting_relperm=non_wet_at_reversal,
        reversal_drainage_wetting_relperm=wet_at_reversal,
        trapped_drainage_wetting_relperm=wet_at_trapped,
        mapped_imbibition_non_wetting_relperm=non_wet_mapped,
        mapped_imbibition_wetting_relperm=wet_mapped,
        mapped_imbibition_non_wetting_relperm_slope=non_wet_mapped_slope,
        mapped_imbibition_wetting_relperm_slope=wet_mapped_slope,
        endpoints=endpoints,
        wetting_phase_curvature=relperm.wetting_phase_curvature,
        scan_wetting_phase=relperm.wetting_phase_hysteresis,
        with_derivatives=True,
        out_non_wetting_relperm=out[0],
        out_wetting_relperm=out[1],
        out_non_wetting_relperm_slope=out[2],
        out_wetting_relperm_slope=out[3],
    )
    return out[1], out[0], out[3], out[2]


def build_killough_relperm_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> ScanningRelPermTablePlan | None:
    """
    Works out what the backend reads from a region's Killough table.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan, or `None` if the backend does not read the table.
    """
    return build_scanning_relperm_table_plan(
        tables=tables, scaled=scaled, table_type=KilloughRelPermTable
    )


def evaluate_killough_relperm_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region of a Killough table into the cache fields, if the backend reads its table.

    The saturation history comes from `request.history`: each `None` when not tracked, in which
    case the phase it belongs to is not scanned, as the table does.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    scaled = request.scaled
    plan = get_fused_plan(
        kind="killough-relperm",
        tables=request.tables,
        scaled=scaled,
        build=build_killough_relperm_table_plan,
    )
    if plan is None or not are_readable(request):
        return False

    relperm = typing.cast(KilloughRelPermTable, request.tables.relative_permeability)
    packed = plan.scaled if scaled else plan.plain
    assert packed is not None
    count = request.count

    max_water = get_region_history(request, "max_water_saturation")
    water_flag = get_region_flags(request, "water_imbibition_flag")
    minimum_water = get_region_history(request, "min_water_saturation")
    max_gas = get_region_history(request, "max_gas_saturation")
    gas_flag = get_region_flags(request, "gas_imbibition_flag")
    gas_peak = get_region_history(request, "gas_reversal_saturation")
    if gas_peak is None:
        gas_peak = max_gas

    if not all(
        array is None or (array.dtype == np.float64 and array.flags.c_contiguous)
        for array in (minimum_water, gas_peak)
    ):
        return False

    sw, so, sg = get_region_saturations(request)

    frame = None
    if scaled:
        frame = relperm.resolve_frame(
            size=count,
            endpoints=request.endpoints,
            imbibition_endpoints=request.imbibition_endpoints,
            axis_buffers=request.axis_buffers,
        )
    drainage_endpoints = None if frame is None else frame.drainage
    imbibition_endpoints = None if frame is None else frame.imbibition

    use_water = max_water is not None and water_flag is not None
    use_gas = max_gas is not None and gas_flag is not None
    gas_is_non_wetting = relperm.get_gas_oil_wetting_phase() != FluidPhase.GAS
    scan_gas = use_gas and gas_is_non_wetting
    scan_oil = use_water and minimum_water is not None
    gas_oil_endpoints = relperm.gas_oil_endpoints
    oil_water_endpoints = relperm.oil_water_endpoints
    if frame is None:
        scan_gas = scan_gas and gas_oil_endpoints is not None
        scan_oil = scan_oil and oil_water_endpoints is not None
    else:
        scan_gas = scan_gas and relperm.gas_oil_imbibition_table is not None
        scan_oil = bool(
            scan_oil
            and relperm.oil_water_imbibition_table is not None
            and relperm.get_oil_water_wetting_phase() == FluidPhase.WATER
        )
        if scan_gas:
            gas_oil_endpoints = relperm.get_scaled_gas_oil_endpoints(frame)
        if scan_oil:
            oil_water_endpoints = relperm.get_scaled_oil_water_endpoints(frame)

    def read_relperm_curve(index: Integer, saturation: NumberArray[OneDimension]):
        return read_region_curve(
            index=index,
            packed=packed,
            curve_ids=SCANNING_CURVES,
            endpoints=drainage_endpoints,
            saturation=saturation,
        )

    krw, dkrw = read_relperm_curve(DRAINAGE_WATER, sw)  # type: ignore[arg-type]
    kro_water, dkro_water = read_relperm_curve(DRAINAGE_OIL_WATER, sw)  # type: ignore[arg-type]
    krg, dkrg = read_relperm_curve(DRAINAGE_GAS, sg)  # type: ignore[arg-type]
    kro_gas, dkro_gas = read_relperm_curve(DRAINAGE_GAS_OIL, sg)  # type: ignore[arg-type]

    scan_wetting = relperm.wetting_phase_hysteresis
    if scan_oil:
        assert minimum_water is not None
        # The scan works with respect to oil, so it is given the drainage slopes with respect to oil
        wet, non_wet, wet_slope, non_wet_slope = scan_killough_system(
            relperm=relperm,
            packed=packed,
            endpoints=oil_water_endpoints,
            drainage_endpoints=drainage_endpoints,
            imbibition_endpoints=imbibition_endpoints,
            gas=False,
            saturation=sw,  # type: ignore[arg-type]
            reversal=minimum_water,
            drainage=(krw, kro_water, -dkrw, -dkro_water),
        )
        if scan_wetting:
            krw, dkrw = wet, -wet_slope
        kro_water, dkro_water = non_wet, -non_wet_slope

    if scan_gas:
        assert gas_peak is not None
        wet, non_wet, wet_slope, non_wet_slope = scan_killough_system(
            relperm=relperm,
            packed=packed,
            endpoints=gas_oil_endpoints,
            drainage_endpoints=drainage_endpoints,
            imbibition_endpoints=imbibition_endpoints,
            gas=True,
            saturation=sg,  # type: ignore[arg-type]
            reversal=gas_peak,
            drainage=(kro_gas, krg, dkro_gas, dkrg),
        )
        if scan_wetting:
            kro_gas, dkro_gas = wet, wet_slope
        krg, dkrg = non_wet, non_wet_slope

    kr_max, connate, residual_water, residual_gas = (
        np.atleast_1d(np.asarray(value, dtype=np.float64))
        for value in relperm.get_mixing_endpoints(frame)
    )
    arguments = dict(
        cells=request.get_cells(),
        sw=sw,
        so=so,
        sg=sg,
        krw=krw,
        dkrw=dkrw,
        kro_water=kro_water,
        dkro_water=dkro_water,
        kro_gas=kro_gas,
        dkro_gas=dkro_gas,
        krg=krg,
        dkrg=dkrg,
        rule=plan.rule_id,
        kr_max=kr_max,
        swc_input=connate,
        sorw_input=residual_water,
        sorg_input=residual_gas,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
        out=request.outputs,
    )
    if count >= PARALLEL_CELLS:
        mix_killough_relperm_chunks(n=count, chunk=CHUNK_SIZE, **arguments)  # type: ignore[arg-type]
    else:
        mix_killough_relperm_chunk(start=0, stop=count, **arguments)  # type: ignore[arg-type]
    return True
