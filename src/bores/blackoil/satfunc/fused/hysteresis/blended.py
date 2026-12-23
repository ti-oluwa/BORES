"""
Blended Killough hysteresis (`BlendedKilloughRelPermTable`), read through the chunked curve readers.

The table reads its drainage curves and its imbibition curves, the latter at the saturation
Land's trapping stretches the scanning axis to, scales the imbibition slopes by the stretch and
then blends the two sets of curves cell by cell with weights from the saturation history
(`scan_bounding_curves`). The trapping and the blend are the table's own compiled kernels and
methods, so they are called as they are. What is replaced is the reading of the curves, which
the packed curves and the chunked readers do. The result equals the table's
`evaluate_with_derivatives` bit for bit, scaled by end-points or not.
"""

import typing

import numpy as np

from bores.blackoil.satfunc.fused.common import (
    FusedRequest,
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
)
from bores.blackoil.satfunc.relperm.hysteresis.base import BoundingCurves, uses_tabular_endpoints
from bores.blackoil.satfunc.relperm.hysteresis.killough.blended import (
    BlendedKilloughRelPermTable,
)
from bores.blackoil.satfunc.relperm.hysteresis.land import (
    rescale_scanning_saturation,
    trap_scanning_saturation,
)
from bores.blackoil.satfunc.relperm.tables import resolve_residual_oil_saturation_gas
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.constants import c
from bores.types import Boolean, FluidPhase, Integer, NumberArray, OneDimension

__all__ = ["evaluate_blended_killough_relperm_table"]

Curves = tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]
"""A system's two relative permeabilities and their slopes."""


def build_blended_killough_relperm_table_plan(
    tables: SatFuncTables, scaled: Boolean
) -> ScanningRelPermTablePlan | None:
    """
    Works out what the backend reads from a region's blended Killough table.

    :param tables: The region's tables.
    :param scaled: Whether the plan also holds the curves read through end-points.
    :returns: The plan, or `None` if the backend does not read the table.
    """
    return build_scanning_relperm_table_plan(
        tables=tables, scaled=scaled, table_type=BlendedKilloughRelPermTable
    )


def stretch_slopes(curves: Curves, scale: NumberArray[OneDimension] | None) -> Curves:
    """Multiplies the slopes of curves by the stretch of the axis they were read on."""
    if scale is None:
        return curves
    first, second, first_slope, second_slope = curves
    return (
        first,
        second,
        typing.cast("NumberArray[OneDimension]", first_slope * scale),
        typing.cast("NumberArray[OneDimension]", second_slope * scale),
    )


def evaluate_blended_killough_relperm_table(request: FusedRequest) -> Boolean:
    """
    Evaluates a region of a blended Killough table into the cache fields, if the backend reads
    its table.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    scaled = request.scaled
    plan = get_fused_plan(
        kind="blended-relperm",
        tables=request.tables,
        scaled=scaled,
        build=build_blended_killough_relperm_table_plan,
    )
    if plan is None or not are_readable(request):
        return False
    relperm = typing.cast(BlendedKilloughRelPermTable, request.tables.relative_permeability)
    packed = plan.scaled if scaled else plan.plain
    assert packed is not None
    count = request.count
    cells = request.cells

    max_water_saturation = get_region_history(request, "max_water_saturation")
    max_gas_saturation = get_region_history(request, "max_gas_saturation")
    water_imbibition_flag = get_region_flags(request, "water_imbibition_flag")
    gas_imbibition_flag = get_region_flags(request, "gas_imbibition_flag")
    water_reversal_saturation = get_region_history(request, "water_reversal_saturation")
    gas_reversal_saturation = get_region_history(request, "gas_reversal_saturation")
    get_region_saturations(request)  # raises what the tables raise for a saturation out of range
    water_saturation = (
        request.water_saturation if cells is None else request.water_saturation[cells]
    )
    oil_saturation = request.oil_saturation if cells is None else request.oil_saturation[cells]
    gas_saturation = request.gas_saturation if cells is None else request.gas_saturation[cells]
    inputs, scan_history = relperm.prepare_scan_inputs(
        water_saturation=water_saturation,
        oil_saturation=oil_saturation,
        gas_saturation=gas_saturation,
        max_water_saturation=max_water_saturation,
        max_gas_saturation=max_gas_saturation,
        water_imbibition_flag=water_imbibition_flag,
        gas_imbibition_flag=gas_imbibition_flag,
        water_reversal_saturation=water_reversal_saturation,
        gas_reversal_saturation=gas_reversal_saturation,
    )
    sw, sg = inputs.sw, inputs.sg
    water_reversal, gas_reversal = inputs.water_reversal, inputs.gas_reversal

    frame = None
    if scaled:
        frame = relperm.resolve_frame(
            size=count,
            endpoints=request.endpoints,
            imbibition_endpoints=request.imbibition_endpoints,
            axis_buffers=request.axis_buffers,
        )
    drainage_endpoints = None if frame is None else frame.drainage

    def read_relperm_curve(
        index: Integer, saturation: NumberArray[OneDimension], endpoints: CellEndpoints | None
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        return read_region_curve(
            index=index,
            packed=packed,
            curve_ids=SCANNING_CURVES,
            endpoints=endpoints,
            saturation=saturation,
        )

    krw_d, dkrw_d = read_relperm_curve(DRAINAGE_WATER, sw, drainage_endpoints)
    kro_water_d, dkro_water_d = read_relperm_curve(DRAINAGE_OIL_WATER, sw, drainage_endpoints)
    krg_d, dkrg_d = read_relperm_curve(DRAINAGE_GAS, sg, drainage_endpoints)
    kro_gas_d, dkro_gas_d = read_relperm_curve(DRAINAGE_GAS_OIL, sg, drainage_endpoints)

    water = (krw_d, kro_water_d, dkrw_d, dkro_water_d)
    gas = (kro_gas_d, krg_d, dkro_gas_d, dkrg_d)
    krw_i, kro_water_i, dkrw_i, dkro_water_i = water
    kro_gas_i, krg_i, dkro_gas_i, dkrg_i = gas

    use_water = inputs.use_water_hysteresis
    use_gas = inputs.use_gas_hysteresis
    gas_is_non_wetting = inputs.gas_is_non_wetting
    water_table = relperm.oil_water_imbibition_table
    gas_table = relperm.gas_oil_imbibition_table
    drainage_water_table = relperm.oil_water_drainage_table
    drainage_gas_table = relperm.gas_oil_drainage_table
    connate_water = relperm.get_connate_water_saturation()

    if use_water and frame is not None:
        # The imbibition curves, or the drainage ones when the system has none, scaled to the
        # imbibition (or drainage) end-points and read where Land's trapping stretches the axis to
        imbibition = frame.imbibition if water_table is not None else frame.drainage
        indices = (
            (IMBIBITION_WATER, IMBIBITION_OIL_WATER)
            if water_table is not None
            else (DRAINAGE_WATER, DRAINAGE_OIL_WATER)
        )
        axis, scale = sw, None
        if (
            relperm.tabular_land_trapping
            and relperm.maximum_residual_oil_saturation_water is not None
            and relperm.get_oil_water_wetting_phase() == FluidPhase.WATER
        ):
            largest_oil, curve_end = relperm.remember(
                key="oil_water_land",
                frame=frame,
                build=lambda: (
                    1.0 - frame.drainage.connate_water,
                    1.0 - imbibition.critical_oil_water,
                ),
            )
            axis, scale = np.empty_like(sw), np.empty_like(sw)
            trap_scanning_saturation(
                size=count,
                saturation=sw,
                reversal_saturation=water_reversal,
                other_saturation=sg,
                from_remaining_oil=True,
                on_wetting_axis=True,
                maximum_trapped_saturation=imbibition.critical_oil_water,
                maximum_saturation=largest_oil,
                curve_start=imbibition.connate_water,
                curve_end=curve_end,
                land_epsilon=c.LAND_EPSILON,
                span_epsilon=1e-12,
                out_trapped_saturation=np.empty_like(sw),
                out_saturation=axis,
                out_scale=scale,
            )
        krw_i, dkrw_i = read_relperm_curve(indices[0], axis, imbibition)
        kro_water_i, dkro_water_i = read_relperm_curve(indices[1], axis, imbibition)
        krw_i, kro_water_i, dkrw_i, dkro_water_i = stretch_slopes(
            (krw_i, kro_water_i, dkrw_i, dkro_water_i), scale
        )
    elif use_water:
        water_system = water_table or drainage_water_table
        axis, scale = sw, None
        if (
            relperm.tabular_land_trapping
            and uses_tabular_endpoints(water_system)
            and relperm.get_oil_water_wetting_phase() == FluidPhase.WATER
        ):
            residual = relperm.get_land_residual_oil_water(
                size=count, gas_saturation=sg, water_reversal=water_reversal
            )
            if residual is not None:
                axis, scale = np.empty_like(sw), np.empty_like(sw)
                rescale_scanning_saturation(
                    size=count,
                    saturation=sw,
                    reversal_saturation=water_reversal,
                    trapped_saturation=residual,
                    on_wetting_axis=True,
                    table_start=water_system.get_connate_water_saturation(),
                    table_end=1.0 - water_system.get_residual_oil_saturation_water(),
                    saturation_epsilon=1e-12,
                    out_saturation=axis,
                    out_scale=scale,
                )
        if water_table is not None and water_table is not drainage_water_table:
            krw_i, dkrw_i = read_relperm_curve(IMBIBITION_WATER, axis, None)
            kro_water_i, dkro_water_i = read_relperm_curve(IMBIBITION_OIL_WATER, axis, None)
        elif scale is not None:
            krw_i, dkrw_i = read_relperm_curve(DRAINAGE_WATER, axis, None)
            kro_water_i, dkro_water_i = read_relperm_curve(DRAINAGE_OIL_WATER, axis, None)
        krw_i, kro_water_i, dkrw_i, dkro_water_i = stretch_slopes(
            (krw_i, kro_water_i, dkrw_i, dkro_water_i), scale
        )

    if use_gas and frame is not None:
        imbibition = frame.imbibition if gas_table is not None else frame.drainage
        drainage = frame.drainage
        indices = (
            (IMBIBITION_GAS_OIL, IMBIBITION_GAS)
            if gas_table is not None
            else (DRAINAGE_GAS_OIL, DRAINAGE_GAS)
        )
        axis, scale = sg, None
        trapped = imbibition.critical_gas
        if relperm.tabular_land_trapping and relperm.maximum_residual_gas_saturation is not None:
            largest_gas, curve_end = relperm.remember(
                key="gas_oil_land",
                frame=frame,
                build=lambda: (
                    1.0 - drainage.connate_water - drainage.critical_oil_gas,
                    1.0 - drainage.connate_water - imbibition.critical_oil_gas,
                ),
            )
            axis, scale = np.empty_like(sg), np.empty_like(sg)
            trapped = np.empty_like(sg)
            trap_scanning_saturation(
                size=count,
                saturation=sg,
                reversal_saturation=gas_reversal,
                other_saturation=sw,
                from_remaining_oil=False,
                on_wetting_axis=False,
                maximum_trapped_saturation=imbibition.critical_gas,
                maximum_saturation=largest_gas,
                curve_start=imbibition.critical_gas,
                curve_end=curve_end,
                land_epsilon=c.LAND_EPSILON,
                span_epsilon=1e-12,
                out_trapped_saturation=trapped,
                out_saturation=axis,
                out_scale=scale,
            )
        kro_gas_i, dkro_gas_i = read_relperm_curve(indices[0], axis, imbibition)
        krg_i, dkrg_i = read_relperm_curve(indices[1], axis, imbibition)
        kro_gas_i, krg_i, dkro_gas_i, dkrg_i = stretch_slopes(
            (kro_gas_i, krg_i, dkro_gas_i, dkrg_i), scale
        )
        if gas_is_non_wetting:
            scan_history = scan_history._replace(gas_trapped_saturation=trapped)
    elif use_gas:
        gas_system = gas_table or drainage_gas_table
        axis, scale = sg, None
        residual = None
        if not uses_tabular_endpoints(gas_system) or relperm.tabular_land_trapping:
            residual = relperm.get_land_residual_gas(
                size=count, water_saturation=sw, gas_reversal=gas_reversal
            )
        if residual is not None and uses_tabular_endpoints(gas_system):
            axis, scale = np.empty_like(sg), np.empty_like(sg)
            rescale_scanning_saturation(
                size=count,
                saturation=sg,
                reversal_saturation=gas_reversal,
                trapped_saturation=residual,
                on_wetting_axis=False,
                table_start=gas_system.get_residual_gas_saturation(),
                table_end=1.0
                - connate_water
                - resolve_residual_oil_saturation_gas(
                    gas_oil_table=gas_system, connate_water_saturation=connate_water
                ),
                saturation_epsilon=1e-12,
                out_saturation=axis,
                out_scale=scale,
            )
        if gas_is_non_wetting:
            trapped = (
                residual
                if residual is not None
                else np.full(1, gas_system.get_residual_gas_saturation(), dtype=sw.dtype)
            )
            scan_history = scan_history._replace(
                gas_trapped_saturation=typing.cast("NumberArray[OneDimension]", trapped)
            )
        if gas_table is not None and gas_table is not drainage_gas_table:
            kro_gas_i, dkro_gas_i = read_relperm_curve(IMBIBITION_GAS_OIL, axis, None)
            krg_i, dkrg_i = read_relperm_curve(IMBIBITION_GAS, axis, None)
        elif scale is not None:
            kro_gas_i, dkro_gas_i = read_relperm_curve(DRAINAGE_GAS_OIL, axis, None)
            krg_i, dkrg_i = read_relperm_curve(DRAINAGE_GAS, axis, None)
        kro_gas_i, krg_i, dkro_gas_i, dkrg_i = stretch_slopes(
            (kro_gas_i, krg_i, dkro_gas_i, dkrg_i), scale
        )

    relperms, derivatives = relperm.scan_bounding_curves(
        inputs=inputs,
        history=scan_history,
        curves=BoundingCurves(
            krw_d=krw_d,
            krw_i=krw_i,
            kro_water_d=kro_water_d,
            kro_water_i=kro_water_i,
            kro_gas_d=kro_gas_d,
            kro_gas_i=kro_gas_i,
            krg_d=krg_d,
            krg_i=krg_i,
            dkrw_d=dkrw_d,
            dkrw_i=dkrw_i,
            dkro_water_d=dkro_water_d,
            dkro_water_i=dkro_water_i,
            dkro_gas_d=dkro_gas_d,
            dkro_gas_i=dkro_gas_i,
            dkrg_d=dkrg_d,
            dkrg_i=dkrg_i,
        ),
        scanning_exponent=relperm.scanning_interpolation_exponent,
        gas_translated_scanning=False,
        with_derivatives=True,
        frame=frame,
    )
    assert derivatives is not None
    mask = slice(None) if cells is None else cells
    fields = request.fields
    for index, value in enumerate((
        relperms["water"],
        relperms["oil"],
        relperms["gas"],
        derivatives["dkrw_dsw"],
        derivatives["dkro_dsw"],
        derivatives["dkrg_dsw"],
        derivatives["dkrw_dso"],
        derivatives["dkro_dso"],
        derivatives["dkrg_dso"],
        derivatives["dkrw_dsg"],
        derivatives["dkro_dsg"],
        derivatives["dkrg_dsg"],
    )):
        fields[index][mask] = value
    return True
