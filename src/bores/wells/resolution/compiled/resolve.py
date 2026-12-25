"""
The compiled resolution of many wells, spread across threads.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import StopSimulation
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.utils import parallel_chunks
from bores.wells.compile import UNSET_INT, CompiledLimits, CompiledWellSystem
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables, get_lookup_variables_from_grid
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    GRAY,
    HAGEDORN_BROWN,
    HELD_PRESSURE,
    HOMOGENEOUS,
    HYDROSTATIC_PRESSURE,
    INJECTOR_BHP,
    INJECTOR_KIND,
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_THP,
    LIMIT_BHP,
    LIMIT_ECONOMIC,
    LIMIT_RATE,
    LIMIT_THP,
    PRODUCER_BHP,
    PRODUCER_RESERVOIR_RATE,
    PRODUCER_THP,
    RESERVOIR_QUANTITY,
    get_injected_phases,
    get_quantity_phases,
    is_producer_rate_mode,
    is_well_stopped,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledScratch,
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    slice_connection_fluids,
)
from bores.wells.resolution.compiled.plan import (
    WellPass,
    build_well_pass,
    order_wells_for_threads,
    refresh_well_targets,
)
from bores.wells.resolution.compiled.tubing import (
    classify_thp_failure,
    compute_thp,
    compute_well_zero_flow_density,
    get_tubing_fluid_table,
    get_vfp_grid,
)
from bores.wells.resolution.engine import (
    describe_well_control,
    get_rate_target_value,
    warn_if_rate_target_missed,
    warn_if_thp_target_missed,
)
from bores.wells.resolution.fixed_point import (
    FixedPointResult,
    bisect_beggs_and_brill,
    bisect_gray,
    bisect_hagedorn_brown,
    bisect_homogeneous,
    bisect_hydrostatic,
    bisect_uniform,
    bisect_woldesemayat_ghajar,
    get_rate_band,
    get_reference_pressure_range,
    get_trial_pressure,
    make_bracket,
    narrow_bracket,
    solve_beggs_and_brill,
    solve_gray,
    solve_hagedorn_brown,
    solve_homogeneous,
    solve_hydrostatic,
    solve_uniform,
    solve_woldesemayat_ghajar,
)
from bores.wells.resolution.limits import check_economic_violation, find_bhp_bound
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.resolution.status import (
    BRACKET_NOT_FINITE,
    DETAIL_ITERATIONS,
    DETAIL_LAST_RATE,
    DETAIL_PRESSURE,
    DETAIL_PREVIOUS_RATE,
    DETAIL_TOLERANCE,
    DETAIL_VALUE,
    DETAIL_VFP_FLOW,
    DETAIL_VFP_GAS_FRACTION,
    DETAIL_VFP_LIFT,
    DETAIL_VFP_TABLE,
    DETAIL_VFP_WATER_FRACTION,
    FIRST_FAILURE_CODE,
    INVALID_VOLUME_FACTOR,
    MISSING_SURFACE_SAMPLE,
    MISSING_TUBING,
    MISSING_VFP_TABLE,
    NON_FINITE_INPUT,
    NON_FINITE_PRESSURE,
    NON_FINITE_RATE,
    NOT_ATTEMPTED,
    NOT_CONVERGED,
    NOTICE_RATE_TARGET_MISSED,
    NOTICE_TABLE_EXTRAPOLATED,
    NOTICE_THP_TARGET_MISSED,
    NOTICE_THP_UNAVAILABLE,
    OUTSIDE_VFP_TABLE,
    RESOLVED,
    SHUT,
    TOO_FEW_THPS,
    UNEXPECTED_FAILURE,
    UNKNOWN_CONTROL_MODE,
    raise_well_failures,
)
from bores.wells.workspace import PerforationWorkspace, WellsWorkspace, sum_connection_rates


@numba.njit(cache=True, error_model="numpy")
def solve_at(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    reference_pressure: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
):
    """
    Solves a well's connection pressures and rates at a reference pressure, with the solver its
    correlation and the run's connection pressure mode call for.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param reference_pressure: The pressure at that datum.
    :param relevant_oil: Whether oil counts toward the solve's total rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :returns: The `FixedPointResult`.
    """
    tag = wellbores.tags[row]
    table = (
        get_tubing_fluid_table(tables=tubing_fluids, index=tubing_fluids.well_indices[row])
        if tubing_fluids.pressures_from_table[row] == 1
        else None
    )
    if tag >= 0 and settings.pressure_kind != HELD_PRESSURE:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            return solve_homogeneous(
                model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == BEGGS_AND_BRILL:
            return solve_beggs_and_brill(
                model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == HAGEDORN_BROWN:
            return solve_hagedorn_brown(
                model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == GRAY:
            return solve_gray(
                model=wellbores.gray[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        return solve_woldesemayat_ghajar(
            model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            hydrostatic_divisor=scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            tubing_fluid_table=table,
        )
    if settings.pressure_kind == HYDROSTATIC_PRESSURE:
        return solve_hydrostatic(
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            pressure_per_density_and_depth=settings.hydrostatic_scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
        )
    return solve_uniform(
        reference_pressure=reference_pressure,
        workspace=workspace,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        is_injector=is_injector,
        radial_flow_constant=settings.radial_flow_constant,
        max_iterations=settings.max_iterations,
        tolerance=settings.tolerance,
    )


@numba.njit(cache=True, error_model="numpy")
def bisect_at(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    target: Number,
    low: Number,
    high: Number,
    reservoir_condition: Boolean,
):
    """
    Finds the reference pressure that gives a well a target rate, with the bisector its
    correlation and the run's connection pressure mode call for.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param relevant_oil: Whether oil counts toward the rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :param target: The target rate.
    :param low: Lowest reference pressure to search.
    :param high: Highest reference pressure to search.
    :param reservoir_condition: Whether the target is a reservoir-condition rate.
    :returns: The `BisectionResult`.
    """
    tag = wellbores.tags[row]
    table = (
        get_tubing_fluid_table(tables=tubing_fluids, index=tubing_fluids.well_indices[row])
        if tubing_fluids.pressures_from_table[row] == 1
        else None
    )
    if tag >= 0 and settings.pressure_kind != HELD_PRESSURE:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            return bisect_homogeneous(
                model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == BEGGS_AND_BRILL:
            return bisect_beggs_and_brill(
                model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == HAGEDORN_BROWN:
            return bisect_hagedorn_brown(
                model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        if tag == GRAY:
            return bisect_gray(
                model=wellbores.gray[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=table,
            )
        return bisect_woldesemayat_ghajar(
            model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            hydrostatic_divisor=scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            target=target,
            low=low,
            high=high,
            reservoir_condition=reservoir_condition,
            max_bisections=settings.max_bisections,
            rate_tolerance=settings.tolerance,
            tubing_fluid_table=table,
        )
    if settings.pressure_kind == HYDROSTATIC_PRESSURE:
        return bisect_hydrostatic(
            reference_depth=reference_depth,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            pressure_per_density_and_depth=settings.hydrostatic_scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            target=target,
            low=low,
            high=high,
            reservoir_condition=reservoir_condition,
            max_bisections=settings.max_bisections,
            rate_tolerance=settings.tolerance,
        )
    return bisect_uniform(
        workspace=workspace,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        is_injector=is_injector,
        radial_flow_constant=settings.radial_flow_constant,
        max_iterations=settings.max_iterations,
        tolerance=settings.tolerance,
        target=target,
        low=low,
        high=high,
        reservoir_condition=reservoir_condition,
        max_bisections=settings.max_bisections,
        rate_tolerance=settings.tolerance,
    )


@numba.njit(cache=True, error_model="numpy")
def record_unsettled(
    outputs: CompiledWellOutputs,
    row: Integer,
    pressure: Number,
    result: FixedPointResult,
    settings: CompiledSettings,
) -> None:
    """
    Keeps the numbers of a connection pressure and rate solve that did not settle, for the message
    of `NOT_CONVERGED`.

    :param outputs: Where the pass writes, whose `failure_details` row of the well is written.
    :param row: The well's row.
    :param pressure: The reference pressure the solve ran at.
    :param result: What the solve ended with.
    :param settings: Numbers shared by every well.
    """
    outputs.failure_details[row, DETAIL_PRESSURE] = pressure
    outputs.failure_details[row, DETAIL_PREVIOUS_RATE] = result.previous_total_rate
    outputs.failure_details[row, DETAIL_LAST_RATE] = result.total_rate
    outputs.failure_details[row, DETAIL_TOLERANCE] = settings.tolerance
    outputs.failure_details[row, DETAIL_ITERATIONS] = settings.max_iterations


@numba.njit(cache=True, error_model="numpy")
def record_vfp_lookup(
    vfps: CompiledVFPTables,
    outputs: CompiledWellOutputs,
    row: Integer,
    surface_oil_rate: Number,
    surface_water_rate: Number,
    surface_gas_rate: Number,
) -> None:
    """
    Keeps what a VFP table was looked up with, for the message of `OUTSIDE_VFP_TABLE`. The number
    kept for the table is its place among the compiled tables, which the caller replaces with its
    own number.

    :param vfps: The VFP table of every well.
    :param outputs: Where the pass writes, whose `failure_details` row of the well is written.
    :param row: The well's row.
    :param surface_oil_rate: Surface oil rate the table was looked up with.
    :param surface_water_rate: Surface water rate.
    :param surface_gas_rate: Surface gas rate.
    """
    index = vfps.well_indices[row]
    if index < 0:
        return
    flow_rate, water_fraction, gas_fraction = get_lookup_variables_from_grid(
        grid=get_vfp_grid(vfps=vfps, index=index),
        oil_rate=surface_oil_rate,
        water_rate=surface_water_rate,
        gas_rate=surface_gas_rate,
    )
    outputs.failure_details[row, DETAIL_VFP_FLOW] = flow_rate
    outputs.failure_details[row, DETAIL_VFP_WATER_FRACTION] = water_fraction
    outputs.failure_details[row, DETAIL_VFP_GAS_FRACTION] = gas_fraction
    outputs.failure_details[row, DETAIL_VFP_LIFT] = vfps.well_artificial_lift_quantities[row]
    outputs.failure_details[row, DETAIL_VFP_TABLE] = index


@numba.njit(cache=True, error_model="numpy")
def has_finite_rates(result: FixedPointResult) -> bool:
    """
    Whether every rate of a solve is finite.

    :param result: A solve of the well.
    :returns: `False` if a reservoir or surface rate is `NaN` or infinite.
    """
    return (
        math.isfinite(result.oil_rate)
        and math.isfinite(result.water_rate)
        and math.isfinite(result.gas_rate)
        and math.isfinite(result.surface_oil_rate)
        and math.isfinite(result.surface_water_rate)
        and math.isfinite(result.surface_gas_rate)
    )


@numba.njit(cache=True, error_model="numpy")
def bisect_thp(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    workspace: PerforationWorkspace,
    outputs: CompiledWellOutputs,
    reference_depth: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    target: Number,
    low: Number,
    high: Number,
    zero_flow_density: Number,
) -> tuple[Integer, Number]:
    """
    Finds the bottom-hole pressure that gives a well a target tubing head pressure. Like its
    counterpart for a single well it stops at the iteration limit with the last pressure it
    tried, but reports a solve that did not converge.

    A trial far from the answer can flow at a rate well outside a VFP table, where its
    extrapolated pressure no longer rises with the tubing head pressure. That is a rate too high
    for the pressure, which a producer answers with a higher pressure and an injector with a
    lower one. An answer that stays outside the table is reported as such.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row. It must have a VFP table or a way to evaluate a tubing head
        pressure.
    :param workspace: The well's perforation workspace.
    :param outputs: Where the pass writes, whose failure numbers of the well are written.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param relevant_oil: Whether oil counts toward the solves' total rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :param target: The target tubing head pressure.
    :param low: Lowest bottom-hole pressure to search.
    :param high: Highest bottom-hole pressure to search.
    :param zero_flow_density: Density of the column when nothing flows, for a VFP table or a
        tubing fluid table.
    :returns: `RESOLVED`, or the failure code, and the bottom-hole pressure.
    """
    bracket = make_bracket(low=low, high=high)
    pressure = 0.5 * (low + high)
    is_outside_table = False
    for _ in range(settings.max_bisections):
        pressure = get_trial_pressure(bracket=bracket)
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=pressure,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
        if not result.converged:
            record_unsettled(
                outputs=outputs, row=row, pressure=pressure, result=result, settings=settings
            )
            return NOT_CONVERGED, pressure
        if not has_finite_rates(result=result):
            return NON_FINITE_RATE, pressure
        value = compute_thp(
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            row=row,
            reference_depth=reference_depth,
            reference_pressure=pressure,
            rates=PhaseValues(
                oil=float(result.oil_rate),
                water=float(result.water_rate),
                gas=float(result.gas_rate),
            ),
            surface_rates=PhaseValues(
                oil=float(result.surface_oil_rate),
                water=float(result.surface_water_rate),
                gas=float(result.surface_gas_rate),
            ),
            is_injector=is_injector,
            fluids=workspace.connection_fluids,
            connection_oil_rates=workspace.connection_oil_rates,
            connection_water_rates=workspace.connection_water_rates,
            connection_gas_rates=workspace.connection_gas_rates,
            zero_flow_density=zero_flow_density,
        )
        if not math.isfinite(value) and wellbores.tags[row] >= 0:
            outputs.failure_details[row, DETAIL_PRESSURE] = pressure
            return (
                classify_thp_failure(
                    wellbores=wellbores,
                    surface_samples=surface_samples,
                    tubing_fluids=tubing_fluids,
                    row=row,
                    rates=PhaseValues(
                        oil=float(result.oil_rate),
                        water=float(result.water_rate),
                        gas=float(result.gas_rate),
                    ),
                    zero_flow_density=zero_flow_density,
                ),
                pressure,
            )
        if math.isnan(value):
            is_outside_table = True
            gap = 1.0 if is_injector else -1.0
            record_vfp_lookup(
                vfps=vfps,
                outputs=outputs,
                row=row,
                surface_oil_rate=result.surface_oil_rate,
                surface_water_rate=result.surface_water_rate,
                surface_gas_rate=result.surface_gas_rate,
            )
        else:
            is_outside_table = False
            gap = value - target
            if abs(gap) <= settings.tolerance * max(abs(target), 1.0):
                break
        bracket = narrow_bracket(
            bracket=bracket, trial=pressure, gap=gap, increases_with_pressure=True
        )
    if is_outside_table:
        return OUTSIDE_VFP_TABLE, pressure
    return RESOLVED, pressure


WARM_RATE_TRIALS = 3
"""The most solves a rate search that starts at the last pressure may make before it gives up."""

WARM_RATE_TOLERANCE = 1e-6
"""
The widest relative band a rate found from the last pressure may be off its target. A looser
tolerance of the wells lets such a search stop wherever the last pressure happened to lie, which
moves the rate from one Newton iteration to the next by that much and stalls the iteration.
"""


@numba.njit(cache=True, error_model="numpy")
def get_search_value(
    result: FixedPointResult, weights: NumberArray[OneDimension], reservoir_condition: Boolean
) -> Number:
    """
    Gives the quantity a rate search matches to its target, as the bisectors take it.

    :param result: A solve of the well.
    :param weights: The well's surface rate weights.
    :param reservoir_condition: Whether the target is a reservoir-condition rate.
    :returns: The reservoir-condition total, or the weighted surface-condition one.
    """
    if reservoir_condition:
        return result.oil_rate + result.water_rate + result.gas_rate
    return (
        weights[0] * result.surface_oil_rate
        + weights[1] * result.surface_water_rate
        + weights[2] * result.surface_gas_rate
    )


@numba.njit(cache=True, error_model="numpy")
def get_held_bhp_limit(
    inputs: CompiledWellInputs, row: Integer, previous_row: Integer, is_injector: Boolean
) -> tuple[Integer, Number]:
    """
    Finds the BHP limit a well was held to at its last solve, if it is the only bound it has.

    :param inputs: What is read about every well.
    :param row: The well's row.
    :param previous_row: The limit row that governed the well at its last solve.
    :param is_injector: Whether the well is an injector.
    :returns: The limit row and the pressure it holds the well to, `UNSET_INT` and `NaN` when the
        well was not held to a BHP limit or has another bound besides it.
    """
    start = inputs.limit_well_offsets[row]
    stop = inputs.limit_well_offsets[row + 1]
    if previous_row < start or previous_row >= stop:
        return UNSET_INT, math.nan
    if inputs.limit_kinds[previous_row] != LIMIT_BHP:
        return UNSET_INT, math.nan
    for limit_row in range(start, stop):
        if limit_row != previous_row and inputs.limit_kinds[limit_row] != LIMIT_ECONOMIC:
            return UNSET_INT, math.nan
    bound = (
        inputs.limit_max_values[previous_row]
        if is_injector
        else inputs.limit_min_values[previous_row]
    )
    if math.isnan(bound):
        return UNSET_INT, math.nan
    return previous_row, bound


@numba.njit(cache=True, error_model="numpy")
def search_rate_near(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    target: Number,
    low: Number,
    high: Number,
    reservoir_condition: Boolean,
    start: Number,
) -> tuple[Boolean, Number, FixedPointResult]:
    """
    Looks for the reference pressure that gives a well a target rate close to a pressure it was
    at before, with a few solves, a step towards the target and then secant steps.

    It matches to the band that `bisect_at` does, or `WARM_RATE_TOLERANCE` if that is wider. It gives up after `WARM_RATE_TRIALS` solves, on
    a solve that does not settle, on a rate that is not finite, or on a pressure outside
    `low` and `high`, and the caller then searches as `bisect_at` does. It does not search for a
    target of zero.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param relevant_oil: Whether oil counts toward the rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :param target: The target rate.
    :param low: Lowest reference pressure to search.
    :param high: Highest reference pressure to search.
    :param reservoir_condition: Whether the target is a reservoir-condition rate.
    :param start: The pressure to start from.
    :returns: Whether a pressure matched, that pressure, and the solve at it.
    """
    result = FixedPointResult(
        converged=False,
        previous_total_rate=0.0,
        total_rate=0.0,
        oil_rate=0.0,
        water_rate=0.0,
        gas_rate=0.0,
        surface_oil_rate=0.0,
        surface_water_rate=0.0,
        surface_gas_rate=0.0,
    )
    if target == 0.0 or not math.isfinite(start) or not (low < start < high):
        return False, start, result

    band = get_rate_band(
        rate_tolerance=min(settings.tolerance, WARM_RATE_TOLERANCE), target=target, scale=0.0
    )
    trial = start
    previous_trial = math.nan
    previous_gap = math.nan
    for attempt in range(WARM_RATE_TRIALS):
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=trial,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
        if not result.converged:
            return False, trial, result
        value = get_search_value(
            result=result,
            weights=workspace.surface_rate_weights,
            reservoir_condition=reservoir_condition,
        )
        if not math.isfinite(value):
            return False, trial, result

        gap = value - target
        if abs(gap) <= band:
            return True, trial, result
        if attempt == WARM_RATE_TRIALS - 1:
            break
        if math.isfinite(previous_gap) and gap != previous_gap:
            following = trial - gap * (trial - previous_trial) / (gap - previous_gap)
        else:
            # A rate rises with the pressure of an injector and falls with that of a producer
            step = 0.01 * max(abs(trial), 1.0)
            following = trial + step if (gap < 0.0) == is_injector else trial - step
        if not (low < following < high):
            return False, trial, result
        previous_trial = trial
        previous_gap = gap
        trial = following
    return False, trial, result


@numba.njit(cache=True, error_model="numpy")
def check_connection_fluids(
    row: Integer,
    inputs: CompiledWellInputs,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
) -> Integer:
    """
    Checks the conditions a well is resolved against. A pressure, a mobility or a gas ratio that
    is not finite would carry through every solve, and a phase that flows needs a formation volume
    factor that is finite and positive.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param outputs: Where the pass writes, whose failure numbers of the well are written.
    :returns: `RESOLVED`, `NON_FINITE_INPUT` or `INVALID_VOLUME_FACTOR`.
    """
    start = inputs.flowing_offsets[row]
    count = inputs.flowing_offsets[row + 1] - start
    fluid_start = inputs.fluid_starts[row]
    for index in range(count):
        position = fluid_start + index
        place = inputs.flowing_rows[start + index]
        values = (
            fluids.pressures[position],
            fluids.oil_mobilities[position],
            fluids.water_mobilities[position],
            fluids.gas_mobilities[position],
            fluids.solution_gas_oil_ratios[position],
            fluids.vaporized_oil_gas_ratios[position],
            fluids.solution_gas_water_ratios[position],
        )
        for value in values:
            if not math.isfinite(value):
                outputs.failure_places[row] = place
                outputs.failure_details[row, DETAIL_VALUE] = value
                return NON_FINITE_INPUT

        volume_factor = 1.0
        if fluids.oil_mobilities[position] > 0.0:
            volume_factor = fluids.oil_formation_volume_factors[position]
        if volume_factor > 0.0 and fluids.water_mobilities[position] > 0.0:
            volume_factor = fluids.water_formation_volume_factors[position]
        if volume_factor > 0.0 and fluids.gas_mobilities[position] > 0.0:
            volume_factor = fluids.gas_formation_volume_factors[position]
        if not (math.isfinite(volume_factor) and volume_factor > 0.0):
            outputs.failure_places[row] = place
            outputs.failure_details[row, DETAIL_VALUE] = volume_factor
            return INVALID_VOLUME_FACTOR
    return RESOLVED


@numba.njit(cache=True, error_model="numpy")
def record_shut_well(
    row: Integer, inputs: CompiledWellInputs, outputs: CompiledWellOutputs
) -> None:
    """
    Records a well that is shut, or has no connection that flows, as flowing nothing: every rate
    zero, its bottom-hole and tubing head pressures `NaN`, its connections with zero rate and no
    pressure, and no limit binding.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param outputs: Where the pass writes.
    """
    full_start = inputs.perforation_offsets[row]
    full_stop = inputs.perforation_offsets[row + 1]
    outputs.bhps[row] = math.nan
    outputs.thps[row] = math.nan
    outputs.oil_rates[row] = 0.0
    outputs.water_rates[row] = 0.0
    outputs.gas_rates[row] = 0.0
    outputs.surface_oil_rates[row] = 0.0
    outputs.surface_water_rates[row] = 0.0
    outputs.surface_gas_rates[row] = 0.0
    outputs.active_limit_rows[row] = UNSET_INT
    outputs.economic_shutins[row] = 0
    outputs.connection_pressures[full_start:full_stop] = math.nan
    outputs.connection_oil_rates[full_start:full_stop] = 0.0
    outputs.connection_water_rates[full_start:full_stop] = 0.0
    outputs.connection_gas_rates[full_start:full_stop] = 0.0


@numba.njit(cache=True, error_model="numpy")
def get_achieved_rate(
    row: Integer,
    inputs: CompiledWellInputs,
    rates: PhaseValues,
    surface_rates: PhaseValues,
) -> Number:
    """
    Gives the quantity a well's rate control is matching, from the rates it resolved to, as
    `get_rate_target_value` does.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param rates: The well's reservoir-condition phase rates.
    :param surface_rates: The well's surface-condition phase rates.
    :returns: The rate its target is compared with, `NaN` for a control that is not a rate.
    """
    mode = inputs.control_modes[row]
    if inputs.well_kinds[row] == INJECTOR_KIND:
        if mode != INJECTOR_RATE and mode != INJECTOR_RESERVOIR_RATE:
            return math.nan
        in_oil, in_water, in_gas = get_injected_phases(phase=inputs.injected_phases[row])
        in_reservoir = mode == INJECTOR_RESERVOIR_RATE
    else:
        if not is_producer_rate_mode(mode):
            return math.nan
        in_oil, in_water, in_gas = get_quantity_phases(quantity=mode)
        in_reservoir = mode == PRODUCER_RESERVOIR_RATE
    weight_oil = 1.0 if in_oil else 0.0
    weight_water = 1.0 if in_water else 0.0
    weight_gas = 1.0 if in_gas else 0.0
    if in_reservoir:
        return weight_oil * rates.oil + weight_water * rates.water + weight_gas * rates.gas
    weights = inputs.surface_rate_weights[row]
    return (
        weight_oil * weights[0] * surface_rates.oil
        + weight_water * weights[1] * surface_rates.water
        + weight_gas * weights[2] * surface_rates.gas
    )


@numba.njit(cache=True, error_model="numpy")
def resolve_well_once(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    scratch: CompiledScratch,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
    cold: Boolean,
) -> Integer:
    """
    Resolves one well in effect, as `resolve_well_control` does, and writes the result into
    `outputs`. A well that is stopped, or whose control holds it to a rate of zero, is solved for
    no flow in total. A well with no connection that flows is recorded as shut.

    Nothing is written until the well is solved: a failed well leaves its results as they were.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param scratch: The buffers the wells work in.
    :param outputs: Where the result is written, and the numbers of a failure.
    :param settings: Numbers shared by every well.
    :param cold: Whether to search for a rate target from the bracket, without trying the
        pressure the well was last at.
    :returns: `RESOLVED`, `SHUT`, or the code of what failed.
    """
    full_start = inputs.perforation_offsets[row]
    full_stop = inputs.perforation_offsets[row + 1]
    start = inputs.flowing_offsets[row]
    stop = inputs.flowing_offsets[row + 1]
    count = stop - start
    if count == 0:
        record_shut_well(row=row, inputs=inputs, outputs=outputs)
        return SHUT

    is_injector = inputs.well_kinds[row] == INJECTOR_KIND
    mode = inputs.control_modes[row]
    target_rate_now = inputs.target_rates[row]
    is_stopped = is_well_stopped(
        open_status=inputs.open_statuses[row],
        is_injector=is_injector,
        mode=mode,
        target_rate=target_rate_now,
    )
    if not is_stopped:
        if is_injector:
            known_mode = (
                mode == INJECTOR_RATE
                or mode == INJECTOR_RESERVOIR_RATE
                or mode == INJECTOR_BHP
                or mode == INJECTOR_THP
            )
        else:
            known_mode = (
                is_producer_rate_mode(mode) or mode == PRODUCER_BHP or mode == PRODUCER_THP
            )
        if not known_mode:
            outputs.failure_details[row, DETAIL_VALUE] = mode
            return UNKNOWN_CONTROL_MODE
    if inputs.needs_thp[row] == 1:
        has_table = vfps.well_indices[row] >= 0
        has_correlation = wellbores.tags[row] >= 0
        if not (has_table or has_correlation):
            return MISSING_TUBING
        if (
            has_correlation
            and tubing_fluids.well_indices[row] < 0
            and surface_samples.available[row] == 0
        ):
            return MISSING_SURFACE_SAMPLE

    code = check_connection_fluids(row=row, inputs=inputs, fluids=fluids, outputs=outputs)
    if code != RESOLVED:
        return code

    fluid_start = inputs.fluid_starts[row]
    cell = slice_connection_fluids(
        fluids=fluids,
        start=fluid_start,
        stop=fluid_start + count,
    )
    lateral_start = inputs.branch_offsets[row]
    lateral_stop = inputs.branch_offsets[row + 1]
    static_well_indices = inputs.well_indices[start:stop]
    working_well_indices = scratch.well_indices[start:stop]
    working_well_indices[:] = static_well_indices
    connection_pressures = scratch.connection_pressures[start:stop]
    connection_oil_rates = scratch.connection_oil_rates[start:stop]
    connection_water_rates = scratch.connection_water_rates[start:stop]
    connection_gas_rates = scratch.connection_gas_rates[start:stop]
    connection_gas_rates[:] = 0.0
    # A stopped producer counts every component of its stream, whatever it was asked for
    weights = (
        settings.unit_weights
        if (is_stopped and not is_injector)
        else inputs.surface_rate_weights[row]
    )
    workspace = PerforationWorkspace(
        surface_rate_weights=weights,
        well_indices=working_well_indices,  # type: ignore[arg-type]
        static_well_indices=static_well_indices,  # type: ignore[arg-type]
        connection_conductivities=inputs.connection_conductivities[start:stop],  # type: ignore[arg-type]
        d_factor=inputs.d_factors[row],
        allows_crossflow=inputs.crossflow_flags[row] == 1,
        connection_fluids=cell,
        representative_depths=inputs.representative_depths[start:stop],  # type: ignore[arg-type]
        representative_measured_depths=inputs.representative_measured_depths[start:stop],  # type: ignore[arg-type]
        reference_measured_depth=inputs.reference_measured_depths[row],  # type: ignore[arg-type]
        branches=BranchTree(
            branch_indices=inputs.branch_indices[start:stop],  # type: ignore[arg-type]
            branch_numbers=inputs.branch_numbers[lateral_start:lateral_stop],  # type: ignore[arg-type]
            branch_parents=inputs.branch_parents[lateral_start:lateral_stop],  # type: ignore[arg-type]
            junction_measured_depths=inputs.junction_measured_depths[lateral_start:lateral_stop],  # type: ignore[arg-type]
            junction_depths=inputs.junction_depths[lateral_start:lateral_stop],  # type: ignore[arg-type]
        ),
        connection_pressures=connection_pressures,  # type: ignore[arg-type]
        connection_oil_rates=connection_oil_rates,  # type: ignore[arg-type]
        connection_water_rates=connection_water_rates,  # type: ignore[arg-type]
        connection_gas_rates=connection_gas_rates,  # type: ignore[arg-type]
        dissolved_gas_ratios=cell.solution_gas_oil_ratios,
        dissolved_gas_water_ratios=cell.solution_gas_water_ratios,
        vaporized_oil_ratios=cell.vaporized_oil_gas_ratios,
        stb_to_volume_factor=settings.stb_to_volume_factor,
    )
    reference_depth = inputs.reference_depths[row]

    if settings.pressure_kind == HELD_PRESSURE:
        column_scale = 0.0
    elif wellbores.tags[row] >= 0:
        column_scale = wellbores.column_scales[row]
    elif settings.pressure_kind == HYDROSTATIC_PRESSURE:
        column_scale = settings.hydrostatic_scale
    else:
        column_scale = 0.0

    lowest_pressure, highest_pressure = get_reference_pressure_range(
        workspace=workspace, reference_depth=reference_depth, column_scale=column_scale
    )
    if not (math.isfinite(lowest_pressure) and math.isfinite(highest_pressure)):
        return BRACKET_NOT_FINITE
    if is_injector:
        min_pressure = lowest_pressure
        max_pressure = settings.injector_bracket_multiplier * highest_pressure
        relevant_oil, relevant_water, relevant_gas = get_injected_phases(
            phase=inputs.injected_phases[row],
        )
    else:
        min_pressure = settings.producer_bhp_floor
        max_pressure = highest_pressure
        relevant_oil, relevant_water, relevant_gas = True, True, True

    # The column of a well whose tubing is a VFP table or has tubing fluid tables is weighed with
    # what its connections hold, before any solve changes its well indices
    zero_flow_density = 0.0
    if vfps.well_indices[row] >= 0 or tubing_fluids.well_indices[row] >= 0:
        zero_flow_density = compute_well_zero_flow_density(
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
        )

    # The phases the well is solved for once its BHP is known, which are the ones its limits are
    # applied under too.
    if is_stopped:
        target_oil, target_water, target_gas = relevant_oil, relevant_water, relevant_gas
        reservoir_target = is_injector
    elif is_injector and mode != INJECTOR_BHP:
        target_oil, target_water, target_gas = relevant_oil, relevant_water, relevant_gas
        reservoir_target = mode == INJECTOR_RESERVOIR_RATE
    elif is_injector:
        target_oil, target_water, target_gas = relevant_oil, relevant_water, relevant_gas
        reservoir_target = False
    else:
        target_oil, target_water, target_gas = get_quantity_phases(
            quantity=mode,
        )
        reservoir_target = mode == PRODUCER_RESERVOIR_RATE

    # An injector held to a rate takes the solve its search ended on as the well's solution: it is
    # the one the target was matched with, and a fresh solve at a pressure on a jump in the rate
    # need not settle.
    searched = FixedPointResult(
        converged=False,
        previous_total_rate=0.0,
        total_rate=0.0,
        oil_rate=0.0,
        water_rate=0.0,
        gas_rate=0.0,
        surface_oil_rate=0.0,
        surface_water_rate=0.0,
        surface_gas_rate=0.0,
    )
    takes_search = False
    held_at_limit = False
    forced_row = UNSET_INT
    # Every branch below sets the pressure the well is solved at; this is the type it has in each
    bhp = inputs.target_bhps[row]
    if is_stopped:
        # No flow in total: a rate search with a target of zero, matched in surface volume of every
        # component for a producer, and in reservoir volume of the injected phase for an injector.
        # The well is then solved again at the pressure found.
        stopped_search = bisect_at(
            settings=settings,
            wellbores=wellbores,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            relevant_oil=target_oil,
            relevant_water=target_water,
            relevant_gas=target_gas,
            is_injector=is_injector,
            target=0.0,
            low=min_pressure,
            high=max_pressure,
            reservoir_condition=reservoir_target,
        )
        if not stopped_search.result.converged:
            record_unsettled(
                outputs=outputs,
                row=row,
                pressure=stopped_search.bhp,
                result=stopped_search.result,
                settings=settings,
            )
            return NOT_CONVERGED
        bhp = stopped_search.bhp
    elif (is_injector and mode == INJECTOR_BHP) or (not is_injector and mode == PRODUCER_BHP):
        bhp = inputs.target_bhps[row]
    elif (is_injector and mode == INJECTOR_THP) or (not is_injector and mode == PRODUCER_THP):
        thp_code, bhp = bisect_thp(
            settings=settings,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            outputs=outputs,
            reference_depth=reference_depth,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            target=inputs.target_thps[row],
            low=min_pressure,
            high=max_pressure,
            zero_flow_density=zero_flow_density,
        )
        if thp_code != RESOLVED:
            return thp_code
    else:
        # A well held to its only BHP limit at the last solve is tried at the limit first: if its
        # target is out of reach there, the limit holds again and no search is needed. Otherwise
        # the search starts from the last pressure, and is bisected as ever if that misses.
        target_rate = inputs.target_rates[row]
        held_row, held_bound = UNSET_INT, math.nan
        if not cold:
            held_row, held_bound = get_held_bhp_limit(
                inputs=inputs,
                row=row,
                previous_row=outputs.active_limit_rows[row],
                is_injector=is_injector,
            )
        searched_near = False
        if (
            target_rate != 0.0
            and held_row != UNSET_INT
            and min_pressure < held_bound < max_pressure
        ):
            probe_at_limit = solve_at(
                settings=settings,
                wellbores=wellbores,
                tubing_fluids=tubing_fluids,
                row=row,
                workspace=workspace,
                reference_depth=reference_depth,
                reference_pressure=held_bound,
                relevant_oil=target_oil,
                relevant_water=target_water,
                relevant_gas=target_gas,
                is_injector=is_injector,
            )
            if probe_at_limit.converged:
                limit_value = get_search_value(
                    result=probe_at_limit,
                    weights=workspace.surface_rate_weights,
                    reservoir_condition=reservoir_target,
                )
                limit_gap = limit_value - target_rate
                if math.isfinite(limit_gap) and limit_gap < -get_rate_band(
                    rate_tolerance=settings.tolerance, target=target_rate, scale=0.0
                ):
                    held_at_limit = True
                    bhp = held_bound
                    forced_row = held_row
        if not held_at_limit and not cold:
            searched_near, near_bhp, near_result = search_rate_near(
                settings=settings,
                wellbores=wellbores,
                tubing_fluids=tubing_fluids,
                row=row,
                workspace=workspace,
                reference_depth=reference_depth,
                relevant_oil=target_oil,
                relevant_water=target_water,
                relevant_gas=target_gas,
                is_injector=is_injector,
                target=target_rate,
                low=min_pressure,
                high=max_pressure,
                reservoir_condition=reservoir_target,
                start=outputs.bhps[row],
            )
            if searched_near:
                bhp = near_bhp
                searched = near_result
                takes_search = is_injector
            else:
                # The trials above must not shape the search that follows
                workspace.well_indices[:] = workspace.static_well_indices
        if not held_at_limit and not searched_near:
            bisected = bisect_at(
                settings=settings,
                wellbores=wellbores,
                tubing_fluids=tubing_fluids,
                row=row,
                workspace=workspace,
                reference_depth=reference_depth,
                relevant_oil=target_oil,
                relevant_water=target_water,
                relevant_gas=target_gas,
                is_injector=is_injector,
                target=target_rate,
                low=min_pressure,
                high=max_pressure,
                reservoir_condition=reservoir_target,
            )
            if not bisected.result.converged:
                record_unsettled(
                    outputs=outputs,
                    row=row,
                    pressure=bisected.bhp,
                    result=bisected.result,
                    settings=settings,
                )
                return NOT_CONVERGED
            bhp = bisected.bhp
            searched = bisected.result
            takes_search = is_injector

    if takes_search:
        result = searched
    else:
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=bhp,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
    if not result.converged:
        record_unsettled(outputs=outputs, row=row, pressure=bhp, result=result, settings=settings)
        return NOT_CONVERGED

    rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
    surface_rates = PhaseValues(
        oil=result.surface_oil_rate,
        water=result.surface_water_rate,
        gas=result.surface_gas_rate,
    )

    # Limits, as `apply_limits` applies them. A stopped well has none: it flows nothing.
    limits = CompiledLimits(
        well_offsets=inputs.limit_well_offsets,
        kinds=inputs.limit_kinds,
        quantities=inputs.limit_quantities,
        min_values=inputs.limit_min_values,
        max_values=inputs.limit_max_values,
        workover_actions=inputs.limit_workover_actions,
        end_run_flags=inputs.limit_end_run_flags,
    )
    limits_end = limits.well_offsets[row + 1]
    limits_start = limits_end if is_stopped else limits.well_offsets[row]
    has_bound = False
    for limit_row in range(limits_start, limits_end):
        if limits.kinds[limit_row] != LIMIT_ECONOMIC:
            has_bound = True
    nominal_oil = scratch.nominal_oil_rates[start:stop]
    nominal_water = scratch.nominal_water_rates[start:stop]
    nominal_gas = scratch.nominal_gas_rates[start:stop]
    nominal_pressures = scratch.nominal_pressures[start:stop]
    if has_bound:
        nominal_oil[:] = workspace.connection_oil_rates
        nominal_water[:] = workspace.connection_water_rates
        nominal_gas[:] = workspace.connection_gas_rates
        nominal_pressures[:] = workspace.connection_pressures

    governing_bhp = bhp
    governing_row = forced_row
    found = held_at_limit
    for limit_row in range(limits_end if held_at_limit else limits_start, limits_end):
        kind = limits.kinds[limit_row]
        if kind == LIMIT_ECONOMIC:
            continue
        if (
            kind != LIMIT_RATE
            and math.isnan(limits.min_values[limit_row])
            and math.isnan(limits.max_values[limit_row])
        ):
            # A row the schedule has not filled in yet
            continue

        bound = bhp
        violated = False
        if kind == LIMIT_BHP:
            violated, bound = find_bhp_bound(
                min_value=limits.min_values[limit_row],
                max_value=limits.max_values[limit_row],
                bhp=bhp,
                is_injector=is_injector,
            )
        elif kind == LIMIT_THP:
            if not has_finite_rates(result=result):
                return NON_FINITE_RATE
            current_thp = compute_thp(
                wellbores=wellbores,
                surface_samples=surface_samples,
                vfps=vfps,
                tubing_fluids=tubing_fluids,
                row=row,
                reference_depth=reference_depth,
                reference_pressure=bhp,
                rates=PhaseValues(
                    oil=float(rates.oil), water=float(rates.water), gas=float(rates.gas)
                ),
                surface_rates=PhaseValues(
                    oil=float(surface_rates.oil),
                    water=float(surface_rates.water),
                    gas=float(surface_rates.gas),
                ),
                is_injector=is_injector,
                fluids=cell,
                connection_oil_rates=nominal_oil,  # type: ignore[arg-type]
                connection_water_rates=nominal_water,  # type: ignore[arg-type]
                connection_gas_rates=nominal_gas,  # type: ignore[arg-type]
                zero_flow_density=zero_flow_density,
            )
            if not math.isfinite(current_thp) and wellbores.tags[row] >= 0:
                return classify_thp_failure(
                    wellbores=wellbores,
                    surface_samples=surface_samples,
                    tubing_fluids=tubing_fluids,
                    row=row,
                    rates=PhaseValues(
                        oil=float(rates.oil), water=float(rates.water), gas=float(rates.gas)
                    ),
                    zero_flow_density=zero_flow_density,
                )
            if math.isnan(current_thp):
                record_vfp_lookup(
                    vfps=vfps,
                    outputs=outputs,
                    row=row,
                    surface_oil_rate=surface_rates.oil,
                    surface_water_rate=surface_rates.water,
                    surface_gas_rate=surface_rates.gas,
                )
                return OUTSIDE_VFP_TABLE
            if is_injector:
                limit_value = limits.max_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp > limit_value
            else:
                limit_value = limits.min_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp < limit_value
            if violated:
                thp_code, bound = bisect_thp(
                    settings=settings,
                    wellbores=wellbores,
                    surface_samples=surface_samples,
                    vfps=vfps,
                    tubing_fluids=tubing_fluids,
                    row=row,
                    workspace=workspace,
                    outputs=outputs,
                    reference_depth=reference_depth,
                    relevant_oil=relevant_oil,
                    relevant_water=relevant_water,
                    relevant_gas=relevant_gas,
                    is_injector=is_injector,
                    target=limit_value,
                    low=min_pressure,
                    high=max_pressure,
                    zero_flow_density=zero_flow_density,
                )
                if thp_code != RESOLVED:
                    return thp_code
        elif kind == LIMIT_RATE:
            quantity = limits.quantities[limit_row]
            limit_oil, limit_water, limit_gas = get_quantity_phases(
                quantity=quantity,
            )
            reservoir_quantity = quantity == RESERVOIR_QUANTITY
            probe = solve_at(
                settings=settings,
                wellbores=wellbores,
                tubing_fluids=tubing_fluids,
                row=row,
                workspace=workspace,
                reference_depth=reference_depth,
                reference_pressure=bhp,
                relevant_oil=limit_oil,
                relevant_water=limit_water,
                relevant_gas=limit_gas,
                is_injector=is_injector,
            )
            if not probe.converged:
                record_unsettled(
                    outputs=outputs, row=row, pressure=bhp, result=probe, settings=settings
                )
                return NOT_CONVERGED

            if reservoir_quantity:
                current_rate = probe.oil_rate + probe.water_rate + probe.gas_rate
            else:
                current_rate = (
                    probe.surface_oil_rate + probe.surface_water_rate + probe.surface_gas_rate
                )

            if current_rate > limits.max_values[limit_row]:
                bisected = bisect_at(
                    settings=settings,
                    wellbores=wellbores,
                    tubing_fluids=tubing_fluids,
                    row=row,
                    workspace=workspace,
                    reference_depth=reference_depth,
                    relevant_oil=limit_oil,
                    relevant_water=limit_water,
                    relevant_gas=limit_gas,
                    is_injector=is_injector,
                    target=limits.max_values[limit_row],
                    low=min_pressure,
                    high=max_pressure,
                    reservoir_condition=reservoir_quantity,
                )
                if not bisected.result.converged:
                    record_unsettled(
                        outputs=outputs,
                        row=row,
                        pressure=bisected.bhp,
                        result=bisected.result,
                        settings=settings,
                    )
                    return NOT_CONVERGED

                bound, violated = bisected.bhp, True

        if violated:
            if not found:
                governing_bhp, governing_row, found = bound, limit_row, True
            elif is_injector and bound < governing_bhp:
                governing_bhp, governing_row = bound, limit_row
            elif (not is_injector) and bound > governing_bhp:
                governing_bhp, governing_row = bound, limit_row

    if not found:
        if has_bound:
            workspace.connection_oil_rates[:] = nominal_oil
            workspace.connection_water_rates[:] = nominal_water
            workspace.connection_gas_rates[:] = nominal_gas
            workspace.connection_pressures[:] = nominal_pressures
    else:
        bhp = governing_bhp
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=bhp,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
        if not result.converged:
            record_unsettled(
                outputs=outputs, row=row, pressure=bhp, result=result, settings=settings
            )
            return NOT_CONVERGED

        rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
        surface_rates = PhaseValues(
            oil=result.surface_oil_rate,
            water=result.surface_water_rate,
            gas=result.surface_gas_rate,
        )

    economic_row = UNSET_INT
    if settings.enforce_economic_limits and not is_stopped:
        economic_row = check_economic_violation(
            limits=limits,
            limits_start=limits_start,
            limits_end=limits_end,
            rates=surface_rates,
            skip_unenforced=True,
        )
    shut_in = economic_row != UNSET_INT
    if shut_in:
        governing_row = economic_row

    reported_oil, reported_water, reported_gas = rates.oil, rates.water, rates.gas
    reported_surface_oil = surface_rates.oil
    reported_surface_water = surface_rates.water
    reported_surface_gas = surface_rates.gas
    if shut_in:
        reported_oil, reported_water, reported_gas = 0.0, 0.0, 0.0
        reported_surface_oil, reported_surface_water, reported_surface_gas = 0.0, 0.0, 0.0
    elif is_injector and workspace.allows_crossflow:
        if (
            (workspace.connection_oil_rates < 0.0).any()
            or (workspace.connection_water_rates < 0.0).any()
            or (workspace.connection_gas_rates < 0.0).any()
        ):
            summed, summed_surface = sum_connection_rates(
                workspace=workspace,
                is_injector=True,
            )
            reported_oil, reported_water, reported_gas = summed.oil, summed.water, summed.gas
            reported_surface_oil = summed_surface.oil
            reported_surface_water = summed_surface.water
            reported_surface_gas = summed_surface.gas

    # What was found must be finite before any of it is written
    if not (
        math.isfinite(bhp)
        and math.isfinite(reported_oil)
        and math.isfinite(reported_water)
        and math.isfinite(reported_gas)
        and math.isfinite(reported_surface_oil)
        and math.isfinite(reported_surface_water)
        and math.isfinite(reported_surface_gas)
    ):
        outputs.failure_details[row, DETAIL_PRESSURE] = bhp
        return NON_FINITE_RATE if math.isfinite(bhp) else NON_FINITE_PRESSURE
    for index in range(count):
        if not (
            math.isfinite(workspace.connection_pressures[index])
            and math.isfinite(workspace.connection_oil_rates[index])
            and math.isfinite(workspace.connection_water_rates[index])
            and math.isfinite(workspace.connection_gas_rates[index])
        ):
            outputs.failure_places[row] = inputs.flowing_rows[start + index]
            return NON_FINITE_RATE

    notice = 0
    thp_value = outputs.thps[row]
    if inputs.reports_thp[row] == 1:
        # What the tubing carries: nothing, if an economic limit shut the well in
        thp_connection_oil = workspace.connection_oil_rates
        thp_connection_water = workspace.connection_water_rates
        thp_connection_gas = workspace.connection_gas_rates
        if shut_in:
            thp_oil, thp_water, thp_gas = 0.0, 0.0, 0.0
            thp_surface_oil, thp_surface_water, thp_surface_gas = 0.0, 0.0, 0.0
            nominal_oil[:] = 0.0
            nominal_water[:] = 0.0
            nominal_gas[:] = 0.0
            thp_connection_oil = nominal_oil
            thp_connection_water = nominal_water
            thp_connection_gas = nominal_gas
        else:
            thp_oil, thp_water, thp_gas = rates.oil, rates.water, rates.gas
            thp_surface_oil = surface_rates.oil
            thp_surface_water = surface_rates.water
            thp_surface_gas = surface_rates.gas

        # A pressure that cannot be found is reported as `NaN`, whatever the reason
        thp_value = compute_thp(
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            row=row,
            reference_depth=reference_depth,
            reference_pressure=bhp,
            rates=PhaseValues(oil=thp_oil, water=thp_water, gas=thp_gas),
            surface_rates=PhaseValues(
                oil=thp_surface_oil, water=thp_surface_water, gas=thp_surface_gas
            ),
            is_injector=is_injector,
            fluids=cell,
            connection_oil_rates=thp_connection_oil,  # type: ignore[arg-type]
            connection_water_rates=thp_connection_water,  # type: ignore[arg-type]
            connection_gas_rates=thp_connection_gas,  # type: ignore[arg-type]
            zero_flow_density=zero_flow_density,
        )
        if not math.isfinite(thp_value):
            thp_value = math.nan
            notice |= NOTICE_THP_UNAVAILABLE

    # What the user is told about: a target the well did not reach
    if not shut_in and governing_row == UNSET_INT:
        if not is_stopped:
            achieved = get_achieved_rate(
                row=row,
                inputs=inputs,
                rates=PhaseValues(oil=reported_oil, water=reported_water, gas=reported_gas),
                surface_rates=PhaseValues(
                    oil=reported_surface_oil,
                    water=reported_surface_water,
                    gas=reported_surface_gas,
                ),
            )
            if (
                math.isfinite(achieved)
                and target_rate_now != 0.0
                and abs(achieved - target_rate_now) / max(abs(target_rate_now), 1.0)
                > settings.rate_warning_tolerance
            ):
                notice |= NOTICE_RATE_TARGET_MISSED
        thp_target = inputs.target_thps[row]
        if (
            (is_injector and mode == INJECTOR_THP) or ((not is_injector) and mode == PRODUCER_THP)
        ) and (
            math.isfinite(thp_value)
            and thp_target > 0.0
            and abs(thp_value - thp_target) / thp_target > settings.thp_warning_tolerance
        ):
            notice |= NOTICE_THP_TARGET_MISSED

    outputs.thps[row] = thp_value
    outputs.bhps[row] = bhp
    outputs.oil_rates[row] = reported_oil
    outputs.water_rates[row] = reported_water
    outputs.gas_rates[row] = reported_gas
    outputs.surface_oil_rates[row] = reported_surface_oil
    outputs.surface_water_rates[row] = reported_surface_water
    outputs.surface_gas_rates[row] = reported_surface_gas
    outputs.active_limit_rows[row] = governing_row
    if settings.enforce_economic_limits:
        outputs.economic_shutins[row] = 1 if shut_in else 0
    if shut_in:
        workspace.connection_oil_rates[:] = 0.0
        workspace.connection_water_rates[:] = 0.0
        workspace.connection_gas_rates[:] = 0.0

    # The well's connections that are not flowing carry no pressure and no rate
    outputs.connection_pressures[full_start:full_stop] = math.nan
    outputs.connection_oil_rates[full_start:full_stop] = 0.0
    outputs.connection_water_rates[full_start:full_stop] = 0.0
    outputs.connection_gas_rates[full_start:full_stop] = 0.0
    for index in range(count):
        target = inputs.flowing_rows[start + index]
        outputs.connection_pressures[target] = workspace.connection_pressures[index]
        outputs.connection_oil_rates[target] = workspace.connection_oil_rates[index]
        outputs.connection_water_rates[target] = workspace.connection_water_rates[index]
        outputs.connection_gas_rates[target] = workspace.connection_gas_rates[index]
    outputs.notices[row] = notice
    return RESOLVED


@numba.njit(cache=True, error_model="numpy")
def attempt_resolution(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    scratch: CompiledScratch,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
    cold: Boolean,
) -> Integer:
    """
    Makes one attempt at resolving a well, with its failure numbers cleared first, and turns an
    exception a kernel should not have raised into a code, so that it costs this well its solve
    and no other well in the pass.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param scratch: The buffers the wells work in.
    :param outputs: Where the result is written, and the numbers of a failure.
    :param settings: Numbers shared by every well.
    :param cold: Whether to search for a rate target from the bracket.
    :returns: What `resolve_well_once` gives, or `UNEXPECTED_FAILURE`.
    """
    outputs.failure_places[row] = -1
    outputs.notices[row] = 0
    for column in range(outputs.failure_details.shape[1]):
        outputs.failure_details[row, column] = 0.0
    code = UNEXPECTED_FAILURE
    try:
        code = resolve_well_once(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            fluids=fluids,
            scratch=scratch,
            outputs=outputs,
            settings=settings,
            cold=cold,
        )
    except Exception:
        code = UNEXPECTED_FAILURE
    return code


@numba.njit(cache=True, error_model="numpy")
def resolve_well(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    scratch: CompiledScratch,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
    relaxed_settings: CompiledSettings,
    cold: Boolean,
) -> Integer:
    """
    Resolves one well. A well whose connection pressures and rates do not settle is solved again
    from the bracket at the same tolerance, and then at the looser one if there is one, before it
    is given up.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param scratch: The buffers the wells work in.
    :param outputs: Where the result is written, and the numbers of a failure.
    :param settings: Numbers shared by every well, with the strict tolerance.
    :param relaxed_settings: The same with the relaxed tolerance.
    :param cold: Whether the first attempt searches from the bracket too, as a well that has no
        last pressure to start from does.
    :returns: `RESOLVED`, `SHUT`, or the code of the failure. It is also written to `statuses`.
    """
    code = attempt_resolution(
        row=row,
        inputs=inputs,
        wellbores=wellbores,
        surface_samples=surface_samples,
        vfps=vfps,
        tubing_fluids=tubing_fluids,
        fluids=fluids,
        scratch=scratch,
        outputs=outputs,
        settings=settings,
        cold=cold,
    )
    if code == NOT_CONVERGED:
        if not cold:
            code = attempt_resolution(
                row=row,
                inputs=inputs,
                wellbores=wellbores,
                surface_samples=surface_samples,
                vfps=vfps,
                tubing_fluids=tubing_fluids,
                fluids=fluids,
                scratch=scratch,
                outputs=outputs,
                settings=settings,
                cold=True,
            )
        if code == NOT_CONVERGED and relaxed_settings.tolerance > settings.tolerance:
            code = attempt_resolution(
                row=row,
                inputs=inputs,
                wellbores=wellbores,
                surface_samples=surface_samples,
                vfps=vfps,
                tubing_fluids=tubing_fluids,
                fluids=fluids,
                scratch=scratch,
                outputs=outputs,
                settings=relaxed_settings,
                cold=True,
            )
    outputs.statuses[row] = code
    return code


@numba.njit(cache=True, parallel=True, nogil=True, error_model="numpy")
def resolve_wells_kernel(
    rows: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    scratch: CompiledScratch,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
    relaxed_settings: CompiledSettings,
    cold: Boolean,
) -> None:
    """
    Resolves the wells in `rows`, in parallel, each as `resolve_well` does. Each well works in its
    own slice of the buffers and writes only its own rows, so no well sees another.

    :param rows: The rows of the wells to resolve.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param scratch: The buffers the wells work in.
    :param outputs: Where the results are written, and the status of each well.
    :param settings: Numbers shared by every well, with the strict tolerance.
    :param relaxed_settings: The same with the relaxed tolerance.
    :param cold: Whether to search every rate target from the bracket.
    """
    for index in numba.prange(len(rows)):
        resolve_well(
            row=rows[index],
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            fluids=fluids,
            scratch=scratch,
            outputs=outputs,
            settings=settings,
            relaxed_settings=relaxed_settings,
            cold=cold,
        )


def describe_well_failure(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
) -> typing.Callable[[Integer], str]:
    """
    Gives the function that starts the message of a well's failure: its name and the control it
    was resolved under.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace, whose group allocation is read.
    :returns: A function from a well's row to its text, ending in `": "`.
    """

    def describe(well_row: Integer) -> str:
        return (
            f"Well {compiled_system.names[well_row]!r}, "
            f"{describe_well_control(compiled_system=compiled_system, workspace=workspace, well_row=well_row)}: "
        )

    return describe


def raise_stop_simulation(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    rows: IntArray[OneDimension],
) -> None:
    """
    Raises if a well of a pass breached an economic limit that is flagged to end the run.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace the pass wrote.
    :param rows: The wells of the pass.
    :raises StopSimulation: Naming the first such well, in the order of `rows`.
    """
    shut = (workspace.statuses[rows] == RESOLVED) & (workspace.economic_shutins[rows] != 0)
    if not shut.any():
        return

    end_run_flags = compiled_system.controls.limits.end_run_flags
    for row in rows[shut]:
        if end_run_flags[workspace.active_limit_rows[row]]:
            raise StopSimulation(
                f"Well {compiled_system.names[row]!r} breached an economic limit "
                "flagged to end the run."
            )


def raise_failures(
    *,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: IntArray[OneDimension],
    describe: typing.Callable[[Integer], str],
) -> None:
    """
    Raises the first failure of a pass, naming the others, if any well failed.

    :param workspace: The wells workspace the pass wrote.
    :param wells_pass: The pass, whose VFP tables give the number a failure names.
    :param rows: The wells of the pass, in the order the first failure is chosen in.
    :param describe: Given a well's row, the text its message starts with.
    :raises BORESError: The exception of the first failure, of the class its code gives.
    """
    if not (workspace.statuses[rows] >= FIRST_FAILURE_CODE).any():
        return

    details = workspace.failure_details
    for row in rows:
        code = int(workspace.statuses[row])
        table = wells_pass.selection.vfp_tables[row]
        if code in (OUTSIDE_VFP_TABLE, TOO_FEW_THPS, MISSING_VFP_TABLE) and table is not None:
            details[row, DETAIL_VFP_TABLE] = table.table_number
    raise_well_failures(statuses=workspace.statuses, rows=rows, details=details, describe=describe)


def report_notices(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: IntArray[OneDimension],
) -> None:
    """
    Tells the user what a pass found that is not a failure: a rate or tubing head pressure target a
    well did not reach, and a VFP table looked up outside its axes.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace the pass wrote.
    :param wells_pass: The pass.
    :param rows: The wells of the pass.
    """
    controls = compiled_system.controls
    inputs = wells_pass.inputs
    names = compiled_system.names
    flagged = rows[workspace.notices[rows] != 0]
    for row in flagged:
        notices = int(workspace.notices[row])
        if notices & NOTICE_RATE_TARGET_MISSED:
            achieved_rate = get_rate_target_value(
                control_mode=inputs.control_modes[row],  # type: ignore[arg-type]
                is_injector=inputs.well_kinds[row] == INJECTOR_KIND,
                injected_phase=controls.injected_phases[row],  # type: ignore[arg-type]
                rates=PhaseValues(
                    oil=workspace.oil_rates[row],  # type: ignore[arg-type]
                    water=workspace.water_rates[row],  # type: ignore[arg-type]
                    gas=workspace.gas_rates[row],  # type: ignore[arg-type]
                ),
                surface_rates=PhaseValues(
                    oil=workspace.surface_oil_rates[row],  # type: ignore[arg-type]
                    water=workspace.surface_water_rates[row],  # type: ignore[arg-type]
                    gas=workspace.surface_gas_rates[row],  # type: ignore[arg-type]
                ),
                surface_rate_weights=controls.surface_rate_weights[row],  # type: ignore[arg-type]
            )
            if achieved_rate is not None:
                warn_if_rate_target_missed(
                    well_name=names[row],
                    target_rate=inputs.target_rates[row],  # type: ignore[arg-type]
                    achieved_rate=achieved_rate,
                )
        if notices & NOTICE_THP_TARGET_MISSED:
            warn_if_thp_target_missed(
                well_name=names[row],
                target_thp=inputs.target_thps[row],  # type: ignore[arg-type]
                achieved_thp=workspace.thps[row],  # type: ignore[arg-type]
            )

    in_pass = np.zeros(len(names), dtype=np.bool_)
    in_pass[rows] = True
    for row, table in wells_pass.selection.plan.warning_tables:
        if not in_pass[row] or workspace.statuses[row] != RESOLVED:
            continue

        thp = workspace.thps[row]
        if not math.isfinite(thp):
            continue

        lookup = table.get_lookup_variables(
            oil_rate=workspace.surface_oil_rates[row],
            water_rate=workspace.surface_water_rates[row],
            gas_rate=workspace.surface_gas_rates[row],
        )
        if table.warn_if_extrapolated(
            flow_rate=lookup.flow_rate,
            thp=thp,
            water_fraction=lookup.water_fraction,
            gas_fraction=lookup.gas_fraction,
            artificial_lift_quantity=controls.artificial_lift_quantities[row],
        ):
            workspace.notices[row] |= NOTICE_TABLE_EXTRAPOLATED


def resolve_pass(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: typing.Sequence[Integer] | IntArray[OneDimension] | None = None,
    cold: Boolean = False,
    describe: typing.Callable[[Integer], str] | None = None,
) -> None:
    """
    Resolves wells of a pass, all of them or the ones given, in one compiled call across threads.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param wells_pass: The pass, `build_well_pass`.
    :param rows: The wells to resolve, all that the pass took if not given. A well the pass did not
        take is not resolved.
    :param cold: Whether every rate target is searched from the bracket, without trying the
        pressure the well was last at. A well that is solved again after its target moved is.
    :param describe: Given a well's row, the text the message of its failure starts with. The
        well's name and control if not given.
    :raises StopSimulation: If a well breached an economic limit flagged to end the run.
    :raises BORESError: The exception of the first well that failed, with the others named.
    """
    if rows is None:
        workspace.statuses[:] = NOT_ATTEMPTED
        workspace.notices[:] = 0
        taken = np.asarray(wells_pass.selection.taken, dtype=np.int64)
    else:
        taken = np.asarray(rows, dtype=np.int64)
    if taken.size:
        spec = wells_pass.spec
        kernel_rows = order_wells_for_threads(
            rows=taken,  # type: ignore[arg-type]
            relative_costs=wells_pass.relative_costs[taken],  # type: ignore[arg-type]
            thread_count=numba.get_num_threads(),
            chunk_size=spec.parallel_chunk_size,
        )
        with parallel_chunks(chunk_size=spec.parallel_chunk_size):
            resolve_wells_kernel(
                rows=kernel_rows,
                inputs=wells_pass.inputs,
                wellbores=wells_pass.wellbores,
                surface_samples=wells_pass.surface_samples,
                vfps=wells_pass.vfps,
                tubing_fluids=wells_pass.tubing_fluids,
                fluids=wells_pass.fluids,
                scratch=wells_pass.scratch,
                outputs=wells_pass.outputs,
                settings=wells_pass.settings,
                relaxed_settings=wells_pass.relaxed_settings,
                cold=cold,
            )

    taken_rows = taken
    raise_stop_simulation(compiled_system=compiled_system, workspace=workspace, rows=taken_rows)  # type: ignore[arg-type]
    raise_failures(
        workspace=workspace,
        wells_pass=wells_pass,
        rows=taken_rows,  # type: ignore[arg-type]
        describe=describe
        or describe_well_failure(compiled_system=compiled_system, workspace=workspace),
    )
    if workspace.notices[taken_rows].any() or wells_pass.selection.plan.warning_tables:
        report_notices(
            compiled_system=compiled_system,
            workspace=workspace,
            wells_pass=wells_pass,
            rows=taken_rows,  # type: ignore[arg-type]
        )


def resolve_group_members(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: typing.Sequence[Integer] | IntArray[OneDimension],
) -> None:
    """
    Resolves the members of a group again, after their targets moved, in one compiled call. Each is
    searched from the bracket, as a well with no last pressure to start from is.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param wells_pass: The pass the wells were resolved in. Its controls and targets are brought up
        to the group's allocation first.
    :param rows: The members to resolve.
    :raises StopSimulation: If a member breached an economic limit flagged to end the run.
    :raises BORESError: The exception of the first member that failed, naming it.
    """
    refresh_well_targets(
        compiled_system=compiled_system, workspace=workspace, wells_pass=wells_pass
    )
    names = compiled_system.names
    resolve_pass(
        compiled_system=compiled_system,
        workspace=workspace,
        wells_pass=wells_pass,
        rows=rows,
        cold=True,
        describe=lambda well_row: f"Well {names[well_row]!r}: ",
    )


def resolve_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None = None,
    surface_samples: CompiledSurfaceSamples | None = None,
    stacked_fluids: tuple[ConnectionFluids, IntArray[OneDimension]] | None = None,
    plan_cache: dict[str, typing.Any] | None = None,
    cold: Boolean = False,
) -> WellPass:
    """
    Resolves every well in effect in one compiled pass over all of them, in parallel.

    A well that is open is solved for its control, or for no flow in total if it is stopped or its
    control holds it to a rate of zero, and one that is shut or has no connection that flows is
    recorded as shut. A well whose connection pressures and rates do not settle is solved again
    from the bracket, and then at the relaxed tolerance, before it is given up.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param spec: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_connection_fluids: Given a well row, its flowing connections' conditions. Not called
        when `stacked_fluids` is given.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any. Not called
        when `surface_samples` is given.
    :param surface_samples: The surface samples of every well already as arrays.
    :param stacked_fluids: The connection fluids of every well already in one array per property,
        well after well, and where each well's begin, in the compute precision.
    :param plan_cache: Where the plan of the wells is kept between calls.
    :param cold: Whether every rate target is searched from the bracket.
    :returns: The pass, for what is done with the wells after: their groups and their derivatives.
    :raises StopSimulation: If a well breached an economic limit flagged to end the run.
    :raises ValidationError: If a well cannot be resolved, or is given other connections than the
        ones that flow.
    :raises WellConvergenceError: If a well's solve does not settle or is not finite.
    """
    wells_pass = build_well_pass(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_connection_fluids=get_connection_fluids,
        get_surface_sample=get_surface_sample,
        surface_samples=surface_samples,
        stacked_fluids=stacked_fluids,
        plan_cache=plan_cache,
    )
    resolve_pass(
        compiled_system=compiled_system,
        workspace=workspace,
        wells_pass=wells_pass,
        cold=cold,
    )
    return wells_pass
