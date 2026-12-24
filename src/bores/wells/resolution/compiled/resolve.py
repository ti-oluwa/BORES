"""
The compiled resolution of many wells, spread across threads.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import StopSimulation, ValidationError
from bores.precision import get_compute_dtype
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.compile import (
    UNSET_INT,
    CompiledLimits,
    CompiledWellSystem,
)
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    FAILED,
    GRAY,
    HAGEDORN_BROWN,
    HELD_PRESSURE,
    HOMOGENEOUS,
    HYDROSTATIC_PRESSURE,
    INJECTOR_BHP,
    INJECTOR_KIND,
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
    RESOLVED,
    get_injected_phases,
    get_quantity_phases,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    build_compiled_surface_samples,
    build_settings,
    build_well_outputs,
    slice_connection_fluids,
    stack_connection_fluids,
)
from bores.wells.resolution.compiled.plan import (
    build_well_inputs,
    get_compiled_tubing_fluids,
    get_compiled_vfps,
    get_compiled_wellbores,
    order_wells_for_threads,
    select_wells,
)
from bores.wells.resolution.compiled.tubing import (
    compute_thp,
    compute_well_zero_flow_density,
    get_tubing_fluid_table,
)
from bores.wells.resolution.engine import get_rate_target_value, warn_if_rate_target_missed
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
from bores.wells.workspace import (
    PerforationWorkspace,
    WellsWorkspace,
    sum_connection_rates,
)


@numba.njit(cache=True)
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


@numba.njit(cache=True)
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


@numba.njit(cache=True)
def bisect_thp(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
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
    zero_flow_density: Number,
) -> tuple[bool, Number]:
    """
    Finds the bottom-hole pressure that gives a well a target tubing head pressure. Like its
    counterpart for a single well it stops at the iteration limit with the last pressure it
    tried, but reports a solve that did not converge.

    A trial far from the answer can flow at a rate well outside a VFP table, where its
    extrapolated pressure no longer rises with the tubing head pressure. That is a rate too high
    for the pressure, which a producer answers with a higher pressure and an injector with a
    lower one. An answer that stays outside the table is reported as not converged.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row. It must have a VFP table or a way to evaluate a tubing head
        pressure.
    :param workspace: The well's perforation workspace.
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
    :returns: Whether every solve converged, and the bottom-hole pressure.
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
            return False, pressure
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
        if math.isnan(value) and wellbores.tags[row] < 0:
            is_outside_table = True
            gap = 1.0 if is_injector else -1.0
        else:
            is_outside_table = False
            gap = value - target
            if abs(gap) <= settings.tolerance * max(abs(target), 1.0):
                break
        bracket = narrow_bracket(
            bracket=bracket, trial=pressure, gap=gap, increases_with_pressure=True
        )
    return not is_outside_table, pressure


WARM_RATE_TRIALS = 3
"""The most solves a rate search that starts at the last pressure may make before it gives up."""

WARM_RATE_TOLERANCE = 1e-6
"""
The widest relative band a rate found from the last pressure may be off its target. A looser
tolerance of the wells lets such a search stop wherever the last pressure happened to lie, which
moves the rate from one Newton iteration to the next by that much and stalls the iteration.
"""


@numba.njit(cache=True)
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


@numba.njit(cache=True)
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


@numba.njit(cache=True)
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


@numba.njit(cache=True)
def resolve_well(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
) -> Integer:
    """
    Resolves one well that is open and under BHP, rate or THP control, as `resolve_well_control`
    does, and writes the result into `outputs`.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param outputs: Where the result is written.
    :param settings: Numbers shared by every well.
    :returns: `RESOLVED`, or `FAILED` if a solve did not converge.
    """
    full_start = inputs.perforation_offsets[row]
    full_stop = inputs.perforation_offsets[row + 1]
    start = inputs.flowing_offsets[row]
    stop = inputs.flowing_offsets[row + 1]
    count = stop - start
    fluid_start = inputs.fluid_starts[row]
    cell = slice_connection_fluids(
        fluids=fluids,
        start=fluid_start,
        stop=fluid_start + count,
    )
    lateral_start = inputs.branch_offsets[row]
    lateral_stop = inputs.branch_offsets[row + 1]
    static_well_indices = inputs.well_indices[start:stop]
    working_well_indices = np.empty(count, dtype=static_well_indices.dtype)
    working_well_indices[:] = static_well_indices
    result_dtype = outputs.connection_oil_rates.dtype
    connection_pressures = np.empty(count, dtype=result_dtype)
    connection_oil_rates = np.empty(count, dtype=result_dtype)
    connection_water_rates = np.empty(count, dtype=result_dtype)
    connection_gas_rates = np.zeros(count, dtype=result_dtype)
    workspace = PerforationWorkspace(
        surface_rate_weights=inputs.surface_rate_weights[row],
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
    is_injector = inputs.well_kinds[row] == INJECTOR_KIND
    mode = inputs.control_modes[row]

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
    if is_injector and mode != INJECTOR_BHP:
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
    if (is_injector and mode == INJECTOR_BHP) or (not is_injector and mode == PRODUCER_BHP):
        bhp = inputs.target_bhps[row]
    elif (is_injector and mode == INJECTOR_THP) or (not is_injector and mode == PRODUCER_THP):
        thp_converged, bhp = bisect_thp(
            settings=settings,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            row=row,
            workspace=workspace,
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
        if not thp_converged:
            return FAILED
    else:
        # A well held to its only BHP limit at the last solve is tried at the limit first: if its
        # target is out of reach there, the limit holds again and no search is needed. Otherwise
        # the search starts from the last pressure, and is bisected as ever if that misses.
        target_rate = inputs.target_rates[row]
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
        if not held_at_limit:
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
                return FAILED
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
        return FAILED

    rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
    surface_rates = PhaseValues(
        oil=result.surface_oil_rate,
        water=result.surface_water_rate,
        gas=result.surface_gas_rate,
    )

    # Limits, as `apply_limits` applies them.
    limits = CompiledLimits(
        well_offsets=inputs.limit_well_offsets,
        kinds=inputs.limit_kinds,
        quantities=inputs.limit_quantities,
        min_values=inputs.limit_min_values,
        max_values=inputs.limit_max_values,
        workover_actions=inputs.limit_workover_actions,
        end_run_flags=inputs.limit_end_run_flags,
    )
    limits_start = limits.well_offsets[row]
    limits_end = limits.well_offsets[row + 1]
    has_bound = False
    for limit_row in range(limits_start, limits_end):
        if limits.kinds[limit_row] != LIMIT_ECONOMIC:
            has_bound = True
    saved = count if has_bound else 0
    nominal_oil = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_water = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_gas = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_pressures = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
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
            if math.isnan(current_thp):
                return FAILED
            if is_injector:
                limit_value = limits.max_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp > limit_value
            else:
                limit_value = limits.min_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp < limit_value
            if violated:
                thp_converged, bound = bisect_thp(
                    settings=settings,
                    wellbores=wellbores,
                    surface_samples=surface_samples,
                    vfps=vfps,
                    tubing_fluids=tubing_fluids,
                    row=row,
                    workspace=workspace,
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
                if not thp_converged:
                    return FAILED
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
                return FAILED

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
                    return FAILED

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
            return FAILED

        rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
        surface_rates = PhaseValues(
            oil=result.surface_oil_rate,
            water=result.surface_water_rate,
            gas=result.surface_gas_rate,
        )

    economic_row = UNSET_INT
    if settings.enforce_economic_limits:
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

    if inputs.reports_thp[row] == 1:
        # What the tubing carries: nothing, if an economic limit shut the well in
        thp_connection_oil = workspace.connection_oil_rates
        thp_connection_water = workspace.connection_water_rates
        thp_connection_gas = workspace.connection_gas_rates
        if shut_in:
            thp_oil, thp_water, thp_gas = 0.0, 0.0, 0.0
            thp_surface_oil, thp_surface_water, thp_surface_gas = 0.0, 0.0, 0.0
            thp_connection_oil = np.zeros(count, dtype=result_dtype)
            thp_connection_water = np.zeros(count, dtype=result_dtype)
            thp_connection_gas = np.zeros(count, dtype=result_dtype)
        else:
            thp_oil, thp_water, thp_gas = rates.oil, rates.water, rates.gas
            thp_surface_oil = surface_rates.oil
            thp_surface_water = surface_rates.water
            thp_surface_gas = surface_rates.gas

        # With no flow, the fluid in a correlation's tubing is unknown unless the sample says
        no_flow = not (thp_oil + thp_water + thp_gas)
        needs_sample = wellbores.tags[row] >= 0 and tubing_fluids.well_indices[row] < 0
        if needs_sample and no_flow and math.isnan(surface_samples.density[row]):
            outputs.thps[row] = math.nan
        else:
            outputs.thps[row] = compute_thp(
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
    return RESOLVED


@numba.njit(cache=True, parallel=True, nogil=True)
def resolve_wells_kernel(
    rows: IntArray[OneDimension],
    resolutions: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
) -> None:
    """
    Resolves the wells in `rows`, in parallel, each as `resolve_well` does.

    :param rows: The rows of the wells to resolve.
    :param resolutions: Per well, receives `RESOLVED` or `FAILED` for each well in `rows`.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param outputs: Where the results are written.
    :param settings: Numbers shared by every well.
    """
    for index in numba.prange(len(rows)):
        row = rows[index]
        resolutions[row] = resolve_well(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            fluids=fluids,
            outputs=outputs,
            settings=settings,
        )


def resolve_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None = None,
    stacked_fluids: tuple[ConnectionFluids, IntArray[OneDimension]] | None = None,
    plan_cache: dict[str, typing.Any] | None = None,
) -> IntArray[OneDimension]:
    """
    Resolves every well it can take in one compiled pass over all of them, in parallel, and
    reports the rows of the rest.

    A well is taken if it is in effect, open with at least one flowing connection, and under BHP,
    rate or THP control, whatever its tubing: a correlation, a tubing fluid table or a VFP table.
    A well under THP control or with a THP limit is taken only if it can evaluate a tubing head
    pressure from what it has: a VFP table, a tubing fluid table, or a wellbore model with a
    surface sample. Wells that are stopped, or whose solve does not converge, or whose VFP table
    cannot be looked up in compiled code, are left for `resolve_well_control`, which also raises
    the error of one that does not converge.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, updated in place for the wells taken.
    :param spec: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_connection_fluids: Given a well row, its flowing connections' conditions.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any.
    :param stacked_fluids: The connection fluids of every well already in one array per property,
        well after well, and where each well's begin. Given, the wells' fluids are not gathered
        one by one, which is only possible when the arrays are in the workspace's precision.
    :returns: The rows still to be resolved one at a time. Wells not in effect are not among them.
    :raises StopSimulation: If a well it resolved breached an economic limit flagged to end the
        run.
    """
    n_wells = len(compiled_system.names)
    dtype = np.dtype(get_compute_dtype())
    selection = select_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_surface_sample=get_surface_sample,
        plan_cache=plan_cache,
    )
    if selection is None:
        return typing.cast(
            "IntArray[OneDimension]", np.flatnonzero(compiled_system.schedule_statuses != 0)
        )

    controls = compiled_system.controls
    limits = controls.limits
    counts = np.diff(selection.plan.flowing_offsets)
    taken = selection.taken
    use_stacked = stacked_fluids is not None and stacked_fluids[0].pressures.dtype == dtype
    fluids_by_well: list[ConnectionFluids] = []
    if not use_stacked:
        for row in taken:
            fluids = get_connection_fluids(row)
            if len(fluids.pressures) != counts[row]:
                raise ValidationError(
                    f"`resolve_wells`: `well_row` {row} has {counts[row]} flowing "
                    f"connections but was given {len(fluids.pressures)} connections in "
                    "`connection_fluids`. These must match 1:1."
                )
            fluids_by_well.append(fluids)

    pending = selection.in_effect.copy()
    pending[taken] = False
    not_taken = np.flatnonzero(pending)
    if not taken:
        return typing.cast("IntArray[OneDimension]", not_taken)

    fluid_starts = np.full(n_wells, -1, dtype=np.int64)
    if use_stacked:
        fluid_starts[taken] = stacked_fluids[1][taken]  # type: ignore[index]
    else:
        fluid_starts[taken] = np.concatenate(([0], np.cumsum(counts[taken])[:-1]))

    inputs = build_well_inputs(
        compiled_system=compiled_system,
        selection=selection,
        fluid_starts=fluid_starts,
        dtype=dtype,
    )
    outputs = build_well_outputs(workspace=workspace)
    resolutions = np.zeros(n_wells, dtype=np.int64)
    settings = build_settings(compiled_system=compiled_system, spec=spec, dtype=dtype)
    is_injector = selection.is_injector
    control_modes = selection.control_modes
    surface_sample_by_well = selection.surface_sample_by_well
    thp_mode = selection.thp_mode
    has_thp_limit = selection.has_thp_limit
    # Wells cost very different amounts: measured per well, one under BHP control takes about
    # a quarter of what one under oil rate control takes, which takes about two thirds of what one
    # under THP control takes.
    bhp_mode = (is_injector & (control_modes == INJECTOR_BHP)) | (
        ~is_injector & (control_modes == PRODUCER_BHP)
    )
    limit_counts = np.diff(limits.well_offsets)
    relative_cost = (
        np.where(thp_mode, 11, np.where(bhp_mode, 2, 7)) + 4 * has_thp_limit + (limit_counts > 0)
    )
    taken_rows = np.asarray(taken, dtype=np.int64)
    kernel_rows = order_wells_for_threads(
        rows=taken_rows,  # type: ignore[arg-type]
        relative_costs=relative_cost[taken_rows],  # type: ignore[arg-type]
        thread_count=numba.get_num_threads(),
        chunk_size=spec.parallel_chunk_size,
    )
    wellbores = get_compiled_wellbores(selection=selection)
    surface_samples = build_compiled_surface_samples(samples=surface_sample_by_well)
    kernel_fluids = (
        stacked_fluids[0]  # type: ignore[index]
        if use_stacked
        else stack_connection_fluids(fluids=fluids_by_well, dtype=dtype)
    )
    previous_chunk_size = numba.set_parallel_chunksize(spec.parallel_chunk_size)
    try:
        resolve_wells_kernel(
            rows=typing.cast("IntArray[OneDimension]", kernel_rows),
            resolutions=resolutions,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=get_compiled_vfps(selection=selection, compiled_system=compiled_system),
            tubing_fluids=get_compiled_tubing_fluids(selection=selection),
            fluids=kernel_fluids,
            outputs=outputs,
            settings=settings,
        )
    finally:
        numba.set_parallel_chunksize(previous_chunk_size)

    unresolved = [row for row in taken if resolutions[row] != RESOLVED]
    for row in taken:
        if resolutions[row] == RESOLVED and outputs.economic_shutins[row]:
            if limits.end_run_flags[outputs.active_limit_rows[row]]:
                raise StopSimulation(
                    f"Well {compiled_system.names[row]!r} breached an economic limit "
                    "flagged to end the run."
                )

    for row in taken:
        if (
            resolutions[row] != RESOLVED
            or outputs.economic_shutins[row]
            or outputs.active_limit_rows[row] != UNSET_INT
        ):
            continue
        achieved_rate = get_rate_target_value(
            control_mode=control_modes[row],
            is_injector=is_injector[row],
            injected_phase=controls.injected_phases[row],
            rates=PhaseValues(
                oil=outputs.oil_rates[row],
                water=outputs.water_rates[row],
                gas=outputs.gas_rates[row],
            ),
            surface_rates=PhaseValues(
                oil=outputs.surface_oil_rates[row],
                water=outputs.surface_water_rates[row],
                gas=outputs.surface_gas_rates[row],
            ),
            surface_rate_weights=controls.surface_rate_weights[row],
        )
        if achieved_rate is not None:
            warn_if_rate_target_missed(
                well_name=compiled_system.names[row],
                target_rate=selection.target_rates[row],
                achieved_rate=achieved_rate,
            )
    pending[unresolved] = True
    return typing.cast("IntArray[OneDimension]", np.flatnonzero(pending))
