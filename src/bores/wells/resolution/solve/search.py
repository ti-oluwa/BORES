"""
The searches for the reference pressure that gives a rate or a tubing head pressure.

References:


Method: bracketed root search for the bottom-hole pressure that meets a rate or tubing head target;
standard numerical root finding, no source is cited.
"""

import math
import typing

import numba
import numpy as np

from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.hydraulics.vfp import get_lookup_variables_from_grid
from bores.wells.resolution.solve.connections import (
    FixedPointResult,
    restore_connection_rates,
    save_connection_rates,
    solve_uniform,
)
from bores.wells.resolution.status import (
    DETAIL_ITERATIONS,
    DETAIL_LAST_RATE,
    DETAIL_PRESSURE,
    DETAIL_PREVIOUS_RATE,
    DETAIL_TOLERANCE,
    DETAIL_VFP_FLOW,
    DETAIL_VFP_GAS_FRACTION,
    DETAIL_VFP_LIFT,
    DETAIL_VFP_TABLE,
    DETAIL_VFP_WATER_FRACTION,
    NON_FINITE_RATE,
    NOT_CONVERGED,
    OUTSIDE_VFP_TABLE,
    RESOLVED,
)
from bores.wells.resolution.sweep.inputs import (
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellOutputs,
)
from bores.wells.resolution.tubing.heads import (
    classify_thp_failure,
    compute_thp,
    get_vfp_grid,
)
from bores.wells.runtime.workspace import PerforationWorkspace


@numba.njit(cache=True, error_model="numpy")
def solve_connections(
    settings: CompiledSettings,
    workspace: PerforationWorkspace,
    reference_pressure: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
):
    """
    Solves a well's connection pressures and rates at a reference pressure. The pressure of every
    connection is taken as given, less the head of its column, and the reference pressure acts on
    every one of them.

    :param settings: Numbers shared by every well.
    :param workspace: The well's perforation workspace.
    :param reference_pressure: The pressure at the well's datum.
    :param relevant_oil: Whether oil counts toward the solve's total rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :returns: The `FixedPointResult`.
    """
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
def bisect_rate(
    settings: CompiledSettings,
    workspace: PerforationWorkspace,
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
    Finds the reference pressure that gives a well a target rate.

    :param settings: Numbers shared by every well.
    :param workspace: The well's perforation workspace.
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
        result = solve_connections(
            settings=settings,
            workspace=workspace,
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


# TODO: Move to the constants API and pass as function args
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
        result = solve_connections(
            settings=settings,
            workspace=workspace,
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


class BisectionResult(typing.NamedTuple):
    """What a bisection of a well's reference pressure ended with."""

    bhp: Number
    """The reference pressure of the last solve."""

    result: FixedPointResult
    """
    The solve at `bhp`. If it didn't converge, the bisection stopped there and `bhp` is the
    pressure it didn't converge at.
    """

    target_hit: Boolean
    """
    Whether the total rate at `bhp` is within tolerance of the target. When it is not, the search
    ran out of trials or its bracket closed on a jump in the rate, and `bhp` is the converged
    trial nearest the target with the target's sign.
    """


class Bracket(typing.NamedTuple):
    """The reference pressures a rate bisection has narrowed a target rate down to."""

    low: Number
    """Lower bound of the reference pressure."""

    high: Number
    """Upper bound of the reference pressure."""

    low_gap: Number
    """Total rate minus the target at `low`. `NaN` until a solve has been made there."""

    high_gap: Number
    """Total rate minus the target at `high`. `NaN` until a solve has been made there."""

    last_side: Integer
    """The bound the last solve replaced: `-1` for the lower, `1` for the upper, `0` for none."""

    slow_steps: Integer
    """How many interpolation steps in a row narrowed the bounds by less than half."""


@numba.njit(cache=True, error_model="numpy")
def make_bracket(low: Number, high: Number) -> Bracket:
    """
    Starts a bracket from the bounds of the reference pressure.

    :param low: Lower bound of the reference pressure.
    :param high: Upper bound of the reference pressure.
    :returns: A bracket with no solve made at either bound yet.
    """
    return Bracket(
        low=np.float64(low),
        high=np.float64(high),
        low_gap=math.nan,
        high_gap=math.nan,
        last_side=0,
        slow_steps=0,
    )


@numba.njit(cache=True, error_model="numpy")
def get_trial_pressure(bracket: Bracket) -> Number:
    """
    Chooses the next reference pressure to solve at.

    Once a solve has been made at both bounds, the pressure is where the straight line between
    their rates meets the target, kept off the bounds so that every step narrows the bracket.
    Before that, and after two interpolation steps in a row that each narrowed the bracket by
    less than half, it is the middle of the bounds.

    :param bracket: The bracket so far.
    :returns: The reference pressure to solve at.
    """
    width = bracket.high - bracket.low
    low_gap = bracket.low_gap
    high_gap = bracket.high_gap
    has_both_gaps = math.isfinite(low_gap) and math.isfinite(high_gap)
    if has_both_gaps and low_gap * high_gap < 0.0 and bracket.slow_steps < 2:
        trial = (bracket.low * high_gap - bracket.high * low_gap) / (high_gap - low_gap)
        return min(max(trial, bracket.low + 0.01 * width), bracket.high - 0.01 * width)
    return 0.5 * (bracket.low + bracket.high)


@numba.njit(cache=True, error_model="numpy")
def narrow_bracket(
    bracket: Bracket,
    trial: Number,
    gap: Number,
    increases_with_pressure: Boolean,
) -> Bracket:
    """
    Narrows a bracket with a solve made inside it.

    The solved value either rises or falls with reference pressure, depending on the metric. The
    solve replaces the bound whose side of the target it is on. When the same bound is replaced
    twice in a row, the gap at the other bound is halved so that the next interpolation moves away
    from it.

    :param bracket: The bracket so far.
    :param trial: The reference pressure that was solved at.
    :param gap: Total rate minus the target at `trial`.
    :param increases_with_pressure: Whether the solved metric rises with reference pressure.
    :returns: The narrowed bracket.
    """
    trial = np.float64(trial)
    gap = np.float64(gap)
    width = bracket.high - bracket.low
    interpolated = bracket.slow_steps < 2 and math.isfinite(bracket.low_gap + bracket.high_gap)
    replaces_low = (gap < 0.0) == increases_with_pressure
    if replaces_low:
        low = trial
        high = bracket.high
        low_gap = gap
        high_gap = 0.5 * bracket.high_gap if bracket.last_side == -1 else bracket.high_gap
        last_side = -1
    else:
        low = bracket.low
        high = trial
        low_gap = 0.5 * bracket.low_gap if bracket.last_side == 1 else bracket.low_gap
        high_gap = gap
        last_side = 1

    if interpolated and (high - low) > 0.5 * width:
        slow_steps = bracket.slow_steps + 1
    else:
        slow_steps = 0
    return Bracket(
        low=low,
        high=high,
        low_gap=low_gap,
        high_gap=high_gap,
        last_side=last_side,
        slow_steps=slow_steps,
    )


BRACKET_CLOSURE_TOLERANCE = 1e-9  # TODO: Move to constants API
"""
Relative width of a bracket (of its larger bound, or one) at which a search for a reference
pressure stops. A rate that jumps at one pressure leaves a bracket that closes on the jump without
ever holding the target, and no further trial can improve on it.
"""


class Closest(typing.NamedTuple):
    """The converged trial of a rate search that is nearest the target so far."""

    bhp: Number
    """Its reference pressure. `NaN` until a trial has converged."""

    gap: Number
    """Its distance from the target, as a magnitude."""

    wrong_sign: Boolean
    """Whether its rate has the opposite sign to the target, as an injector's backflow does."""


@numba.njit(cache=True, error_model="numpy")
def make_closest() -> Closest:
    """
    Starts the record of the trial nearest the target.

    :returns: A record with no trial in it.
    """
    return Closest(bhp=math.nan, gap=math.inf, wrong_sign=True)


@numba.njit(cache=True, error_model="numpy")
def update_closest(closest: Closest, trial: Number, value: Number, target: Number) -> Closest:
    """
    Compares a converged trial with the nearest one so far. A rate of the target's sign always
    beats one of the opposite sign, so that a search a jump in the rate leaves unresolved never
    ends on a trial that is flowing the wrong way.

    :param closest: The nearest trial so far.
    :param trial: The reference pressure that was solved at.
    :param value: The total rate at `trial`.
    :param target: The total rate to match.
    :returns: The nearer of the two.
    """
    gap = abs(value - target)
    # A target of zero is approached from the flowing side: a negative rate is backflow
    wrong_sign = value * target < 0.0 or (target == 0.0 and value < 0.0)
    if wrong_sign == closest.wrong_sign:
        is_nearer = gap <= closest.gap
    else:
        is_nearer = not wrong_sign

    if is_nearer:
        return Closest(bhp=np.float64(trial), gap=gap, wrong_sign=wrong_sign)
    return closest


@numba.njit(cache=True, error_model="numpy")
def get_rate_band(rate_tolerance: Number, target: Number, scale: Number) -> Number:
    """
    Gives how far a rate may be from its target and still match it. The band is relative to the
    target, or to the largest rate the search has seen when the target is zero, since a rate
    cannot be a fraction of nothing.

    :param rate_tolerance: Relative tolerance on the match.
    :param target: The total rate to match.
    :param scale: The largest rate magnitude the search has solved so far.
    :returns: The widest gap that counts as a match.
    """
    if target == 0.0:
        return rate_tolerance * max(scale, 1.0)
    return rate_tolerance * max(abs(target), 1.0)


@numba.njit(cache=True, error_model="numpy")
def is_bracket_closed(bracket: Bracket) -> Boolean:
    """
    Tells whether a bracket is too narrow to hold a pressure worth solving at.

    :param bracket: The bracket so far.
    :returns: Whether its width is below `BRACKET_CLOSURE_TOLERANCE` of its larger bound.
    A search stops on it only once a solve has settled, as it has nothing to answer with before.
    """
    width = bracket.high - bracket.low
    return width <= BRACKET_CLOSURE_TOLERANCE * max(abs(bracket.high), abs(bracket.low), 1.0)


@numba.njit(cache=True, error_model="numpy")
def get_reference_pressure_range(workspace: PerforationWorkspace) -> tuple[Number, Number]:
    """
    Finds the reference pressures that can matter to a rate search: those between the lowest and
    the highest cell pressure at the connections, the pressure at each connection being the
    reference pressure unchanged.

    :param workspace: The well's workspace, with the fluids of its connections.
    :returns: `(lowest, highest)`. Below `lowest` every connection is above its cell pressure,
        and above `highest` every connection is below it.
    """
    fluids = workspace.connection_fluids
    lowest = math.inf
    highest = -math.inf
    for index in range(fluids.pressures.shape[0]):
        pressure = fluids.pressures[index]
        lowest = min(lowest, pressure)
        highest = max(highest, pressure)
    return lowest, highest


@numba.njit(cache=True, error_model="numpy")
def bisect_uniform(
    workspace: PerforationWorkspace,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    radial_flow_constant: Number,
    max_iterations: Integer,
    tolerance: Number,
    target: Number,
    low: Number,
    high: Number,
    reservoir_condition: Boolean,
    max_bisections: Integer,
    rate_tolerance: Number,
) -> BisectionResult:
    """
    Finds the reference pressure at which a well's total rate matches a target, with that
    pressure applied unchanged at every connection.

    See `bisect_homogeneous` for how the next pressure is chosen.

    :param workspace: The well's workspace. Its connection pressures, well indices and connection
        rates are updated.
    :param relevant_oil: Whether oil counts toward the controlled quantity.
    :param relevant_water: Whether water counts toward the controlled quantity.
    :param relevant_gas: Whether gas counts toward the controlled quantity.
    :param is_injector: Whether the well is an injector.
    :param radial_flow_constant: The constant in the radial flow equation, in the well's unit
        system.
    :param max_iterations: The most fixed-point iterations of each solve.
    :param tolerance: Relative tolerance on the total rate of each solve.
    :param target: The total rate to match.
    :param low: Lower bound of the reference pressure.
    :param high: Upper bound of the reference pressure.
    :param reservoir_condition: Whether `target` is a reservoir-condition rate, instead of a
        surface-condition one.
    :param max_bisections: The most steps to take.
    :param rate_tolerance: Relative tolerance on the match to `target`.
    :returns: The reference pressure that was chosen, the solve at it, and whether its rate
        matches `target`. A search that ends without a match chooses the converged trial nearest
        the target whose rate has the target's sign, or the nearest if none has.
    """
    trial = 0.5 * (low + high)
    bracket = make_bracket(low=low, high=high)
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
    closest = make_closest()
    scale = 0.0
    saved = save_connection_rates(workspace=workspace)
    target_hit = False
    is_finishing = False
    # One solve more than the trials, to solve again at the nearest pressure when it was not
    # the last one
    for step in range(max_bisections + 1):
        trial = closest.bhp if is_finishing else get_trial_pressure(bracket=bracket)
        if is_finishing:
            # The nearest trial's own rates, so that it settles as it did
            restore_connection_rates(workspace=workspace, saved=saved)

        result = solve_uniform(
            reference_pressure=trial,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            radial_flow_constant=radial_flow_constant,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        if is_finishing:
            break

        if reservoir_condition:
            value = result.oil_rate + result.water_rate + result.gas_rate
        else:
            weights = workspace.surface_rate_weights
            value = (
                weights[0] * result.surface_oil_rate
                + weights[1] * result.surface_water_rate
                + weights[2] * result.surface_gas_rate
            )

        gap = value - target
        if result.converged and math.isfinite(value):
            scale = max(scale, abs(value))
        # A producer that flows nothing is past the pressure that stops it, whatever the other
        # phases do there, not a match for a rate target of zero
        is_idle = (not is_injector) and target == 0.0 and value == 0.0
        if is_idle:
            gap = -2.0 * rate_tolerance
        if result.converged and math.isfinite(gap):
            if not is_idle:
                closest = update_closest(closest=closest, trial=trial, value=value, target=target)
                if closest.bhp == trial:
                    saved = save_connection_rates(workspace=workspace)

            if not is_idle and abs(gap) <= get_rate_band(
                rate_tolerance=rate_tolerance, target=target, scale=scale
            ):
                target_hit = True
                break
        elif not math.isfinite(gap):
            return BisectionResult(bhp=trial, result=result, target_hit=False)

        # A trial that does not settle still shows which side of the target it is on, so the
        # bracket narrows on it, and only a converged trial is accepted as the answer
        bracket = narrow_bracket(
            bracket=bracket,
            trial=trial,
            gap=gap,
            increases_with_pressure=is_injector,
        )
        if step == max_bisections - 1 or (
            is_bracket_closed(bracket=bracket) and not math.isnan(closest.bhp)
        ):
            if math.isnan(closest.bhp):
                return BisectionResult(bhp=trial, result=result, target_hit=False)
            if closest.bhp == trial:
                break
            is_finishing = True
    return BisectionResult(bhp=trial, result=result, target_hit=target_hit)
