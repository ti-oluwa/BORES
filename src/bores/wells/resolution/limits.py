"""Secondary-limit enforcement for a resolved well control."""

import math
import typing

import numba
import numpy as np

from bores.errors import ValidationError
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, PhaseValues
from bores.wells.compile import (
    UNSET_INT,
    CompiledGroupLimits,
    CompiledLimits,
    EconomicQuantityTag,
    LimitKind,
    RateQuantityTag,
    WorkoverActionTag,
)
from bores.wells.hydraulics.base import SurfaceSample
from bores.wells.resolution.solvers import (
    RATE_QUANTITY_PHASES,
    compute_tubing_head_pressure,
    solve_bhp,
    solve_connection_pressures_and_rates,
)
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.resolution.tubing import WellTubing
from bores.wells.workspace import (
    ConnectionRates,
    PerforationWorkspace,
    get_connection_rates,
    restore_connection_rates,
)

__all__ = ["apply_limits", "check_economic_violation", "find_bhp_bound", "get_bhp_bound"]


@numba.njit(cache=True, error_model="numpy")
def find_bhp_bound(
    min_value: Number, max_value: Number, bhp: Number, is_injector: Boolean
) -> tuple[bool, Number]:
    """
    Finds the bounding BHP for a `BHPLimit` row, if violated.

    :param min_value: The limit row's `min_value`. `NaN` means no floor.
    :param max_value: The limit row's `max_value`. `NaN` means no ceiling.
    :param bhp: The nominal resolution's BHP.
    :param is_injector: Whether this well is an injector.
    :returns: Whether the limit is violated, and the bound it holds the BHP to if it is.
    """
    if is_injector:
        if not math.isnan(max_value) and bhp > max_value:
            return True, max_value
        return False, bhp
    if not math.isnan(min_value) and bhp < min_value:
        return True, min_value
    return False, bhp


def get_bhp_bound(
    *, min_value: Number, max_value: Number, bhp: Number, is_injector: Boolean
) -> Number | None:
    """
    Gets the bounding BHP for a `BHPLimit` row, if violated.

    :param min_value: The limit row's `min_value`. `NaN` means no floor.
    :param max_value: The limit row's `max_value`. `NaN` means no ceiling.
    :param bhp: The nominal resolution's BHP.
    :param is_injector: Whether this well is an injector.
    :returns: The violated bound's value, or `None` if not violated.
    """
    violated, bound = find_bhp_bound(min_value, max_value, bhp, is_injector)
    return bound if violated else None


def get_rate_bound(
    *,
    quantity: Integer,
    max_value: Number,
    bhp: Number,
    tubing: WellTubing,
    reference_depth: Number,
    workspace: PerforationWorkspace,
    is_injector: Boolean,
    min_pressure: Number,
    max_pressure: Number,
    spec: WellControlSpec,
) -> Number | None:
    """
    Gets the bounding BHP for a `RateLimit` row, if violated.

    Found by bisecting BHP against `max_value` as a rate target, against
    the reservoir-condition total for a `RESERVOIR`-quantity limit, the
    surface-condition total otherwise.

    The violation check itself recomputes whichever total is relevant at `bhp`
    rather than relying on an already-computed reservoir-condition total, since
    a `RateLimit` on a surface quantity needs the surface-condition total to
    check correctly.

    :param quantity: `RateQuantityTag` value.
    :param max_value: The limit row's `max_value`.
    :param bhp: The nominal resolution's BHP.
    :param tubing: Hydraulics correlation for this well. May be `None`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param workspace: This well's `PerforationWorkspace`.
    :param is_injector: Whether this well is an injector.
    :param min_pressure: Lower bisection bracket bound.
    :param max_pressure: Upper bisection bracket bound.
    :param spec: Solver tunables.
    :returns: Bounding BHP, or `None` if not violated.
    """
    quantity_phases = RATE_QUANTITY_PHASES[quantity]
    target_rate_condition: typing.Literal["surface", "reservoir"] = (
        "reservoir" if quantity == RateQuantityTag.RESERVOIR else "surface"
    )

    _, reservoir_rates, surface_rates = solve_connection_pressures_and_rates(
        tubing=tubing,
        reference_depth=reference_depth,
        workspace=workspace,
        reference_pressure=bhp,
        relevant_phases=quantity_phases,
        is_injector=is_injector,
        spec=spec,
    )
    target_rates = reservoir_rates if target_rate_condition == "reservoir" else surface_rates
    current_rate = target_rates.oil + target_rates.water + target_rates.gas
    if current_rate <= max_value:
        return None

    bound_bhp, _, _ = solve_bhp(
        tubing=tubing,
        reference_depth=reference_depth,
        workspace=workspace,
        relevant_phases=quantity_phases,
        is_injector=is_injector,
        target=max_value,
        min_pressure=min_pressure,
        max_pressure=max_pressure,
        spec=spec,
        metric="rate",
        target_rate_condition=target_rate_condition,
    )
    return bound_bhp


def get_thp_bound(
    *,
    min_value: Number,
    max_value: Number,
    bhp: Number,
    rates: PhaseValues,
    surface_rates: PhaseValues,
    connection_rates: ConnectionRates,
    tubing: WellTubing,
    reference_depth: Number,
    workspace: PerforationWorkspace,
    relevant_phases: PhaseValues,
    is_injector: Boolean,
    min_pressure: Number,
    max_pressure: Number,
    spec: WellControlSpec,
    surface_sample: SurfaceSample | None,
) -> Number | None:
    """
    Gets the bounding BHP for a `THPLimit` row, if violated.

    Checked in the forward direction only (candidate BHP -> tubing head
    pressure), bisected against `min_value`/`max_value` as a target.

    :param min_value: The limit row's `min_value`. `NaN` means no floor.
    :param max_value: The limit row's `max_value`. `NaN` means no ceiling.
    :param bhp: The nominal resolution's BHP.
    :param rates: The nominal resolution's reservoir-condition phase rates.
    :param connection_rates: The nominal resolution's reservoir-condition phase rates at each
        connection. Saved by the caller, since `workspace`'s own arrays may have been
        overwritten by the solves of limits checked earlier.
    :param tubing: Hydraulics correlation for this well. Required as a
        THP limit can't be evaluated without one, regardless of
        `spec.connection_pressure_mode`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param workspace: This well's `PerforationWorkspace`.
    :param relevant_phases: Mask the `"rate"` metric would sum over
        (unused for the THP check itself; forwarded to `solve_bhp`).
    :param is_injector: Whether this well is an injector.
    :param min_pressure: Lower bisection bracket bound.
    :param max_pressure: Upper bisection bracket bound.
    :param spec: Solver tunables.
    :param surface_sample: Fluid properties at surface conditions.
    :returns: Bounding BHP, or `None` if not violated.
    :raises ValidationError: If the well can't evaluate a THP (no `WellBoreModel` or VFP table).
    """
    current_thp = compute_tubing_head_pressure(
        tubing=tubing,
        reference_depth=reference_depth,
        reference_pressure=bhp,
        rates=rates,
        surface_rates=surface_rates,
        surface_sample=surface_sample,
        is_injector=is_injector,
        connection_rates=connection_rates,
    )
    if is_injector:
        violated = not math.isnan(max_value) and current_thp > max_value
        target = max_value
    else:
        violated = not math.isnan(min_value) and current_thp < min_value
        target = min_value

    if not violated:
        return None

    bound_bhp, _, _ = solve_bhp(
        tubing=tubing,
        reference_depth=reference_depth,
        workspace=workspace,
        relevant_phases=relevant_phases,
        is_injector=is_injector,
        target=target,
        min_pressure=min_pressure,
        max_pressure=max_pressure,
        spec=spec,
        metric="thp",
        surface_sample=surface_sample,
    )
    return bound_bhp


@numba.njit(cache=True, error_model="numpy")
def check_economic_violation(
    limits: CompiledLimits | CompiledGroupLimits,
    limits_start: Integer,
    limits_end: Integer,
    rates: PhaseValues,
    skip_unenforced: Boolean,
) -> Integer:
    """
    Finds the first `ECONOMIC` limit row in `[limits_start, limits_end)`
    that's currently violated.

    `WATER_CUT`, `GOR`, and `WATER_GAS_RATIO` are violated once their
    ratio rises above `max_values[row]`. `OIL_RATE` and `GAS_RATE` are
    violated once that rate falls below `min_values[row]`, since they
    represent a minimum economic rate rather than a ceiling.

    :param limits: The full system's `CompiledLimits`.
    :param limits_start: First row of this well's limit range.
    :param limits_end: One past the last row of this well's limit range.
    :param rates: Well-total phase rates at surface conditions to check. The gas rate is the
        total, free and dissolved, so a gas-oil ratio is the one the well produces at the surface.
    :param skip_unenforced: Whether to pass over rows whose workover action is `NONE`, which
        is tracked but not acted on. A well shuts in on a violation, so it skips them; a group
        reports them as a violation it takes no action on.
    :returns: The violated row's index, or `UNSET_INT` if none is violated.
    """
    oil_rate, water_rate, gas_rate = rates.oil, rates.water, rates.gas

    for row in range(limits_start, limits_end):
        if limits.kinds[row] != LimitKind.ECONOMIC:
            continue
        if skip_unenforced and limits.workover_actions[row] == WorkoverActionTag.NONE:
            continue

        quantity = limits.quantities[row]
        if quantity == EconomicQuantityTag.OIL_RATE:
            if oil_rate < limits.min_values[row]:
                return row
            continue

        if quantity == EconomicQuantityTag.GAS_RATE:
            if gas_rate < limits.min_values[row]:
                return row
            continue

        if quantity == EconomicQuantityTag.WATER_CUT:
            ratio = water_rate / (oil_rate + water_rate) if (oil_rate + water_rate) > 0 else 0.0
        elif quantity == EconomicQuantityTag.GOR:
            ratio = (gas_rate / oil_rate) if oil_rate > 0 else (math.inf if gas_rate > 0 else 0.0)
        else:
            ratio = (
                (water_rate / gas_rate) if gas_rate > 0 else (math.inf if water_rate > 0 else 0.0)
            )

        if ratio > limits.max_values[row]:
            return row
    return UNSET_INT


def apply_limits(
    *,
    limits: CompiledLimits,
    limits_start: Integer,
    limits_end: Integer,
    tubing: WellTubing,
    reference_depth: Number,
    workspace: PerforationWorkspace,
    relevant_phases: PhaseValues,
    is_injector: Boolean,
    bhp: Number,
    connection_pressures: NumberArray[OneDimension],
    rates: PhaseValues,
    surface_rates: PhaseValues,
    min_pressure: Number,
    max_pressure: Number,
    spec: WellControlSpec,
    surface_sample: SurfaceSample | None = None,
) -> tuple[Number, NumberArray[OneDimension], PhaseValues, PhaseValues, Integer, bool]:
    """
    Evaluates every limit row in `[limits_start, limits_end)` against a
    nominal resolution. If one or more are violated, re-resolves at
    whichever implies the most restrictive BHP and returns that as the
    governing resolution.

    Most restrictive limit wins, not the first limit. Every limit kind
    here reduces to "the BHP that exactly satisfies this limit", a scalar
    on the same axis every mode solver already searches. Because total
    rate and THP are both monotonic in BHP, the single most extreme
    required BHP among every violated limit automatically satisfies every
    other violated limit too so no outer iteration needed.

    Returns `(bhp, connection_pressures, rates, surface_rates,
    UNSET_INT, False)` unchanged if nothing is violated.

    Called for every control mode (rate and BHP alike) because a well held at a
    fixed BHP can still violate a `RateLimit`/`THPLimit` configured
    alongside that BHP target, so this isn't skipped for BHP-mode resolutions.

    :param limits: The full system's `CompiledLimits`.
    :param limits_start: First row of this well's limit range.
    :param limits_end: One past the last row of this well's limit range.
    :param tubing: Hydraulics correlation for this well. May be `None`.
        A `THPLimit` row in range still requires one regardless.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param workspace: This well's `PerforationWorkspace`.
    :param relevant_phases: `solvers.ALL_PHASES` for a producer;
        `solvers.phase_mask(injected_phase)` for an injector.
    :param is_injector: Whether this well is an injector.
    :param bhp: The nominal resolution's BHP.
    :param connection_pressures: The nominal resolution's flowing pressure
        at each connection, same order as `workspace`'s arrays.
    :param rates: The nominal resolution's reservoir-condition phase rates.
    :param surface_rates: The nominal resolution's surface-condition phase rates.
    :param min_pressure: Lower bisection bracket bound.
    :param max_pressure: Upper bisection bracket bound.
    :param spec: Solver tunables.
    :param surface_sample: Required if any row in range is a `THPLimit`.
    :returns: `(bhp, connection_pressures, rates, surface_rates,
        active_limit_row, economic_shutin)`. `active_limit_row` is
        `UNSET_INT` if nothing is binding. `rates`/`surface_rates`
        are zeroed if `economic_shutin` is `True`; `connection_pressures`
        is not, as a shut-in well still has a real wellbore pressure profile.
    :raises ValidationError: If a `THPLimit` row is present but
        `surface_sample` wasn't supplied for a correlation, or the well has neither a
        `WellBoreModel` nor a VFP table.

    On return, `workspace`'s per-connection rate arrays and `connection_pressures` hold the
    governing resolution's values, whichever it is. Checking a limit re-solves the well and
    overwrites them, so the nominal values are saved first and put back if the nominal
    resolution governs.
    """
    candidates: list[tuple[Number, Integer]] = []
    bound_rows = [
        row
        for row in range(limits_start, limits_end)
        if limits.kinds[row] != LimitKind.ECONOMIC
        and not (np.isnan(limits.min_values[row]) and np.isnan(limits.max_values[row]))
    ]
    nominal_connection_rates = None
    nominal_connection_pressures = None
    if bound_rows:
        nominal_connection_rates = get_connection_rates(workspace=workspace, copy=True)
        nominal_connection_pressures = np.array(connection_pressures, copy=True)

    for row in bound_rows:
        kind = limits.kinds[row]
        if kind == LimitKind.BHP:
            bound = get_bhp_bound(
                min_value=limits.min_values[row],
                max_value=limits.max_values[row],
                bhp=bhp,
                is_injector=is_injector,
            )
        elif kind == LimitKind.RATE:
            bound = get_rate_bound(
                quantity=limits.quantities[row],
                max_value=limits.max_values[row],
                bhp=bhp,
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=workspace,
                is_injector=is_injector,
                min_pressure=min_pressure,
                max_pressure=max_pressure,
                spec=spec,
            )
        elif kind == LimitKind.THP:
            if surface_sample is None and tubing.needs_surface_sample:
                raise ValidationError(
                    "A THP limit is present but no `surface_sample` "
                    "was supplied to `apply_limits`. THP limits can't be "
                    "evaluated with a hydraulics correlation without it."
                )
            if not tubing.can_evaluate_thp:
                raise ValidationError(
                    "A THP limit is present but no `WellBoreModel` or VFP table "
                    "is assigned to this well. THP limits can't be evaluated "
                    "without one, regardless of "
                    "`spec.connection_pressure_mode`."
                )
            assert nominal_connection_rates is not None
            bound = get_thp_bound(
                min_value=limits.min_values[row],
                max_value=limits.max_values[row],
                bhp=bhp,
                rates=rates,
                surface_rates=surface_rates,
                connection_rates=nominal_connection_rates,
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_phases=relevant_phases,
                is_injector=is_injector,
                min_pressure=min_pressure,
                max_pressure=max_pressure,
                spec=spec,
                surface_sample=surface_sample,
            )
        else:
            raise ValidationError(f"Unknown `LimitKind`: {kind!r}.")

        if bound is not None:
            candidates.append((bound, row))

    if not candidates:
        governing_bhp, governing_row = bhp, UNSET_INT
        if bound_rows:
            assert nominal_connection_rates is not None
            assert nominal_connection_pressures is not None
            restore_connection_rates(workspace=workspace, rates=nominal_connection_rates)
            connection_pressures[:] = nominal_connection_pressures

        governing_connection_pressures = connection_pressures
        governing_phase_rates = rates
        governing_surface_phase_rates = surface_rates
    else:
        # Use the most restrictive limit. The highest bounding BHP for a producer (lowest
        # resulting rate), lowest bounding BHP for an injector (lowest resulting injection rate).
        governing_bhp, governing_row = (
            min(candidates, key=lambda pair: pair[0])
            if is_injector
            else max(candidates, key=lambda pair: pair[0])
        )
        governing_connection_pressures, governing_phase_rates, governing_surface_phase_rates = (
            solve_connection_pressures_and_rates(
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=workspace,
                reference_pressure=governing_bhp,
                relevant_phases=relevant_phases,
                is_injector=is_injector,
                spec=spec,
            )
        )

    # Always checked, even when nothing else in range produced a
    # candidate bound. Beacause a well can be perfectly on target for BHP/rate/THP
    # and still be economically unviable, so this isn't conditional on
    # another limit having been the one to settle `governing_bhp`.
    violated_row = (
        check_economic_violation(
            limits=limits,
            limits_start=limits_start,
            limits_end=limits_end,
            rates=governing_surface_phase_rates,
            skip_unenforced=True,
        )
        if spec.enforce_economic_limits
        else UNSET_INT
    )
    if violated_row != UNSET_INT:
        zero = PhaseValues(oil=0.0, water=0.0, gas=0.0)
        return (
            governing_bhp,
            governing_connection_pressures,
            zero,
            zero,
            violated_row,
            True,
        )
    return (
        governing_bhp,
        governing_connection_pressures,
        governing_phase_rates,
        governing_surface_phase_rates,
        governing_row,
        False,
    )
