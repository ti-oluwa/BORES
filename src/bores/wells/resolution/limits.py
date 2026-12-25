"""Secondary-limit enforcement for a resolved well control."""

import math

import numba

from bores.types import Boolean, Integer, Number, PhaseValues
from bores.wells.compile import (
    UNSET_INT,
    CompiledGroupLimits,
    CompiledLimits,
    EconomicQuantityTag,
    LimitKind,
    WorkoverActionTag,
)

__all__ = ["check_economic_violation", "find_bhp_bound"]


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
