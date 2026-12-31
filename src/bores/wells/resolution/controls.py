"""
Tags, control mode tables and phase helpers the compiled passes share.
"""

import math
import typing

import numba
import numpy as np

from bores.types import (
    Boolean,
    BooleanArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.hydraulics.beggs_and_brill import BeggsAndBrillWellbore
from bores.wells.hydraulics.gray import GrayWellbore
from bores.wells.hydraulics.hagedorn_brown import HagedornBrownWellbore
from bores.wells.hydraulics.homogeneous import HomogeneousWellbore
from bores.wells.hydraulics.woldesemayat_ghajar import WoldesemayatGhajarWellbore
from bores.wells.runtime.compile import (
    STOPPED_WELL_TAG,
    UNSET_INT,
    CompiledGroupLimits,
    CompiledLimits,
    EconomicQuantityTag,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    WellKind,
    WorkoverActionTag,
)

HOMOGENEOUS = 0
BEGGS_AND_BRILL = 1
HAGEDORN_BROWN = 2
GRAY = 3
WOLDESEMAYAT_GHAJAR = 4

CORRELATION_TAGS: dict[str, int] = {
    "homogeneous": HOMOGENEOUS,
    "beggs_brill": BEGGS_AND_BRILL,
    "beggs_and_brill": BEGGS_AND_BRILL,
    "hagedorn_brown": HAGEDORN_BROWN,
    "gray": GRAY,
    "woldesemayat_ghajar": WOLDESEMAYAT_GHAJAR,
}
"""The tag of each hydraulics correlation, by the name of its `WellBoreModel`."""

CORRELATION_CLASSES: tuple[type, ...] = (
    HomogeneousWellbore,
    BeggsAndBrillWellbore,
    HagedornBrownWellbore,
    GrayWellbore,
    WoldesemayatGhajarWellbore,
)
"""The options type of each correlation, indexed by its tag."""

PRODUCER_BHP = int(ProducerControlModeTag.BHP)
PRODUCER_RATE_MODES = (
    int(ProducerControlModeTag.OIL_RATE),
    int(ProducerControlModeTag.WATER_RATE),
    int(ProducerControlModeTag.GAS_RATE),
    int(ProducerControlModeTag.LIQUID_RATE),
    int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE),
    int(ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE),
)
PRODUCER_RESERVOIR_RATE = int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE)
PRODUCER_THP = int(ProducerControlModeTag.THP)
INJECTOR_BHP = int(InjectorControlModeTag.BHP)
INJECTOR_THP = int(InjectorControlModeTag.THP)
INJECTOR_RATE = int(InjectorControlModeTag.RATE)
INJECTOR_RESERVOIR_RATE = int(InjectorControlModeTag.RESERVOIR_VOLUME_RATE)


def make_mode_table(modes: typing.Iterable[int]) -> BooleanArray[OneDimension]:
    """
    Builds the lookup table of a set of control mode tags, `table[tag]` being whether `tag` is
    one of them.

    :param modes: The tags in the set.
    :returns: A boolean array that is long enough for every tag of either control mode enumeration.
    """
    table = np.zeros(max(len(InjectorControlModeTag), len(ProducerControlModeTag)) + 8, dtype=bool)
    table[list(modes)] = True
    return table  # type: ignore[return-value]


INJECTOR_CONTROLLABLE = make_mode_table((
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_BHP,
    INJECTOR_THP,
))
"""Injector modes the compiled resolution takes."""

PRODUCER_CONTROLLABLE = make_mode_table((*PRODUCER_RATE_MODES, PRODUCER_BHP, PRODUCER_THP))
"""Producer modes the compiled resolution takes."""


def is_mode_in(
    table: BooleanArray[OneDimension], modes: IntArray[OneDimension]
) -> BooleanArray[OneDimension]:
    """
    Looks up which of `modes` a table holds, as `np.isin` would for the set it was built from.

    :param table: A table from `make_mode_table`.
    :param modes: Control mode tags, of which one that is `UNSET` or outside the table is in no set.
    :returns: Whether each of `modes` is in the set.
    """
    inside = (modes >= 0) & (modes < table.shape[0])
    return table[np.where(inside, modes, 0)] & inside  # type: ignore[return-value]


PRODUCER_HISTORY_RATE = int(ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE)
STOPPED_WELL = int(STOPPED_WELL_TAG)
"""The open status a stopped well has."""

INJECTOR_KIND = int(WellKind.INJECTOR)
LIMIT_BHP = int(LimitKind.BHP)
LIMIT_RATE = int(LimitKind.RATE)
LIMIT_THP = int(LimitKind.THP)
LIMIT_ECONOMIC = int(LimitKind.ECONOMIC)
LIMIT_DRAWDOWN = int(LimitKind.DRAWDOWN)
RESERVOIR_QUANTITY = 4
GAS_QUANTITY = 2
"""The `RateQuantityTag` of a gas rate."""

QUANTITY_NONE = 0
"""A well that is shut, shut in or held to nothing."""

QUANTITY_BHP = 1
"""A well held to its bottom-hole pressure."""

QUANTITY_THP = 2
"""A well held to its tubing head pressure."""

QUANTITY_RESERVOIR_RATE = 3
"""A well held to a rate at reservoir conditions."""

QUANTITY_SURFACE_RATE = 4
"""A well held to a rate at surface conditions."""


@numba.njit(cache=True, error_model="numpy")
def get_quantity_phases(quantity: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phases a rate quantity or a producer's rate control mode sums over.

    :param quantity: `RateQuantityTag` or `ProducerControlModeTag` rate mode, which share values.
    :returns: Whether oil, water and gas count.
    """
    if quantity == 0:
        return True, False, False
    if quantity == 1:
        return False, True, False
    if quantity == 2:
        return False, False, True
    if quantity == 3:
        return True, True, False
    return True, True, True


@numba.njit(cache=True, error_model="numpy")
def get_injected_phases(phase: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phase an injector's rate counts.

    :param phase: `FluidPhaseTag` of the injected phase.
    :returns: Whether oil, water and gas count.
    """
    return phase == 0, phase == 1, phase == 2


@numba.njit(cache=True, error_model="numpy")
def is_producer_rate_mode(mode: Integer) -> Boolean:
    """
    Whether a producer control mode holds the well to a rate.

    :param mode: A `ProducerControlModeTag` value.
    :returns: `True` for the oil, water, gas, liquid, reservoir volume and history modes.
    """
    return (0 <= mode <= 4) or mode == PRODUCER_HISTORY_RATE


@numba.njit(cache=True, error_model="numpy")
def is_well_stopped(
    open_status: Integer, is_injector: Boolean, mode: Integer, target_rate: Number
) -> Boolean:
    """
    Whether a well is solved as a stopped well: held to no flow in total whatever it was asked for.
    That is a well whose open status is stopped, and a producer held to a rate of zero.

    :param open_status: The well's open status.
    :param is_injector: Whether the well is an injector.
    :param mode: The control mode in effect, with a group's allocation in place.
    :param target_rate: The rate target in effect, with a group's allocation in place.
    :returns: `True` for a stopped well.
    """
    if open_status == STOPPED_WELL:
        return True
    return (not is_injector) and is_producer_rate_mode(mode) and target_rate == 0.0


@numba.njit(cache=True, error_model="numpy")
def get_weight(flag: Boolean) -> Number:
    """
    :param flag: Whether a phase counts.
    :returns: One if it does, zero if not.
    """
    return 1.0 if flag else 0.0


@numba.njit(cache=True, error_model="numpy")
def get_mode_quantity(
    mode: Integer,
    is_injector: Boolean,
    injected_phase: Integer,
    surface_rate_weights: NumberArray[OneDimension],
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a control mode holds a well to.

    :param mode: The control mode tag, of an injector or of a producer.
    :param is_injector: Whether the well is an injector.
    :param injected_phase: The phase an injector injects.
    :param surface_rate_weights: What a unit of each phase's surface rate counts toward a rate.
    :returns: The `QUANTITY_*` the mode holds the well to, and the weights of the oil, water and
        gas rate in it.
    """
    if is_injector:
        injected_oil, injected_water, injected_gas = get_injected_phases(phase=injected_phase)
        oil, water, gas = (
            get_weight(flag=injected_oil),
            get_weight(flag=injected_water),
            get_weight(flag=injected_gas),
        )
        if mode == INJECTOR_BHP:
            return QUANTITY_BHP, 1.0, 1.0, 1.0
        if mode == INJECTOR_THP:
            return QUANTITY_THP, 1.0, 1.0, 1.0
        if mode == INJECTOR_RATE:
            return QUANTITY_SURFACE_RATE, oil, water, gas
        if mode == INJECTOR_RESERVOIR_RATE:
            return QUANTITY_RESERVOIR_RATE, oil, water, gas
        return QUANTITY_NONE, 1.0, 1.0, 1.0

    if mode == PRODUCER_BHP:
        return QUANTITY_BHP, 1.0, 1.0, 1.0
    if mode == PRODUCER_THP:
        return QUANTITY_THP, 1.0, 1.0, 1.0
    if mode == PRODUCER_RESERVOIR_RATE:
        return QUANTITY_RESERVOIR_RATE, 1.0, 1.0, 1.0
    if mode == PRODUCER_HISTORY_RATE:
        return (
            QUANTITY_SURFACE_RATE,
            surface_rate_weights[0],
            surface_rate_weights[1],
            surface_rate_weights[2],
        )

    if 0 <= mode <= 3:
        oil, water, gas = get_quantity_phases(quantity=mode)
        return (
            QUANTITY_SURFACE_RATE,
            get_weight(flag=oil),
            get_weight(flag=water),
            get_weight(flag=gas),
        )
    return QUANTITY_NONE, 1.0, 1.0, 1.0


@numba.njit(cache=True, error_model="numpy")
def get_control_quantity(
    bhp: Number,
    is_shut_in: Boolean,
    open_status: Integer,
    is_injector: Boolean,
    mode: Integer,
    target_rate: Number,
    injected_phase: Integer,
    surface_rate_weights: NumberArray[OneDimension],
    limit_row: Integer,
    limit_kinds: IntArray[OneDimension],
    limit_quantities: IntArray[OneDimension],
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a well is held to: its binding limit if one limited it in the last solve,
    else the control it was resolved under.

    :param bhp: The well's bottom-hole pressure, `NaN` for a well that was not resolved.
    :param is_shut_in: Whether an economic limit shut the well in.
    :param open_status: The well's open status.
    :param is_injector: Whether the well is an injector.
    :param mode: The control mode in effect, with a group's allocation in place.
    :param target_rate: The rate target in effect, with a group's allocation in place.
    :param injected_phase: The phase an injector injects.
    :param surface_rate_weights: What a unit of each phase's surface rate counts toward a rate.
    :param limit_row: The row of the limit that bound the well, `UNSET_INT` if none did.
    :param limit_kinds: The kind of every limit row.
    :param limit_quantities: The quantity of every rate limit row.
    :returns: The `QUANTITY_*` the well is held to, `QUANTITY_NONE` for a well that is shut, shut in
        or held to nothing, and the weights of the oil, water and gas rate in it.
    """
    if math.isnan(bhp) or is_shut_in:
        return QUANTITY_NONE, 1.0, 1.0, 1.0

    if is_well_stopped(
        open_status=open_status, is_injector=is_injector, mode=mode, target_rate=target_rate
    ):
        # Held to no flow in total, whatever it was asked for: every phase at the surface for a
        # producer, and the injected phase at the reservoir for an injector
        if is_injector:
            injected_oil, injected_water, injected_gas = get_injected_phases(phase=injected_phase)
            return (
                QUANTITY_RESERVOIR_RATE,
                get_weight(flag=injected_oil),
                get_weight(flag=injected_water),
                get_weight(flag=injected_gas),
            )
        return QUANTITY_SURFACE_RATE, 1.0, 1.0, 1.0

    if limit_row == UNSET_INT:
        return get_mode_quantity(
            mode=mode,
            is_injector=is_injector,
            injected_phase=injected_phase,
            surface_rate_weights=surface_rate_weights,
        )

    kind = limit_kinds[limit_row]
    if kind == LIMIT_BHP:
        return QUANTITY_BHP, 1.0, 1.0, 1.0
    if kind == LIMIT_THP:
        return QUANTITY_THP, 1.0, 1.0, 1.0
    if kind == LIMIT_RATE or kind == LIMIT_DRAWDOWN:
        quantity = limit_quantities[limit_row]
        oil, water, gas = get_quantity_phases(quantity=quantity)  # type: ignore[arg-type]
        code = QUANTITY_RESERVOIR_RATE if quantity == RESERVOIR_QUANTITY else QUANTITY_SURFACE_RATE
        return code, get_weight(flag=oil), get_weight(flag=water), get_weight(flag=gas)
    return QUANTITY_NONE, 1.0, 1.0, 1.0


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
    ratio rises above `max_values[row]`. `OIL_RATE`, `GAS_RATE` and the injection rates are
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

        if (
            quantity == EconomicQuantityTag.LIQUID_INJECTION_RATE
            or quantity == EconomicQuantityTag.GAS_INJECTION_RATE
        ):
            # An injector's surface rates are those of the phase it injects and no other
            if oil_rate + water_rate + gas_rate < limits.min_values[row]:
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
