"""
The potentials of the wells under group control, and the weights a group shares its target by.

A well with no guide rate is weighted by its potential: what it would flow of the phase the group
controls with its bottom-hole pressure at its own limit. A connection's rate is linear in the
bottom-hole pressure while the fluids of its cell stay, so the potential follows from the rates a
well was solved at and their slopes against its bottom-hole pressure.
"""

import math

import numba

from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)
from bores.wells.resolution.groups.rounds import (
    INJECTOR_KIND,
    INJECTOR_RESERVOIR_VOLUME_RATE,
    PHASE_OIL,
    PHASE_WATER,
    PRODUCER_GAS_RATE,
    PRODUCER_LIQUID_RATE,
    PRODUCER_OIL_RATE,
    PRODUCER_WATER_RATE,
    GroupInputs,
)
from bores.wells.runtime.compile import LimitKind

__all__ = ["compute_well_potentials", "fill_group_weights"]

LIMIT_BHP = int(LimitKind.BHP)

RESERVOIR_COLUMN = 3
"""The column of the potentials that holds the reservoir volume rate of all phases."""

MINIMUM_WEIGHT = 1.0e-12
"""The weight of a well that can flow nothing of the phase, which gets next to none of a target
while another member can."""


@numba.njit(cache=True, error_model="numpy")
def compute_well_potentials(
    well_kinds: IntArray[OneDimension],
    limit_offsets: IntArray[OneDimension],
    limit_kinds: IntArray[OneDimension],
    minimum_values: NumberArray[OneDimension],
    maximum_values: NumberArray[OneDimension],
    bhps: NumberArray[OneDimension],
    surface_oil_rates: NumberArray[OneDimension],
    surface_water_rates: NumberArray[OneDimension],
    surface_gas_rates: NumberArray[OneDimension],
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    surface_slopes: NumberArray[TwoDimensions],
    reservoir_slopes: NumberArray[TwoDimensions],
    potentials: NumberArray[TwoDimensions],
    only_missing: Boolean,
) -> Integer:
    """
    Writes each solved well's potential surface oil, water and gas rates and its potential
    reservoir volume rate, as magnitudes. A well with no bottom-hole pressure or no bottom-hole
    pressure limit keeps what it had.

    :param well_kinds: Per well, its `WellKind`.
    :param limit_offsets: Where each well's limits start, with one extra entry.
    :param limit_kinds: Per limit, its `LimitKind`.
    :param minimum_values: Per limit, its least value, `NaN` for none.
    :param maximum_values: Per limit, its greatest value, `NaN` for none.
    :param bhps: Per well, the bottom-hole pressure it was solved at.
    :param surface_oil_rates: Per well, its surface oil rate at that pressure.
    :param surface_water_rates: As above, water.
    :param surface_gas_rates: As above, gas.
    :param oil_rates: Per well, its reservoir oil rate at that pressure.
    :param water_rates: As above, water.
    :param gas_rates: As above, gas.
    :param surface_slopes: Shape `(n_wells, 3)`. The surface rates against the bottom-hole
        pressure.
    :param reservoir_slopes: Shape `(n_wells, 3)`. The reservoir rates against it.
    :param potentials: Shape `(n_wells, 4)`. Written.
    :param only_missing: Whether a well that has a potential keeps it.
    :returns: How many wells had no potential before and have one now.
    """
    found = 0
    for well_row in range(bhps.shape[0]):
        bhp = bhps[well_row]
        first = math.isnan(potentials[well_row, 0])
        if not math.isfinite(bhp) or (only_missing and not first):
            continue

        injector = well_kinds[well_row] == INJECTOR_KIND
        bound = math.nan
        for limit_row in range(limit_offsets[well_row], limit_offsets[well_row + 1]):
            if limit_kinds[limit_row] == LIMIT_BHP:
                bound = maximum_values[limit_row] if injector else minimum_values[limit_row]
                break
        if not math.isfinite(bound):
            continue

        direction = 1.0 if injector else -1.0
        total = 0.0
        for phase in range(3):
            if phase == 0:
                rate, reservoir_rate = surface_oil_rates[well_row], oil_rates[well_row]
            elif phase == 1:
                rate, reservoir_rate = surface_water_rates[well_row], water_rates[well_row]
            else:
                rate, reservoir_rate = surface_gas_rates[well_row], gas_rates[well_row]

            slope = surface_slopes[well_row, phase]
            value = rate + slope * (bound - bhp)
            # A producer flows less as its pressure rises and an injector more, whatever the
            # sign its rates are written with
            value = direction * math.copysign(1.0, slope) * value
            potentials[well_row, phase] = value if slope != 0.0 and value > 0.0 else 0.0

            slope = reservoir_slopes[well_row, phase]
            value = (
                direction * math.copysign(1.0, slope) * (reservoir_rate + slope * (bound - bhp))
            )
            if slope != 0.0 and value > 0.0:
                total += value
        potentials[well_row, RESERVOIR_COLUMN] = total
        if first:
            found += 1
    return found


@numba.njit(cache=True, error_model="numpy")
def get_group_weight(well_row: Integer, target_mode: Integer, groups: GroupInputs) -> Number:
    """
    Finds the weight a group gives a member: its guide rate, or without one its potential for the
    quantity the group controls, or `1` where neither is known.

    :param well_row: The member.
    :param target_mode: The control mode the group's members are given.
    :param groups: The system's arrays.
    :returns: The weight.
    """
    guide_rate = groups.guide_rates[well_row]
    if not math.isnan(guide_rate):
        return guide_rate

    potentials = groups.potentials
    if groups.well_kinds[well_row] == INJECTOR_KIND:
        if target_mode == INJECTOR_RESERVOIR_VOLUME_RATE:
            value = potentials[well_row, RESERVOIR_COLUMN]
        else:
            phase = groups.injected_phases[well_row]
            column = 0 if phase == PHASE_OIL else (1 if phase == PHASE_WATER else 2)
            value = potentials[well_row, column]
    elif target_mode == PRODUCER_OIL_RATE:
        value = potentials[well_row, 0]
    elif target_mode == PRODUCER_WATER_RATE:
        value = potentials[well_row, 1]
    elif target_mode == PRODUCER_GAS_RATE:
        value = potentials[well_row, 2]
    elif target_mode == PRODUCER_LIQUID_RATE:
        value = potentials[well_row, 0] + potentials[well_row, 1]
    else:
        value = potentials[well_row, RESERVOIR_COLUMN]

    if math.isnan(value):
        return 1.0
    return max(value, MINIMUM_WEIGHT)


@numba.njit(cache=True, error_model="numpy")
def fill_group_weights(group_row: Integer, target_mode: Integer, groups: GroupInputs) -> None:
    """
    Writes the weight of every member of a group into `groups.weights`.

    :param group_row: The group.
    :param target_mode: The control mode the group's members are given.
    :param groups: The system's arrays.
    """
    for position in range(groups.member_offsets[group_row], groups.member_offsets[group_row + 1]):
        well_row = groups.member_wells[position]
        groups.weights[well_row] = get_group_weight(
            well_row=well_row, target_mode=target_mode, groups=groups
        )
