"""
How a group member's bottom-hole pressure follows the cells of the members of its group that sit
at a limit, compiled.

A group target is shared out by guide rate. A member held at a limit delivers less than its share,
and the members that still reach their targets make up the difference, so a headroom member `B`
is held to `T_B = w_B / W_head * (G - sum_A q_A)`, with `A` the members at a limit and `W_head` the
weights of the members with headroom. `T_B` falls as `A` delivers more, so `B`'s bottom-hole
pressure moves with the cells of `A` as `dbhp_B/dx = -(w_B / W_head) * (dq_A/dx) / (dr_B/dbhp)`.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import ValidationError
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from bores.wells.compile import UNSET_INT, CompiledWellSystem
from bores.wells.resolution.compiled.common import (
    INJECTOR_BHP,
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_THP,
    LIMIT_BHP,
    LIMIT_RATE,
    LIMIT_THP,
    PRODUCER_BHP,
    PRODUCER_HISTORY_RATE,
    PRODUCER_RESERVOIR_RATE,
    PRODUCER_THP,
    RESERVOIR_QUANTITY,
    get_injected_phases,
    get_quantity_phases,
    is_well_stopped,
)
from bores.wells.resolution.groups.compiled import (
    INJECTOR_GROUP_MODE,
    INJECTOR_KIND,
    PRODUCER_GROUP_MODE,
    GroupInputs,
    build_group_inputs,
)
from bores.wells.workspace import WellsWorkspace

__all__ = ["ResponseInputs", "ResponseScratch", "fill_group_partners"]

QUANTITY_NONE = 0
"""A well that is shut, shut in or held to nothing."""

QUANTITY_BHP = 1
"""A well held to its bottom-hole pressure."""

QUANTITY_THP = 2
"""A well held to its tubing head pressure."""

QUANTITY_SURFACE_RATE = 3
"""A well held to a rate at surface conditions."""

QUANTITY_RESERVOIR_RATE = 4
"""A well held to a rate at reservoir conditions."""

ROLE_NONE = 0
"""A member whose bottom-hole pressure no other member of its group follows."""

ROLE_HELD = 1
"""A member held to a bottom-hole or tubing head pressure, whose rate the others make up for."""

ROLE_HEADROOM = 2
"""A member held to a rate, which makes up for the members that are held."""

OVERFLOW = 1
"""What `fill_group_partners_kernel` returns when the entries do not fit their arrays."""


class ResponseInputs(typing.NamedTuple):
    """What the group response reads of the system and of the solved wells."""

    groups: GroupInputs
    """The system's groups and wells."""

    surface_rate_weights: NumberArray[TwoDimensions]
    """Per well, the weights of the phases a history rate control counts."""

    limit_kinds: IntArray[OneDimension]
    """Per well limit row, its `LimitKind`."""

    limit_quantities: IntArray[OneDimension]
    """Per well limit row, the quantity of a rate limit."""

    bhps: NumberArray[OneDimension]
    """Per well, its bottom-hole pressure, `NaN` for a well that was not resolved."""

    economic_shutins: IntArray[OneDimension]
    """Per well, whether an economic limit has shut it in."""

    active_limit_rows: IntArray[OneDimension]
    """Per well, the limit row that bound it in its last solve, `UNSET_INT` for none."""

    group_control_modes: IntArray[OneDimension]
    """Per well, the control mode its group allocated it."""

    group_target_rates: NumberArray[OneDimension]
    """Per well, the rate target its group allocated it."""

    dq_dx_well: NumberArray[ThreeDimensions]
    """Per connection, the well's reservoir-condition rates against the cell's unknowns."""

    dqs_dx_well: NumberArray[ThreeDimensions]
    """Per connection, the well's surface-condition rates against the cell's unknowns."""

    dq_dbhp_well: NumberArray[TwoDimensions]
    """Per well, its reservoir-condition rates against its bottom-hole pressure."""

    dqs_dbhp_well: NumberArray[TwoDimensions]
    """Per well, its surface-condition rates against its bottom-hole pressure."""

    bhp_response: FloatArray[TwoDimensions]
    """Per connection, how the well's bottom-hole pressure follows the cell's unknowns."""


class ResponseScratch(typing.NamedTuple):
    """The buffers of the group response, made once for a system and reused by every call."""

    roles: IntArray[OneDimension]
    """Per group member, its `ROLE_*`."""

    cursors: IntArray[OneDimension]
    """Per well, where its next entry is written."""


def build_response_inputs(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, bhp_response: typing.Any
) -> ResponseInputs:
    """
    Collects what the group response reads, without copying.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: The wells workspace, solved with its derivatives.
    :param bhp_response: Shape `(n_perforations, 3)`. How each well's bottom-hole pressure follows
        its cells.
    :returns: The inputs, which share memory with the arguments.
    """
    controls = compiled_system.controls
    return ResponseInputs(
        groups=build_group_inputs(compiled_system=compiled_system),
        surface_rate_weights=controls.surface_rate_weights,
        limit_kinds=controls.limits.kinds,
        limit_quantities=controls.limits.quantities,
        bhps=workspace.bhps,
        economic_shutins=workspace.economic_shutins,
        active_limit_rows=workspace.active_limit_rows,
        group_control_modes=workspace.group_control_modes,
        group_target_rates=workspace.group_target_rates,
        dq_dx_well=workspace.dq_dx_well,
        dqs_dx_well=workspace.dqs_dx_well,
        dq_dbhp_well=workspace.dq_dbhp_well,
        dqs_dbhp_well=workspace.dqs_dbhp_well,
        bhp_response=bhp_response,
    )


def get_response_scratch(
    *, compiled_system: CompiledWellSystem, plan_cache: dict[str, typing.Any]
) -> ResponseScratch:
    """
    Finds the buffers of the group response, which are made once and kept in `plan_cache` for as
    long as the system's wells and group members keep their counts.

    :param compiled_system: The compiled well system, with group controls.
    :param plan_cache: Where the compiled passes keep what they reuse between calls.
    :returns: The buffers.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    shape = (len(compiled_system.names), int(group_controls.member_well_indices.shape[0]))
    kept = plan_cache.get("response_scratch")
    if kept is not None and kept[0] == shape:
        return kept[1]

    scratch = ResponseScratch(
        roles=np.zeros(shape[1], dtype=np.int64),
        cursors=np.zeros(shape[0] + 1, dtype=np.int64),
    )
    plan_cache["response_scratch"] = (shape, scratch)
    return scratch


@numba.njit(cache=True, error_model="numpy")
def get_phase_weight(present: Boolean) -> Number:
    """
    Returns the weight a phase has in a rate.

    :param present: Whether the phase is counted.
    :returns: 1.0 if the phase is counted, else 0.0.
    """
    return 1.0 if present else 0.0


@numba.njit(cache=True, error_model="numpy")
def get_mode_quantity(
    well_row: Integer, mode: Integer, inputs: ResponseInputs
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a control mode holds a well to.

    :param well_row: The well's row.
    :param mode: The control mode tag, of an injector or of a producer.
    :param inputs: What the group response reads.
    :returns: The `QUANTITY_*` the mode holds the well to, and the weights of the phases, in the
        order oil, water, gas, that a rate counts.
    """
    groups = inputs.groups
    if groups.well_kinds[well_row] == INJECTOR_KIND:
        oil, water, gas = get_injected_phases(groups.injected_phases[well_row])
        if mode == INJECTOR_BHP:
            return QUANTITY_BHP, 1.0, 1.0, 1.0
        if mode == INJECTOR_THP:
            return QUANTITY_THP, 1.0, 1.0, 1.0
        if mode == INJECTOR_RATE:
            return (
                QUANTITY_SURFACE_RATE,
                get_phase_weight(present=oil),
                get_phase_weight(present=water),
                get_phase_weight(present=gas),
            )
        if mode == INJECTOR_RESERVOIR_RATE:
            return (
                QUANTITY_RESERVOIR_RATE,
                get_phase_weight(present=oil),
                get_phase_weight(present=water),
                get_phase_weight(present=gas),
            )
        return QUANTITY_NONE, 1.0, 1.0, 1.0

    if mode == PRODUCER_BHP:
        return QUANTITY_BHP, 1.0, 1.0, 1.0
    if mode == PRODUCER_THP:
        return QUANTITY_THP, 1.0, 1.0, 1.0
    if mode == PRODUCER_RESERVOIR_RATE:
        return QUANTITY_RESERVOIR_RATE, 1.0, 1.0, 1.0
    if mode == PRODUCER_HISTORY_RATE:
        weights = inputs.surface_rate_weights[well_row]
        return QUANTITY_SURFACE_RATE, weights[0], weights[1], weights[2]
    if 0 <= mode <= 3:
        oil, water, gas = get_quantity_phases(mode)
        return (
            QUANTITY_SURFACE_RATE,
            get_phase_weight(present=oil),
            get_phase_weight(present=water),
            get_phase_weight(present=gas),
        )
    return QUANTITY_NONE, 1.0, 1.0, 1.0


@numba.njit(cache=True, error_model="numpy")
def get_control_quantity(
    well_row: Integer, inputs: ResponseInputs
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a well is held to, which is its binding limit if one limited it in the last
    solve, else the control it was given, else the control its group allocated it.

    :param well_row: The well's row.
    :param inputs: What the group response reads.
    :returns: The `QUANTITY_*` the well is held to, `QUANTITY_NONE` for a well that is shut, shut in
        or held to nothing, and the weights of the phases, in the order oil, water, gas, that a
        rate counts.
    """
    if math.isnan(inputs.bhps[well_row]) or inputs.economic_shutins[well_row] != 0:
        return QUANTITY_NONE, 1.0, 1.0, 1.0

    groups = inputs.groups
    is_injector = groups.well_kinds[well_row] == INJECTOR_KIND
    mode = groups.control_modes[well_row]
    target_rate = groups.target_rates[well_row]
    group_mode = INJECTOR_GROUP_MODE if is_injector else PRODUCER_GROUP_MODE
    if mode == group_mode and inputs.group_control_modes[well_row] != UNSET_INT:
        mode = inputs.group_control_modes[well_row]
        target_rate = inputs.group_target_rates[well_row]

    if is_well_stopped(groups.open_statuses[well_row], is_injector, mode, target_rate):
        # Held to no flow in total whatever it was asked for: of every phase at the surface for a
        # producer, and of the injected phase at the reservoir for an injector
        if is_injector:
            oil, water, gas = get_injected_phases(groups.injected_phases[well_row])
            return (
                QUANTITY_RESERVOIR_RATE,
                get_phase_weight(present=oil),
                get_phase_weight(present=water),
                get_phase_weight(present=gas),
            )
        return QUANTITY_SURFACE_RATE, 1.0, 1.0, 1.0

    limit_row = inputs.active_limit_rows[well_row]
    if limit_row == UNSET_INT:
        return get_mode_quantity(well_row=well_row, mode=mode, inputs=inputs)

    kind = inputs.limit_kinds[limit_row]
    if kind == LIMIT_BHP:
        return QUANTITY_BHP, 1.0, 1.0, 1.0
    if kind == LIMIT_THP:
        return QUANTITY_THP, 1.0, 1.0, 1.0
    if kind == LIMIT_RATE:
        rate_quantity = inputs.limit_quantities[limit_row]
        oil, water, gas = get_quantity_phases(rate_quantity)  # type: ignore[arg-type]
        quantity = (
            QUANTITY_RESERVOIR_RATE
            if rate_quantity == RESERVOIR_QUANTITY
            else (QUANTITY_SURFACE_RATE)
        )
        return (
            quantity,
            get_phase_weight(present=oil),
            get_phase_weight(present=water),
            get_phase_weight(present=gas),
        )
    return QUANTITY_NONE, 1.0, 1.0, 1.0


@numba.njit(cache=True, error_model="numpy")
def get_rate_slope_by_bhp(
    well_row: Integer,
    quantity: Integer,
    oil: Number,
    water: Number,
    gas: Number,
    inputs: ResponseInputs,
) -> Number:
    """
    Reads how a rate, the sum of the phase rates a quantity counts, changes with the well's
    bottom-hole pressure.

    :param well_row: The well's row.
    :param quantity: `QUANTITY_RESERVOIR_RATE` or `QUANTITY_SURFACE_RATE`.
    :param oil: Weight of the oil rate.
    :param water: Weight of the water rate.
    :param gas: Weight of the gas rate.
    :param inputs: What the group response reads.
    :returns: The slope of the rate against the bottom-hole pressure.
    """
    if quantity == QUANTITY_RESERVOIR_RATE:
        slopes = inputs.dq_dbhp_well[well_row]
    else:
        slopes = inputs.dqs_dbhp_well[well_row]
    return oil * slopes[0] + water * slopes[1] + gas * slopes[2]


@numba.njit(cache=True, error_model="numpy")
def get_rate_slope_by_cell(
    connection_row: Integer,
    variable: Integer,
    quantity: Integer,
    oil: Number,
    water: Number,
    gas: Number,
    inputs: ResponseInputs,
) -> Number:
    """
    Reads how a rate, the sum of the phase rates a quantity counts, changes with one unknown of one
    connection's cell, with the bottom-hole pressure held.

    :param connection_row: The connection's row in the per-connection arrays.
    :param variable: The unknown: pressure, water saturation or the third unknown.
    :param quantity: `QUANTITY_RESERVOIR_RATE` or `QUANTITY_SURFACE_RATE`.
    :param oil: Weight of the oil rate.
    :param water: Weight of the water rate.
    :param gas: Weight of the gas rate.
    :param inputs: What the group response reads.
    :returns: The slope of the rate against the unknown.
    """
    if quantity == QUANTITY_RESERVOIR_RATE:
        slopes = inputs.dq_dx_well[connection_row]
    else:
        slopes = inputs.dqs_dx_well[connection_row]
    return oil * slopes[0, variable] + water * slopes[1, variable] + gas * slopes[2, variable]


@numba.njit(cache=True, error_model="numpy")
def get_partner_response(
    connection_row: Integer,
    variable: Integer,
    weight: Number,
    slope: Number,
    held_quantity: Integer,
    held_oil: Number,
    held_water: Number,
    held_gas: Number,
    held_slope: Number,
    inputs: ResponseInputs,
) -> Number:
    """
    Computes how a headroom member's bottom-hole pressure follows one unknown of the cell of one
    connection of a held member: the share of the held member's rate it makes up for, over how its
    own rate follows its pressure. A held member's rate follows its cell directly and through its
    own bottom-hole pressure. A value that is not finite counts as no slope.

    :param connection_row: The held member's connection, a row of the per-connection arrays.
    :param variable: The unknown: pressure, water saturation or the third unknown.
    :param weight: The headroom member's share of the weights of the members with headroom.
    :param slope: How the headroom member's controlled rate follows its bottom-hole pressure.
    :param held_quantity: `QUANTITY_RESERVOIR_RATE` or `QUANTITY_SURFACE_RATE`, the rate the group
        allocated the held member.
    :param held_oil: Weight of the oil rate in the held member's allocated rate.
    :param held_water: Weight of the water rate.
    :param held_gas: Weight of the gas rate.
    :param held_slope: How the held member's allocated rate follows its own bottom-hole pressure.
    :param inputs: What the group response reads.
    :returns: The response.
    """
    total = (
        get_rate_slope_by_cell(
            connection_row=connection_row,
            variable=variable,
            quantity=held_quantity,
            oil=held_oil,
            water=held_water,
            gas=held_gas,
            inputs=inputs,
        )
        + held_slope * inputs.bhp_response[connection_row, variable]
    )
    if not math.isfinite(total):
        total = 0.0
    return -weight * total / slope


@numba.njit(cache=True, error_model="numpy")
def classify_members(
    group_row: Integer, inputs: ResponseInputs, roles: IntArray[OneDimension]
) -> tuple[Integer, Integer, Number]:
    """
    Finds which members of a group are held to a pressure, which are held to a rate their own limits
    do not bind, and the weights of the second.

    :param group_row: The group.
    :param inputs: What the group response reads.
    :param roles: Written for the group's members, from their `member_offsets`, with `ROLE_*`.
    :returns: How many members are held, how many have headroom, and the sum of the headroom
        members' guide rates, an unset one counting as 1.
    """
    groups = inputs.groups
    group_mode = INJECTOR_GROUP_MODE
    if groups.group_kinds[group_row] != INJECTOR_KIND:
        group_mode = PRODUCER_GROUP_MODE

    held = 0
    headroom = 0
    total_weight = 0.0
    for position in range(groups.member_offsets[group_row], groups.member_offsets[group_row + 1]):
        member = groups.member_wells[position]
        roles[position] = ROLE_NONE
        if (
            groups.control_modes[member] != group_mode
            or inputs.group_control_modes[member] == UNSET_INT
        ):
            continue

        quantity, _, _, _ = get_control_quantity(well_row=member, inputs=inputs)
        if quantity == QUANTITY_BHP or quantity == QUANTITY_THP:
            roles[position] = ROLE_HELD
            held += 1
        elif (
            quantity == QUANTITY_SURFACE_RATE or quantity == QUANTITY_RESERVOIR_RATE
        ) and inputs.active_limit_rows[member] == UNSET_INT:
            # A member held by a rate limit of its own delivers that rate, whatever the group
            # asks, so what the others make up for does not reach it
            roles[position] = ROLE_HEADROOM
            headroom += 1
            weight = groups.guide_rates[member]
            total_weight += 1.0 if math.isnan(weight) else weight
    return held, headroom, total_weight  # type: ignore[return-value]


@numba.njit(cache=True, error_model="numpy")
def emit_group_entries(
    group_row: Integer,
    total_weight: Number,
    writing: Boolean,
    inputs: ResponseInputs,
    roles: IntArray[OneDimension],
    cursors: IntArray[OneDimension],
    partner_offsets: IntArray[OneDimension],
    partner_perforations: IntArray[OneDimension],
    partner_response: FloatArray[TwoDimensions],
) -> None:
    """
    Visits every entry a group gives its headroom members: for each, the connections of each held
    member, whose cells it follows. A first visit counts the entries of each well in
    `partner_offsets`, and a second writes them where `cursors` say.

    :param group_row: The group.
    :param total_weight: The sum of the headroom members' guide rates.
    :param writing: `False` to count, `True` to write.
    :param inputs: What the group response reads.
    :param roles: The `ROLE_*` of the group's members, from `classify_members`.
    :param cursors: Per well, where its next entry is written. Moved on by each write.
    :param partner_offsets: Counted into entry `well + 1` when not writing.
    :param partner_perforations: The perforation of the held member each entry follows.
    :param partner_response: How the well's bottom-hole pressure follows that perforation's cell.
    """
    groups = inputs.groups
    start = groups.member_offsets[group_row]
    end = groups.member_offsets[group_row + 1]
    for position in range(start, end):
        if roles[position] != ROLE_HEADROOM:
            continue

        member = groups.member_wells[position]
        weight = groups.guide_rates[member]
        weight = (1.0 if math.isnan(weight) else weight) / total_weight
        quantity, oil, water, gas = get_control_quantity(well_row=member, inputs=inputs)
        slope = get_rate_slope_by_bhp(
            well_row=member, quantity=quantity, oil=oil, water=water, gas=gas, inputs=inputs
        )
        if slope == 0.0 or not math.isfinite(slope):
            continue

        for held_position in range(start, end):
            if roles[held_position] != ROLE_HELD:
                continue

            held = groups.member_wells[held_position]
            mode = inputs.group_control_modes[held]
            if mode == UNSET_INT or math.isnan(inputs.bhps[held]):
                continue

            held_quantity, held_oil, held_water, held_gas = get_mode_quantity(
                well_row=held,
                mode=mode,  # type: ignore[arg-type]
                inputs=inputs,
            )
            if held_quantity != QUANTITY_SURFACE_RATE and held_quantity != QUANTITY_RESERVOIR_RATE:
                continue

            held_slope = get_rate_slope_by_bhp(
                well_row=held,
                quantity=held_quantity,
                oil=held_oil,
                water=held_water,
                gas=held_gas,
                inputs=inputs,
            )
            for connection in range(groups.well_offsets[held], groups.well_offsets[held + 1]):
                first = get_partner_response(
                    connection_row=connection,
                    variable=0,
                    weight=weight,  # type: ignore[arg-type]
                    slope=slope,
                    held_quantity=held_quantity,
                    held_oil=held_oil,
                    held_water=held_water,
                    held_gas=held_gas,
                    held_slope=held_slope,
                    inputs=inputs,
                )
                second = get_partner_response(
                    connection_row=connection,
                    variable=1,
                    weight=weight,  # type: ignore[arg-type]
                    slope=slope,
                    held_quantity=held_quantity,
                    held_oil=held_oil,
                    held_water=held_water,
                    held_gas=held_gas,
                    held_slope=held_slope,
                    inputs=inputs,
                )
                third = get_partner_response(
                    connection_row=connection,
                    variable=2,
                    weight=weight,  # type: ignore[arg-type]
                    slope=slope,
                    held_quantity=held_quantity,
                    held_oil=held_oil,
                    held_water=held_water,
                    held_gas=held_gas,
                    held_slope=held_slope,
                    inputs=inputs,
                )
                if first == 0.0 and second == 0.0 and third == 0.0:
                    continue

                if writing:
                    entry = cursors[member]
                    partner_perforations[entry] = connection
                    partner_response[entry, 0] = first
                    partner_response[entry, 1] = second
                    partner_response[entry, 2] = third
                    cursors[member] += 1
                else:
                    partner_offsets[member + 1] += 1


@numba.njit(cache=True, error_model="numpy")
def fill_group_partners_kernel(
    inputs: ResponseInputs,
    scratch: ResponseScratch,
    partner_offsets: IntArray[OneDimension],
    partner_perforations: IntArray[OneDimension],
    partner_response: FloatArray[TwoDimensions],
) -> Integer:
    """
    Fills each well's group partners: the connections of the members of its group that sit at a
    limit, and how its bottom-hole pressure follows their cells, so that its control, whose target
    moves with their rates, stays met. The entries of a well are in the order of the groups, then
    of the held members, then of their connections.

    :param inputs: What the group response reads.
    :param scratch: The group response buffers.
    :param partner_offsets: Shape `(n_wells + 1,)`. Written: well `w`'s entries are
        `partner_offsets[w]:partner_offsets[w + 1]`.
    :param partner_perforations: Written, the perforation each entry follows.
    :param partner_response: Written, shape `(capacity, 3)`.
    :returns: `0`, or `OVERFLOW` if the entries do not fit, in which case only the offsets are
        written.
    """
    groups = inputs.groups
    n_wells = partner_offsets.shape[0] - 1
    for well_row in range(n_wells + 1):
        partner_offsets[well_row] = 0

    for writing in (False, True):
        if writing:
            for well_row in range(n_wells):
                partner_offsets[well_row + 1] += partner_offsets[well_row]
            if partner_offsets[n_wells] > partner_perforations.shape[0]:
                return OVERFLOW
            for well_row in range(n_wells):
                scratch.cursors[well_row] = partner_offsets[well_row]

        for group_row in range(groups.group_kinds.shape[0]):
            if math.isnan(groups.group_targets[group_row]):
                continue

            held, headroom, total_weight = classify_members(
                group_row=group_row, inputs=inputs, roles=scratch.roles
            )
            if held == 0 or headroom == 0:
                continue

            emit_group_entries(
                group_row=group_row,
                total_weight=total_weight,
                writing=writing,
                inputs=inputs,
                roles=scratch.roles,
                cursors=scratch.cursors,
                partner_offsets=partner_offsets,
                partner_perforations=partner_perforations,
                partner_response=partner_response,
            )
    return 0


def fill_group_partners(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    bhp_response: FloatArray[TwoDimensions],
    partner_offsets: IntArray[OneDimension],
    partner_perforations: IntArray[OneDimension],
    partner_response: FloatArray[TwoDimensions],
    plan_cache: dict[str, typing.Any],
) -> None:
    """
    Fills each well's group partners, as `fill_group_partners_kernel` does. A system with no
    groups gives every well none.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace, solved with its derivatives.
    :param bhp_response: Shape `(n_perforations, 3)`. How each well's bottom-hole pressure follows
        its cells, computed first.
    :param partner_offsets: Shape `(n_wells + 1,)`. Written.
    :param partner_perforations: Written.
    :param partner_response: Written.
    :param plan_cache: Where the compiled passes keep what they reuse between calls.
    :raises ValidationError: If the entries do not fit the arrays they are written to.
    """
    if compiled_system.group_controls is None:
        partner_offsets[:] = 0
        return

    code = fill_group_partners_kernel(
        inputs=build_response_inputs(
            compiled_system=compiled_system, workspace=workspace, bhp_response=bhp_response
        ),
        scratch=get_response_scratch(compiled_system=compiled_system, plan_cache=plan_cache),
        partner_offsets=partner_offsets,
        partner_perforations=partner_perforations,
        partner_response=partner_response,
    )
    if code == OVERFLOW:
        raise ValidationError(
            f"The group partners need {int(partner_offsets[-1])} entries but the buffers hold "
            f"{partner_perforations.shape[0]}."
        )
