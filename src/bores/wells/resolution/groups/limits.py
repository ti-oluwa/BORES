"""
Well group-level economic-limit enforcement, compiled.

Checked after a group's member wells have already been resolved for the current timestep. The
groups with limits are judged in one compiled call, in the order of the groups.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import StopSimulation, ValidationError
from bores.simulation.runspec.options.wells import WellSolveOptions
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
from bores.wells.resolution.controls import check_economic_violation
from bores.wells.resolution.groups.allocation import (
    allocate_group,
    redistribute_group,
)
from bores.wells.resolution.groups.rounds import (
    INTERRUPT_GUIDE_RATES,
    INTERRUPT_WELL,
    STATE_GROUP,
    STATE_INTERRUPT,
    GroupPass,
    GroupScratch,
    build_group_pass,
    raise_interruption,
    report_resolved_again,
    solve_group_rows,
)
from bores.wells.resolution.status import INVALID_GUIDE_RATES, format_failure
from bores.wells.resolution.sweep.plan import WellPass
from bores.wells.runtime.compile import (
    UNSET_INT,
    CompiledWellSystem,
    EconomicQuantityTag,
    WorkoverActionTag,
)
from bores.wells.runtime.workspace import WellsWorkspace

__all__ = [
    "GroupEconomicLimitOutcome",
    "LimitScratch",
    "build_limit_scratch",
    "enforce_groups",
    "get_limit_scratch",
]

WORKOVER_NONE = int(WorkoverActionTag.NONE)
WORKOVER_RATE = int(WorkoverActionTag.RATE)

LIMIT_STATE_SIZE = 2
"""How many counters a `LimitScratch.state` holds."""

LIMIT_STATE_STOP = 0
"""Why the run must end, one of the `STOP_*` kinds, `STOP_NONE` while it need not."""

LIMIT_STATE_GROUP = 1
"""The row of the group whose limit ends the run."""

STOP_NONE = 0
"""No limit that ends the run was breached."""

STOP_RATE = 1
"""A group breached a limit flagged to end the run, whose workover action is to cut its rate."""

STOP_NO_MEMBER = 2
"""A group breached a limit flagged to end the run, with no member left to shut."""

STOP_SHUT_MEMBER = 3
"""A group breached a limit flagged to end the run, and a member was shut in."""


class GroupEconomicLimitOutcome(typing.NamedTuple):
    """Result of the enforcement of one group's limits."""

    satisfied: Boolean
    """Whether every one of this group's `GECON` limits is satisfied when the call returns."""

    shut_wells: tuple[str, ...]
    """Names of member wells shut this call, in the order they were shut."""

    rate_cutback_applied: Boolean
    """Whether this call cut the group's own `target_rate` (`workover_action` was `RATE`)."""

    reallocated_wells: tuple[str, ...]
    """
    Names of `GRUP`-mode member wells whose target was recomputed and who
    were actually re-resolved this call, following a shut-in or a rate cutback.
    """


class LimitScratch(typing.NamedTuple):
    """
    The buffers the group limit enforcement works in, made once for a system and reused by every
    call. A group's entries start at its `member_offsets`.
    """

    open_rows: IntArray[OneDimension]
    """The members still open, in the order of the group's members."""

    working_rows: IntArray[OneDimension]
    """The members a reallocation gave a share and that are open."""

    shut_rows: IntArray[OneDimension]
    """The members shut in, in the order they were shut."""

    reallocated_rows: IntArray[OneDimension]
    """The members reallocated and solved again, each once, in the order they first were."""

    shut_counts: IntArray[OneDimension]
    """Per group, how many members were shut in."""

    reallocated_counts: IntArray[OneDimension]
    """Per group, how many members were reallocated."""

    satisfied: IntArray[OneDimension]
    """Per group, whether every limit is satisfied."""

    cutbacks: IntArray[OneDimension]
    """Per group, whether its target was cut."""

    judged: IntArray[OneDimension]
    """Per group, whether its limits were judged in this call."""

    state: IntArray[OneDimension]
    """The `LIMIT_STATE_*` counters."""


def build_limit_scratch(*, compiled_system: CompiledWellSystem) -> LimitScratch:
    """
    Allocates the buffers of the group limit enforcement for a system.

    :param compiled_system: The compiled well system, with group controls.
    :returns: Buffers sized by the system's groups and members.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    n_groups = len(group_controls.names)
    n_members = int(group_controls.member_well_indices.shape[0])
    return LimitScratch(
        open_rows=np.zeros(n_members, dtype=np.int64),
        working_rows=np.zeros(n_members, dtype=np.int64),
        shut_rows=np.zeros(n_members, dtype=np.int64),
        reallocated_rows=np.zeros(n_members, dtype=np.int64),
        shut_counts=np.zeros(n_groups, dtype=np.int64),
        reallocated_counts=np.zeros(n_groups, dtype=np.int64),
        satisfied=np.zeros(n_groups, dtype=np.int64),
        cutbacks=np.zeros(n_groups, dtype=np.int64),
        judged=np.zeros(n_groups, dtype=np.int64),
        state=np.zeros(LIMIT_STATE_SIZE, dtype=np.int64),
    )


def get_limit_scratch(
    *, compiled_system: CompiledWellSystem, plan_cache: dict[str, typing.Any] | None
) -> LimitScratch:
    """
    Finds the buffers of the group limit enforcement, which are made once and kept in `plan_cache`
    for as long as the system's groups and members keep their counts.

    :param compiled_system: The compiled well system, with group controls.
    :param plan_cache: Where the compiled passes keep what they reuse between calls, or `None`.
    :returns: The buffers.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    shape = (len(group_controls.names), int(group_controls.member_well_indices.shape[0]))
    if plan_cache is not None:
        kept = plan_cache.get("limit_scratch")
        if kept is not None and kept[0] == shape:
            return kept[1]

    scratch = build_limit_scratch(compiled_system=compiled_system)
    if plan_cache is not None:
        plan_cache["limit_scratch"] = (shape, scratch)
    return scratch


@numba.njit(cache=True, error_model="numpy")
def sum_member_rates(
    surface_oil_rates: NumberArray[OneDimension],
    surface_water_rates: NumberArray[OneDimension],
    surface_gas_rates: NumberArray[OneDimension],
    members: IntArray[OneDimension],
) -> PhaseValues:
    """
    Sums the surface-condition rates of the given wells.

    :param surface_oil_rates: Every well's resolved surface oil rate, indexed by well row.
    :param surface_water_rates: Every well's resolved surface water rate, indexed by well row.
    :param surface_gas_rates: Every well's resolved surface gas rate, indexed by well row.
    :param members: Well rows to sum over.
    :returns: The summed `PhaseValues`.
    """
    oil = 0.0
    water = 0.0
    gas = 0.0
    for position in range(members.shape[0]):
        well_row = members[position]
        oil += surface_oil_rates[well_row]
        water += surface_water_rates[well_row]
        gas += surface_gas_rates[well_row]
    return PhaseValues(oil=oil, water=water, gas=gas)  # type: ignore[arg-type]


@numba.njit(cache=True, error_model="numpy")
def select_open_members(
    member_indices: IntArray[OneDimension],
    well_kinds: IntArray[OneDimension],
    expected_well_kind: Integer,
    economic_shutins: IntArray[OneDimension],
    bhps: NumberArray[OneDimension],
    open_rows: IntArray[OneDimension],
) -> Integer:
    """
    Picks the group members that are still open: of the group's own well kind, not shut in
    economically, and resolved this pass (a resolved well has a bottom-hole pressure).

    :param member_indices: Well rows of the group's members.
    :param well_kinds: Every well's kind tag, indexed by well row.
    :param expected_well_kind: The `WellKind` the group's members must be.
    :param economic_shutins: Every well's economic shut-in flag, indexed by well row.
    :param bhps: Every well's resolved bottom-hole pressure, indexed by well row.
    :param open_rows: Written, from the start, with the open members' well rows, in the order of
        `member_indices`. At least as long as `member_indices`.
    :returns: How many members are open.
    """
    count = 0
    for position in range(member_indices.shape[0]):
        well_row = member_indices[position]
        if (
            well_kinds[well_row] == expected_well_kind
            and economic_shutins[well_row] == 0
            and not math.isnan(bhps[well_row])
        ):
            open_rows[count] = well_row
            count += 1
    return count


@numba.njit(cache=True, error_model="numpy")
def find_lowest_guide_rate_member(
    members: IntArray[OneDimension], guide_rates: NumberArray[OneDimension]
) -> Integer:
    """
    Finds the member with the lowest guide rate, the first to shut in when a group limit is
    breached. A `NaN` guide rate counts as 1, the same default weight group allocation uses. The
    first of equally weighted members wins.

    :param members: Well rows to choose from. Must not be empty.
    :param guide_rates: Every well's guide rate, indexed by well row.
    :returns: The chosen member's position in `members`.
    """
    best_position = 0
    best_weight = guide_rates[members[0]]
    if math.isnan(best_weight):
        best_weight = 1.0

    for position in range(1, members.shape[0]):
        weight = guide_rates[members[position]]
        if math.isnan(weight):
            weight = 1.0
        if weight < best_weight:
            best_weight = weight
            best_position = position
    return best_position


@numba.njit(cache=True, error_model="numpy")
def shut_in_member_well(well_row: Integer, group_pass: GroupPass) -> None:
    """
    Zeroes one member well's rates in place, well-level and per-connection, as the economic
    shut-in of a well does. Leaves `active_limit_rows` untouched, since that indexes the well's own
    limit rows, a different space from the group limit row that triggered this shut-in.

    :param well_row: The member well being shut in.
    :param group_pass: The pass, whose outputs and group allocation are written.
    """
    outputs = group_pass.outputs
    outputs.economic_shutins[well_row] = 1
    group_pass.group_control_modes[well_row] = UNSET_INT
    group_pass.group_target_rates[well_row] = np.nan
    outputs.oil_rates[well_row] = 0.0
    outputs.water_rates[well_row] = 0.0
    outputs.gas_rates[well_row] = 0.0
    outputs.surface_oil_rates[well_row] = 0.0
    outputs.surface_water_rates[well_row] = 0.0
    outputs.surface_gas_rates[well_row] = 0.0

    offsets = group_pass.groups.well_offsets
    for row in range(offsets[well_row], offsets[well_row + 1]):
        if not math.isnan(outputs.connection_pressures[row]):
            outputs.connection_oil_rates[row] = 0.0
            outputs.connection_water_rates[row] = 0.0
            outputs.connection_gas_rates[row] = 0.0


@numba.njit(cache=True, error_model="numpy")
def contains_row(rows: IntArray[OneDimension], count: Integer, well_row: Integer) -> Boolean:
    """
    Whether a well is among the first `count` entries of a list.

    :param rows: The list.
    :param count: How many entries are in use.
    :param well_row: The well to look for.
    :returns: `True` if it is there.
    """
    for position in range(count):
        if rows[position] == well_row:
            return True
    return False


@numba.njit(cache=True, error_model="numpy")
def reallocate_group(
    group_row: Integer,
    group_pass: GroupPass,
    scratch: GroupScratch,
    limit_scratch: LimitScratch,
    open_count: Integer,
    maximum_iterations: Integer,
    tolerance: Number,
    retire_short: Boolean,
    thread_count: Integer,
    chunk_size: Integer,
) -> Boolean:
    """
    Allocates a group's current target again across its members that are under group control,
    solves the ones that are still open, and redistributes any shortfall they leave, so the
    group's total reflects freshly solved rates on the next check. A group with no allocatable
    target is left as it is.

    :param group_row: The group.
    :param group_pass: The pass.
    :param scratch: The group buffers.
    :param limit_scratch: The limit buffers, whose open members of the group are read and whose
        list of reallocated members is added to.
    :param open_count: How many members are open.
    :param maximum_iterations: How many rounds of redistribution at most.
    :param tolerance: Relative tolerance on a member reaching its target.
    :param retire_short: Whether a member that falls short stops being given more.
    :param thread_count: How many threads solve a round.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: `True` if the loops must stop: a round failed, a limit ends the run, or the members
        have no positive guide rate to share the target by.
    """
    groups = group_pass.groups
    start = groups.member_offsets[group_row]
    end = groups.member_offsets[group_row + 1]
    count, code = allocate_group(
        group_row=group_row,
        groups=groups,
        economic_shutins=group_pass.outputs.economic_shutins,
        group_control_modes=group_pass.group_control_modes,
        group_target_rates=group_pass.group_target_rates,
        rows=scratch.allocated_rows[start:end],  # type: ignore[arg-type]
    )
    if code != 0:
        scratch.state[STATE_INTERRUPT] = INTERRUPT_GUIDE_RATES
        scratch.state[STATE_GROUP] = group_row
        return True

    working = limit_scratch.working_rows[start:end]
    open_rows = limit_scratch.open_rows[start:end]
    working_count = 0
    for position in range(max(count, 0)):
        well_row = scratch.allocated_rows[start + position]
        if contains_row(rows=open_rows, count=open_count, well_row=well_row):  # type: ignore[arg-type]
            working[working_count] = well_row
            working_count += 1

    if solve_group_rows(
        group_row=group_row,
        group_pass=group_pass,
        scratch=scratch,
        rows=working,  # type: ignore[arg-type]
        count=working_count,
        thread_count=thread_count,
        chunk_size=chunk_size,
    ):
        return True

    if redistribute_group(
        group_row=group_row,
        group_pass=group_pass,
        scratch=scratch,
        members=working[:working_count],  # type: ignore[arg-type]
        actual_rates=scratch.actual_rates[start : start + working_count],  # type: ignore[arg-type]
        headroom_rows=scratch.headroom_rows[start : start + working_count],  # type: ignore[arg-type]
        retired=scratch.retired[start : start + working_count],  # type: ignore[arg-type]
        maximum_iterations=maximum_iterations,  # type: ignore[arg-type]
        tolerance=tolerance,
        retire_short=retire_short,
        thread_count=thread_count,
        chunk_size=chunk_size,
    ):
        return True

    reallocated = limit_scratch.reallocated_rows[start:end]
    reallocated_count = limit_scratch.reallocated_counts[group_row]
    for position in range(working_count):
        if not contains_row(rows=reallocated, count=reallocated_count, well_row=working[position]):  # type: ignore[arg-type]
            reallocated[reallocated_count] = working[position]
            reallocated_count += 1
    limit_scratch.reallocated_counts[group_row] = reallocated_count
    return False


@numba.njit(cache=True, error_model="numpy")
def enforce_group(
    group_row: Integer,
    group_pass: GroupPass,
    scratch: GroupScratch,
    limit_scratch: LimitScratch,
    cutback_factor: Number,
    maximum_iterations: Integer,
    tolerance: Number,
    retire_short: Boolean,
    thread_count: Integer,
    chunk_size: Integer,
) -> Boolean:
    """
    Checks one group's own limits against its members' resolved rates and drives it to a
    satisfied state.

    A group below a minimum oil or gas rate has every well in it shut, producers and injectors,
    unless its action is `RATE` or `NONE`. Another violated limit whose workover action is to shut
    a well (`WELL`, `PLUG`, `CON`, `PLUS_CON`) shuts in the open member with the lowest guide
    rate. A `RATE` action cuts the group's own
    target by `cutback_factor`. Either is followed by a reallocation of the group's target across
    its remaining members and a solve of the ones affected, before the limits are checked again,
    so a shut-in or cutback is never left half applied. A limit whose action is `NONE` is tracked
    and left violated. This repeats until the limits are satisfied, no member is left to shut, or
    `maximum_iterations` rounds are used.

    :param group_row: The group.
    :param group_pass: The pass.
    :param scratch: The group buffers.
    :param limit_scratch: The limit buffers, which keep what was done.
    :param cutback_factor: What a `RATE` action multiplies the group's target by.
    :param maximum_iterations: How many rounds at most.
    :param tolerance: Relative tolerance on a member reaching its target.
    :param retire_short: Whether a member that falls short stops being given more.
    :param thread_count: How many threads solve a round.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: `True` if the loops must stop: a round failed, a limit that ends the run was
        breached (`limit_scratch.state`), or the members have no positive guide rate to share the
        target by.
    """
    groups = group_pass.groups
    limits = groups.limits
    outputs = group_pass.outputs
    limits_start = limits.group_offsets[group_row]
    limits_end = limits.group_offsets[group_row + 1]
    start = groups.member_offsets[group_row]
    end = groups.member_offsets[group_row + 1]
    limit_scratch.shut_counts[group_row] = 0
    limit_scratch.reallocated_counts[group_row] = 0
    limit_scratch.cutbacks[group_row] = 0
    limit_scratch.satisfied[group_row] = 1

    open_rows = limit_scratch.open_rows[start:end]
    open_count = select_open_members(
        member_indices=groups.member_wells[start:end],  # type: ignore[arg-type]
        well_kinds=groups.well_kinds,
        expected_well_kind=groups.group_kinds[group_row],
        economic_shutins=outputs.economic_shutins,
        bhps=outputs.bhps,
        open_rows=open_rows,  # type: ignore[arg-type]
    )

    for _ in range(maximum_iterations):
        rates = sum_member_rates(
            surface_oil_rates=outputs.surface_oil_rates,
            surface_water_rates=outputs.surface_water_rates,
            surface_gas_rates=outputs.surface_gas_rates,
            members=open_rows[:open_count],  # type: ignore[arg-type]
        )
        violated = check_economic_violation(
            limits=limits,
            limits_start=limits_start,
            limits_end=limits_end,
            rates=rates,
            skip_unenforced=False,
        )
        if violated == UNSET_INT:
            limit_scratch.satisfied[group_row] = 1
            return False

        action = limits.workover_actions[violated]
        end_run = limits.end_run_flags[violated] != 0
        if action == WORKOVER_NONE:
            limit_scratch.satisfied[group_row] = 0
            return False

        if action == WORKOVER_RATE:
            if end_run:
                limit_scratch.state[LIMIT_STATE_STOP] = STOP_RATE
                limit_scratch.state[LIMIT_STATE_GROUP] = group_row
                return True
            groups.group_targets[group_row] *= cutback_factor
            limit_scratch.cutbacks[group_row] = 1
        elif open_count > 0 and (
            limits.quantities[violated] == EconomicQuantityTag.OIL_RATE
            or limits.quantities[violated] == EconomicQuantityTag.GAS_RATE
        ):
            for position in range(start, end):
                member = groups.member_wells[position]
                if outputs.economic_shutins[member] != 0:
                    continue
                shut_in_member_well(well_row=member, group_pass=group_pass)
                limit_scratch.shut_rows[start + limit_scratch.shut_counts[group_row]] = member
                limit_scratch.shut_counts[group_row] += 1
            if end_run:
                limit_scratch.state[LIMIT_STATE_STOP] = STOP_SHUT_MEMBER
                limit_scratch.state[LIMIT_STATE_GROUP] = group_row
                return True
            limit_scratch.satisfied[group_row] = 0
            return False
        else:
            if open_count == 0:
                if end_run:
                    limit_scratch.state[LIMIT_STATE_STOP] = STOP_NO_MEMBER
                    limit_scratch.state[LIMIT_STATE_GROUP] = group_row
                    return True
                limit_scratch.satisfied[group_row] = 0
                return False

            position = find_lowest_guide_rate_member(
                members=open_rows[:open_count],  # type: ignore[arg-type]
                guide_rates=groups.guide_rates,
            )
            candidate = open_rows[position]
            shut_in_member_well(well_row=candidate, group_pass=group_pass)
            limit_scratch.shut_rows[start + limit_scratch.shut_counts[group_row]] = candidate
            limit_scratch.shut_counts[group_row] += 1
            for index in range(position, open_count - 1):
                open_rows[index] = open_rows[index + 1]
            open_count -= 1

            if end_run:
                limit_scratch.state[LIMIT_STATE_STOP] = STOP_SHUT_MEMBER
                limit_scratch.state[LIMIT_STATE_GROUP] = group_row
                return True

        if reallocate_group(
            group_row=group_row,
            group_pass=group_pass,
            scratch=scratch,
            limit_scratch=limit_scratch,
            open_count=open_count,
            maximum_iterations=maximum_iterations,
            tolerance=tolerance,
            retire_short=retire_short,
            thread_count=thread_count,
            chunk_size=chunk_size,
        ):
            return True

    rates = sum_member_rates(
        surface_oil_rates=outputs.surface_oil_rates,
        surface_water_rates=outputs.surface_water_rates,
        surface_gas_rates=outputs.surface_gas_rates,
        members=open_rows[:open_count],  # type: ignore[arg-type]
    )
    still_violated = (
        check_economic_violation(
            limits=limits,
            limits_start=limits_start,
            limits_end=limits_end,
            rates=rates,
            skip_unenforced=False,
        )
        != UNSET_INT
    )
    limit_scratch.satisfied[group_row] = 0 if still_violated else 1
    return False


@numba.njit(cache=True, error_model="numpy")
def enforce_groups_kernel(
    group_pass: GroupPass,
    scratch: GroupScratch,
    limit_scratch: LimitScratch,
    cutback_factor: Number,
    maximum_iterations: Integer,
    tolerance: Number,
    retire_short: Boolean,
    thread_count: Integer,
    chunk_size: Integer,
) -> None:
    """
    Enforces the limits of every group that has any, one group after the other, in the order of
    the groups. The loop stops at the first round that fails, the first limit that ends the run,
    and the first group with no positive guide rate to share its target by.

    :param group_pass: The pass, after the wells were solved and redistributed.
    :param scratch: The group buffers.
    :param limit_scratch: The limit buffers, cleared first.
    :param cutback_factor: What a `RATE` action multiplies a group's target by.
    :param maximum_iterations: How many rounds at most for each group.
    :param tolerance: Relative tolerance on a member reaching its target.
    :param retire_short: Whether a member that falls short stops being given more.
    :param thread_count: How many threads solve a round.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    """
    for index in range(limit_scratch.state.shape[0]):
        limit_scratch.state[index] = 0
    for group_row in range(limit_scratch.judged.shape[0]):
        limit_scratch.judged[group_row] = 0

    offsets = group_pass.groups.limits.group_offsets
    for group_row in range(offsets.shape[0] - 1):
        if offsets[group_row] == offsets[group_row + 1]:
            continue
        limit_scratch.judged[group_row] = 1
        if enforce_group(
            group_row=group_row,
            group_pass=group_pass,
            scratch=scratch,
            limit_scratch=limit_scratch,
            cutback_factor=cutback_factor,
            maximum_iterations=maximum_iterations,
            tolerance=tolerance,
            retire_short=retire_short,
            thread_count=thread_count,
            chunk_size=chunk_size,
        ):
            return


def enforce_groups(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    wells_pass: WellPass,
    scratch: GroupScratch,
    limit_scratch: LimitScratch,
) -> dict[str, GroupEconomicLimitOutcome]:
    """
    Checks every group's own `GECON` limits against its member wells' resolved rates, and drives
    each to a satisfied state, shutting the member with the lowest guide rate, cutting the group's
    target, or both, as its limits say.

    A well shut for a `WELL`, `PLUG`, `CON` or `PLUS_CON` action is shut whole, as per-connection
    shut-in is not enforced at the well level. For `NONE` the limit is left violated and nothing is
    changed. After every shut-in or cutback the group's target is allocated again across its
    remaining members, which are solved again, up to `options.maximum_well_iterations` times.

    :param compiled_system: The compiled well system, with group controls. A rate cutback lowers a
        group's target in it for good.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param options: Supplies `group_rate_cutback_factor`, `maximum_well_iterations`,
        `well_convergence_tolerance` and `parallel_chunk_size`.
    :param wells_pass: The pass the wells were solved in, which the members are solved again in.
    :param scratch: The group buffers.
    :param limit_scratch: The limit buffers.
    :returns: What was done to each group that has limits, by the group's name.
    :raises StopSimulation: If a violated limit flagged to end the run breaches, with no further
        member to shut, immediately after shutting one, or immediately for a rate cutback.
    :raises ValidationError: Naming the group, if its members have no positive guide rate to share
        its target by.
    :raises BORESError: The exception of the first member that failed, naming it and its group.
    """
    group_pass = build_group_pass(
        compiled_system=compiled_system, workspace=workspace, wells_pass=wells_pass
    )
    with parallel_chunks(chunk_size=options.parallel_chunk_size):
        enforce_groups_kernel(
            group_pass=group_pass,
            scratch=scratch,
            limit_scratch=limit_scratch,
            cutback_factor=options.group_rate_cutback_factor,
            maximum_iterations=options.maximum_well_iterations,
            tolerance=options.well_convergence_tolerance,
            retire_short=options.retire_short_group_members,
            thread_count=numba.get_num_threads(),
            chunk_size=options.parallel_chunk_size,
        )

    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    names = compiled_system.names
    if scratch.state[STATE_INTERRUPT] == INTERRUPT_WELL:
        raise_interruption(
            compiled_system=compiled_system,
            workspace=workspace,
            wells_pass=wells_pass,
            scratch=scratch,
        )
    if scratch.state[STATE_INTERRUPT] == INTERRUPT_GUIDE_RATES:
        name = group_controls.names[scratch.state[STATE_GROUP]]
        raise ValidationError(f"Group {name!r}: " + format_failure(code=INVALID_GUIDE_RATES))

    stop = int(limit_scratch.state[LIMIT_STATE_STOP])
    if stop != STOP_NONE:
        group_row = int(limit_scratch.state[LIMIT_STATE_GROUP])
        name = group_controls.names[group_row]
        start = int(group_controls.member_offsets[group_row])
        if stop == STOP_RATE:
            raise StopSimulation(
                f"Group {name!r} breached a `GECON` limit flagged to "
                "end the run (workover action RATE)."
            )
        if stop == STOP_NO_MEMBER:
            raise StopSimulation(
                f"Group {name!r} breached a `GECON` limit flagged to "
                "end the run, with no eligible member well left to shut."
            )
        shut = names[limit_scratch.shut_rows[start + limit_scratch.shut_counts[group_row] - 1]]
        raise StopSimulation(
            f"Group {name!r} breached a `GECON` limit flagged to end "
            f"the run; shut in well {shut!r}."
        )

    report_resolved_again(
        compiled_system=compiled_system,
        workspace=workspace,
        wells_pass=wells_pass,
        scratch=scratch,
    )
    outcomes: dict[str, GroupEconomicLimitOutcome] = {}
    offsets = group_controls.member_offsets
    for group_row in np.flatnonzero(limit_scratch.judged).tolist():
        start = int(offsets[group_row])
        shut_count = int(limit_scratch.shut_counts[group_row])
        reallocated_count = int(limit_scratch.reallocated_counts[group_row])
        outcomes[group_controls.names[group_row]] = GroupEconomicLimitOutcome(
            satisfied=bool(limit_scratch.satisfied[group_row]),
            shut_wells=tuple(
                names[row] for row in limit_scratch.shut_rows[start : start + shut_count]
            ),
            rate_cutback_applied=bool(limit_scratch.cutbacks[group_row]),
            reallocated_wells=tuple(
                names[row]
                for row in limit_scratch.reallocated_rows[start : start + reallocated_count]
            ),
        )
    return outcomes
