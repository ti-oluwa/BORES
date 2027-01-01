"""
Group control target allocation and redistribution, compiled.

A group's target rate is split across its members that are under group control by guide rate
(`allocate_groups`), each member then switching to the rate control the group's own mode names. A
member that cannot reach its share leaves the group short of its target. `redistribute_groups`
lowers its target to what it delivers and gives the shortfall to the members that still have
headroom, solving them again, until the shortfall clears. Both run over every group in one compiled
call, in the order of the groups.

References:


Method: the group target is shared by guide rate and the shortfall of members that cannot deliver
is given to those with headroom, iterating until it clears. This follows the documented group
control behaviour; no paper is cited.
"""

import math
import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.simulation.runspec.options.wells import WellSolveOptions
from bores.types import Boolean, IntArray, Integer, Number, NumberArray, OneDimension
from bores.utils import parallel_chunks
from bores.wells.resolution.groups.potentials import fill_group_weights
from bores.wells.resolution.groups.rounds import (
    INJECTOR_GROUP_MODE,
    INJECTOR_KIND,
    INJECTOR_TARGET_MODES,
    INTERRUPT_GUIDE_RATES,
    INTERRUPT_WELL,
    PRODUCER_GROUP_MODE,
    PRODUCER_TARGET_MODES,
    STATE_ALLOCATED_GROUPS,
    STATE_GROUP,
    STATE_INTERRUPT,
    GroupInputs,
    GroupPass,
    GroupScratch,
    build_group_inputs,
    build_group_pass,
    get_group_controlled_rate,
    is_flowing_well,
    raise_interruption,
    report_resolved_again,
    solve_group_rows,
)
from bores.wells.resolution.status import INVALID_GUIDE_RATES, format_failure
from bores.wells.resolution.sweep.plan import WellPass
from bores.wells.runtime.compile import UNSET_INT, CompiledWellSystem
from bores.wells.runtime.workspace import WellsWorkspace

__all__ = ["allocate_groups", "redistribute_groups"]


@numba.njit(cache=True, error_model="numpy")
def assign_group_shares(
    target_rates: npt.NDArray,
    control_modes: npt.NDArray,
    guide_rates: npt.NDArray,
    members: npt.NDArray,
    group_target_rate: Number,
    target_mode_tag: Integer,
) -> Integer:
    """
    Splits a group's target rate across its members by guide rate, and switches each member to
    the concrete rate control mode that target is in.

    :param target_rates: Every well's target rate, indexed by well row. Set in place for each
        member.
    :param control_modes: Every well's control mode tag, indexed by well row. Set in place for
        each member.
    :param guide_rates: Every well's guide rate, indexed by well row. A `NaN` guide rate counts
        as 1.
    :param members: Well rows to allocate to. Must not be empty.
    :param group_target_rate: The group's target rate to split.
    :param target_mode_tag: The control mode tag each member is switched to.
    :returns: `0`, or `INVALID_GUIDE_RATES` if a weight is negative or the weights do not add up
        to a positive number, in which case nothing is written.
    """
    total_weight = 0.0
    for position in range(members.shape[0]):
        weight = guide_rates[members[position]]
        weight = 1.0 if math.isnan(weight) else weight
        if weight < 0.0:
            return INVALID_GUIDE_RATES
        total_weight += weight
    if not (total_weight > 0.0 and math.isfinite(total_weight)):
        return INVALID_GUIDE_RATES

    for position in range(members.shape[0]):
        well_row = members[position]
        weight = guide_rates[well_row]
        weight = 1.0 if math.isnan(weight) else weight
        target_rates[well_row] = group_target_rate * (weight / total_weight)
        control_modes[well_row] = target_mode_tag
    return 0


@numba.njit(cache=True, error_model="numpy")
def allocate_group(
    group_row: Integer,
    groups: GroupInputs,
    economic_shutins: IntArray[OneDimension],
    group_control_modes: IntArray[OneDimension],
    group_target_rates: NumberArray[OneDimension],
    rows: IntArray[OneDimension],
) -> tuple[Integer, Integer]:
    """
    Allocates one group's current target rate across its members that are under group control,
    by guide rate. A member that is shut in by an economic limit, or has no connection that flows,
    is left out of both the weighting and the allocation, whatever its own control mode says.

    :param group_row: The group.
    :param groups: The system's arrays.
    :param economic_shutins: Per well, whether an economic limit has shut it in.
    :param group_control_modes: Per well, written with the mode its group gives it.
    :param group_target_rates: Per well, written with its share of the target.
    :param rows: Written, from the start, with the members that were given a share. At least as
        long as the group's members.
    :returns: How many members were given a share, `-1` for a group whose mode has no allocatable
        target or that has no target, and the code of the failure, `0` for none.
    """
    if groups.group_kinds[group_row] == INJECTOR_KIND:
        target_mode = INJECTOR_TARGET_MODES[groups.group_modes[group_row]]
        group_tag = INJECTOR_GROUP_MODE
    else:
        target_mode = PRODUCER_TARGET_MODES[groups.group_modes[group_row]]
        group_tag = PRODUCER_GROUP_MODE
    if target_mode == UNSET_INT:
        return -1, 0

    target_rate = groups.group_targets[group_row]
    if math.isnan(target_rate):
        return -1, 0

    expected_kind = groups.group_kinds[group_row]
    count = 0
    for position in range(groups.member_offsets[group_row], groups.member_offsets[group_row + 1]):
        well_row = groups.member_wells[position]
        if (
            groups.well_kinds[well_row] == expected_kind
            and groups.control_modes[well_row] == group_tag
            and economic_shutins[well_row] == 0
            and is_flowing_well(well_row=well_row, groups=groups)
        ):
            rows[count] = well_row
            count += 1

    if count == 0:
        return 0, 0

    fill_group_weights(group_row=group_row, target_mode=target_mode, groups=groups)  # type: ignore[arg-type]
    code = assign_group_shares(
        target_rates=group_target_rates,
        control_modes=group_control_modes,
        guide_rates=groups.weights,
        members=rows[:count],
        group_target_rate=target_rate,
        target_mode_tag=target_mode,  # type: ignore[arg-type]
    )
    if code != 0:
        return count, code
    return count, 0


@numba.njit(cache=True, error_model="numpy")
def allocate_groups_kernel(
    groups: GroupInputs,
    economic_shutins: IntArray[OneDimension],
    group_control_modes: IntArray[OneDimension],
    group_target_rates: NumberArray[OneDimension],
    scratch: GroupScratch,
) -> None:
    """
    Allocates every group's target across its members, one group after the other, in the order
    of the groups. A well that is in two groups, one under the other, takes the share of the later
    one. The counters of `scratch` are cleared first. A group whose members have no positive
    weight to share by stops the loop, naming the group in `scratch.state`.

    :param groups: The system's arrays.
    :param economic_shutins: Per well, whether an economic limit has shut it in.
    :param group_control_modes: Per well, cleared and then written with the mode its group gives it.
    :param group_target_rates: Per well, cleared and then written with its share of the target.
    :param scratch: The group buffers, which keep for each group how many members were allocated.
    """
    for index in range(scratch.state.shape[0]):
        scratch.state[index] = 0
    for well_row in range(group_control_modes.shape[0]):
        group_control_modes[well_row] = UNSET_INT
        group_target_rates[well_row] = np.nan
        scratch.resolved_again[well_row] = 0
        scratch.owner_groups[well_row] = UNSET_INT

    for group_row in range(groups.group_kinds.shape[0]):
        start = groups.member_offsets[group_row]
        count, code = allocate_group(
            group_row=group_row,
            groups=groups,
            economic_shutins=economic_shutins,
            group_control_modes=group_control_modes,
            group_target_rates=group_target_rates,
            rows=scratch.allocated_rows[start : groups.member_offsets[group_row + 1]],  # type: ignore[arg-type]
        )
        scratch.allocated_counts[group_row] = count
        for position in range(max(count, 0)):
            scratch.owner_groups[scratch.allocated_rows[start + position]] = group_row
        if code != 0:
            scratch.state[STATE_INTERRUPT] = INTERRUPT_GUIDE_RATES
            scratch.state[STATE_GROUP] = group_row
            return
        if count > 0:
            scratch.state[STATE_ALLOCATED_GROUPS] += 1


@numba.njit(cache=True, error_model="numpy")
def cap_unmet_targets(
    target_rates: npt.NDArray,
    actual_rates: npt.NDArray,
    members: npt.NDArray,
    rate_tolerance: Number,
    headroom_members: npt.NDArray,
    retired: npt.NDArray,
    retire_short: Boolean,
) -> tuple[Number, Integer]:
    """
    Finds which group members fell short of their own target rate and which did not.

    A member that delivered less than its target, by more than the tolerance, is bound below it
    (its BHP floor, say). Its target is lowered to what it delivered, so the same gap is not counted
    again on the next pass, and the gap is added to the group's shortfall. Every other member with
    a target has headroom. A member with no target (`NaN`) is skipped. With `retire_short` a member
    that fell short is retired, and has no headroom for the rest of the redistribution.

    :param target_rates: Every well's target rate, indexed by well row. Lowered in place for
        members that fell short.
    :param actual_rates: The rate each member delivered, in the order of `members`. Only read for
        a member with a target.
    :param members: Well rows of the group's allocated members.
    :param rate_tolerance: Relative tolerance on a member reaching its target. Used as an absolute
        tolerance for a target of exactly zero.
    :param headroom_members: Buffer the well rows of members with headroom are written to, from
        the start. Must hold at least `len(members)` entries.
    :param retired: Per position in `members`, whether the member fell short in an earlier round.
        Set in place when `retire_short` is on.
    :param retire_short: Whether a member that falls short is retired.
    :returns: The group's total shortfall, and how many leading entries of `headroom_members`
        were written.
    """
    total_shortfall = 0.0
    n_headroom = 0
    for position in range(len(members)):
        well_row = members[position]
        target_rate = target_rates[well_row]
        if math.isnan(target_rate):
            continue
        actual_rate = actual_rates[position]
        gap = target_rate - actual_rate
        tolerance = abs(target_rate) * rate_tolerance if target_rate != 0 else rate_tolerance
        if gap > tolerance:
            total_shortfall += gap
            target_rates[well_row] = actual_rate
            if retire_short:
                retired[position] = 1
        elif gap <= tolerance and retired[position] == 0:
            headroom_members[n_headroom] = well_row
            n_headroom += 1
    return total_shortfall, n_headroom


@numba.njit(cache=True, error_model="numpy")
def boost_headroom_targets(
    target_rates: npt.NDArray,
    guide_rates: npt.NDArray,
    headroom_members: npt.NDArray,
    n_headroom: Integer,
    total_shortfall: Number,
) -> Integer:
    """
    Adds a group's shortfall to the targets of the members with headroom, by guide rate.

    :param target_rates: Every well's target rate, indexed by well row. Raised in place.
    :param guide_rates: Every well's guide rate, indexed by well row. A `NaN` guide rate counts
        as 1.
    :param headroom_members: Well rows of the members with headroom, from the start.
    :param n_headroom: How many leading entries of `headroom_members` to use.
    :param total_shortfall: The shortfall to share out.
    :returns: `0`, or `INVALID_GUIDE_RATES` if the members with headroom have no positive weight
        to share it by, in which case nothing is written.
    """
    total_weight = 0.0
    for position in range(n_headroom):
        weight = guide_rates[headroom_members[position]]
        weight = 1.0 if math.isnan(weight) else weight
        if weight < 0.0:
            return INVALID_GUIDE_RATES
        total_weight += weight

    if not (total_weight > 0.0 and math.isfinite(total_weight)):
        return INVALID_GUIDE_RATES

    for position in range(n_headroom):
        well_row = headroom_members[position]
        weight = guide_rates[well_row]
        weight = 1.0 if math.isnan(weight) else weight
        target_rates[well_row] += total_shortfall * (weight / total_weight)
    return 0


@numba.njit(cache=True, error_model="numpy")
def redistribute_group(
    group_row: Integer,
    group_pass: GroupPass,
    scratch: GroupScratch,
    members: IntArray[OneDimension],
    actual_rates: NumberArray[OneDimension],
    headroom_rows: IntArray[OneDimension],
    retired: IntArray[OneDimension],
    maximum_iterations: Integer,
    tolerance: Number,
    retire_short: Boolean,
    thread_count: Integer,
    chunk_size: Integer,
) -> Boolean:
    """
    Redistributes a group's shortfall across its members with headroom, and solves the members
    that were given more again, in one parallel call a round. A member bound below its target has
    its target lowered to what it delivers, and the shortfall is shared out by guide rate among
    the members that reached theirs. This repeats until the shortfall clears, no member has
    headroom, the headroom has no positive weight, or `maximum_iterations` rounds are used. Only
    the members the group owns are redistributed between: a member that a group nested in this one
    gave a share is that group's to redistribute, so what the group's own target allows is never
    exceeded by this one's shortfall.

    :param group_row: The group, recorded if a round stops the loops.
    :param group_pass: The pass.
    :param scratch: The group buffers.
    :param members: The members to redistribute between. The wells must have been solved. Those the
        group owns are moved to the front.
    :param actual_rates: Work buffer, as long as `members`.
    :param headroom_rows: Work buffer, as long as `members`.
    :param retired: Work buffer, as long as `members`.
    :param maximum_iterations: How many rounds at most.
    :param tolerance: Relative tolerance on a member reaching its target.
    :param retire_short: Whether a member that falls short stops being given more.
    :param thread_count: How many threads solve a round.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: `True` if a round left a well failed or shut by a limit that ends the run.
    """
    groups = group_pass.groups
    owned = 0
    for position in range(members.shape[0]):
        well_row = members[position]
        if scratch.owner_groups[well_row] == group_row:
            members[position] = members[owned]
            members[owned] = well_row
            owned += 1

    owned_rows = members[:owned]
    for position in range(owned):
        retired[position] = 0

    for _ in range(maximum_iterations):
        for position in range(owned):
            well_row = owned_rows[position]
            if math.isnan(group_pass.group_target_rates[well_row]):
                actual_rates[position] = np.nan
            else:
                actual_rates[position] = get_group_controlled_rate(
                    well_row=well_row,
                    groups=groups,
                    outputs=group_pass.outputs,
                    group_control_modes=group_pass.group_control_modes,
                )

        total_shortfall, n_headroom = cap_unmet_targets(
            target_rates=group_pass.group_target_rates,
            actual_rates=actual_rates,
            members=owned_rows,
            rate_tolerance=tolerance,
            headroom_members=headroom_rows,
            retired=retired,
            retire_short=retire_short,
        )
        if total_shortfall <= 0 or n_headroom == 0:
            break

        code = boost_headroom_targets(
            target_rates=group_pass.group_target_rates,
            guide_rates=groups.weights,
            headroom_members=headroom_rows,
            n_headroom=n_headroom,
            total_shortfall=total_shortfall,
        )
        if code != 0:
            break

        if solve_group_rows(
            group_row=group_row,
            group_pass=group_pass,
            scratch=scratch,
            rows=headroom_rows,
            count=n_headroom,
            thread_count=thread_count,
            chunk_size=chunk_size,
        ):
            return True
    return False


@numba.njit(cache=True, error_model="numpy")
def redistribute_groups_kernel(
    group_pass: GroupPass,
    scratch: GroupScratch,
    maximum_iterations: Integer,
    tolerance: Number,
    retire_short: Boolean,
    thread_count: Integer,
    chunk_size: Integer,
) -> None:
    """
    Redistributes the shortfall of every group that was allocated, one group after the other, in
    the order of the groups. The first round that leaves a well failed or shut by a limit that ends
    the run stops the loop, after every well of that round was written.

    :param group_pass: The pass, after the wells were solved once.
    :param scratch: The group buffers, as `allocate_groups_kernel` left them.
    :param maximum_iterations: How many rounds at most for each group.
    :param tolerance: Relative tolerance on a member reaching its target.
    :param retire_short: Whether a member that falls short stops being given more.
    :param thread_count: How many threads solve a round.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    """
    offsets = group_pass.groups.member_offsets
    for group_row in range(offsets.shape[0] - 1):
        count = scratch.allocated_counts[group_row]
        if count <= 0:
            continue
        start = offsets[group_row]
        end = start + count
        if redistribute_group(
            group_row=group_row,
            group_pass=group_pass,
            scratch=scratch,
            members=scratch.allocated_rows[start:end],  # type: ignore[arg-type]
            actual_rates=scratch.actual_rates[start:end],  # type: ignore[arg-type]
            headroom_rows=scratch.headroom_rows[start:end],  # type: ignore[arg-type]
            retired=scratch.retired[start:end],  # type: ignore[arg-type]
            maximum_iterations=maximum_iterations,
            tolerance=tolerance,
            retire_short=retire_short,
            thread_count=thread_count,
            chunk_size=chunk_size,
        ):
            return


def allocate_groups(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    scratch: GroupScratch,
) -> Boolean:
    """
    Gives every group's members their share of its target, in the order of the groups, writing
    each member's concrete rate control mode and target into `workspace.group_control_modes` and
    `workspace.group_target_rates`. The well's own mode in the system stays group control, so the
    next call allocates it again. A group whose own mode has no directly allocatable target
    (field, none, voidage replacement, reinjection) or has no target is skipped: its members are
    controlled some other way.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is rewritten and whose
        economic shut-ins are read.
    :param scratch: The group buffers.
    :returns: Whether any group gave a member a share.
    :raises ValidationError: Naming the group, if its members have no positive guide rate to share
        its target by.
    """
    allocate_groups_kernel(
        groups=build_group_inputs(compiled_system=compiled_system, workspace=workspace),
        economic_shutins=workspace.economic_shutins,
        group_control_modes=workspace.group_control_modes,
        group_target_rates=workspace.group_target_rates,
        scratch=scratch,
    )
    if scratch.state[STATE_INTERRUPT] == INTERRUPT_GUIDE_RATES:
        group_controls = typing.cast("typing.Any", compiled_system.group_controls)
        name = group_controls.names[scratch.state[STATE_GROUP]]
        raise ValidationError(f"Group {name!r}: " + format_failure(code=INVALID_GUIDE_RATES))
    return scratch.state[STATE_ALLOCATED_GROUPS] > 0


def redistribute_groups(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    wells_pass: WellPass,
    scratch: GroupScratch,
) -> None:
    """
    Redistributes what members of a group could not deliver to the members that can, for every
    group `allocate_groups` gave members to, solving the members that were given more again.
    A member that falls short has its target lowered to what it delivers, and the shortfall goes
    to the members that reached theirs, by guide rate, until it clears, no member has headroom, or
    `options.maximum_well_iterations` rounds are used.

    Only the last solve of each well is reported: the targets a well missed in a round are trial
    states of the redistribution, not results, so a well is warned about once per call, after the
    rounds, and no round logs.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param options: Supplies `maximum_well_iterations`, `well_convergence_tolerance` and
        `parallel_chunk_size` and `retire_short_group_members`.
    :param wells_pass: The pass the wells were solved in, which the members are solved again in.
    :param scratch: The group buffers, as `allocate_groups` left them.
    :raises StopSimulation: If a member breached an economic limit flagged to end the run.
    :raises BORESError: The exception of the first member that failed, naming it and its group.
    """
    group_pass = build_group_pass(
        compiled_system=compiled_system, workspace=workspace, wells_pass=wells_pass
    )
    with parallel_chunks(chunk_size=options.parallel_chunk_size):
        redistribute_groups_kernel(
            group_pass=group_pass,
            scratch=scratch,
            maximum_iterations=options.maximum_well_iterations,
            tolerance=options.well_convergence_tolerance,
            retire_short=options.retire_short_group_members,
            thread_count=numba.get_num_threads(),
            chunk_size=options.parallel_chunk_size,
        )
    if scratch.state[STATE_INTERRUPT] == INTERRUPT_WELL:
        raise_interruption(
            compiled_system=compiled_system,
            workspace=workspace,
            wells_pass=wells_pass,
            scratch=scratch,
        )
    report_resolved_again(
        compiled_system=compiled_system,
        workspace=workspace,
        wells_pass=wells_pass,
        scratch=scratch,
    )
