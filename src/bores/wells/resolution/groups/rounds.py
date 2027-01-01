"""
What the compiled group loops share: the arrays they read, the buffers they work in, and the one
function that solves some wells of a pass again.

The loops run in one compiled call over every group, in the order of the groups, one group after
the other: a well can belong to a group and to the groups under it, and a later group's allocation
replaces an earlier one's. Only the solve of the wells in a round is parallel, through the same
kernel the first pass uses. Python keeps the names, the warnings, the exceptions and the outcome
objects.
"""

import typing

import numba
import numpy as np

from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)
from bores.wells.hydraulics.base import ConnectionFluids
from bores.wells.resolution.solve.wells import resolve_wells_kernel
from bores.wells.resolution.status import FIRST_FAILURE_CODE, RESOLVED
from bores.wells.resolution.sweep.inputs import (
    CompiledScratch,
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
)
from bores.wells.resolution.sweep.plan import WellPass
from bores.wells.resolution.sweep.reports import (
    describe_well_failure,
    raise_failures,
    raise_stop_simulation,
    report_notices,
)
from bores.wells.runtime.compile import (
    GROUP_TO_INJECTOR_MODE_TAG,
    GROUP_TO_PRODUCER_MODE_TAG,
    STOPPED_WELL_TAG,
    UNSET_INT,
    CompiledGroupLimits,
    CompiledWellSystem,
    FluidPhaseTag,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.runtime.workspace import WellsWorkspace

__all__ = [
    "GroupInputs",
    "GroupPass",
    "GroupScratch",
    "build_group_inputs",
    "build_group_pass",
    "build_group_scratch",
    "get_group_scratch",
    "raise_interruption",
    "report_resolved_again",
]

STATE_SIZE = 8
"""How many counters a `GroupScratch.state` holds."""

STATE_INTERRUPT = 0
"""What stopped the group loops: one of the `INTERRUPT_*` kinds, `INTERRUPT_NONE` while none has."""

STATE_GROUP = 1
"""The row of the group the loops were in when they stopped."""

STATE_SOLVE_COUNT = 2
"""How many wells the last round of re-solves held, in the first entries of `solve_rows`."""

STATE_ROUNDS = 3
"""How many rounds of re-solves ran since the counters were cleared."""

STATE_RESOLVED_WELLS = 4
"""How many wells those rounds solved in all, a well solved in several rounds counted in each."""

STATE_ALLOCATED_GROUPS = 5
"""How many groups gave at least one member a share of their target."""

INTERRUPT_NONE = 0
"""Nothing stopped the loops."""

INTERRUPT_WELL = 1
"""A round of re-solves left a well failed, or shut by a limit that ends the run."""

INTERRUPT_GUIDE_RATES = 2
"""A group had members to share its target between, and no positive weight to share it by."""

TABLE_SIZE = 8
"""Entries of the tables that map a group's control mode to the mode its members take."""


def make_target_mode_table(
    mapping: typing.Mapping[typing.Any, typing.Any],
) -> IntArray[OneDimension]:
    """
    Builds the table from a group's control mode tag to the well control mode its members are given.

    :param mapping: A group mode tag to the well mode tag it allocates, `GROUP_TO_*_MODE_TAG`.
    :returns: An array indexed by group mode tag, `UNSET_INT` for a group mode that has no
        allocatable target.
    """
    table = np.full(TABLE_SIZE, UNSET_INT, dtype=np.int64)
    for group_mode, well_mode in mapping.items():
        table[int(group_mode)] = int(well_mode)
    return typing.cast("IntArray[OneDimension]", table)


PRODUCER_TARGET_MODES = make_target_mode_table(GROUP_TO_PRODUCER_MODE_TAG)
"""The well mode a producer group's members are given, by the group's mode."""

INJECTOR_TARGET_MODES = make_target_mode_table(GROUP_TO_INJECTOR_MODE_TAG)
"""The well mode an injector group's members are given, by the group's mode."""

PRODUCER_GROUP_MODE = int(ProducerControlModeTag.GROUP)
INJECTOR_GROUP_MODE = int(InjectorControlModeTag.GROUP)
INJECTOR_KIND = int(WellKind.INJECTOR)
PRODUCER_KIND = int(WellKind.PRODUCER)
STOPPED_WELL = int(STOPPED_WELL_TAG)
PHASE_OIL = int(FluidPhaseTag.OIL)
PHASE_WATER = int(FluidPhaseTag.WATER)
INJECTOR_RATE = int(InjectorControlModeTag.RATE)
INJECTOR_RESERVOIR_VOLUME_RATE = int(InjectorControlModeTag.RESERVOIR_VOLUME_RATE)
PRODUCER_RESERVOIR_VOLUME_RATE = int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE)
PRODUCER_OIL_RATE = int(ProducerControlModeTag.OIL_RATE)
PRODUCER_WATER_RATE = int(ProducerControlModeTag.WATER_RATE)
PRODUCER_GAS_RATE = int(ProducerControlModeTag.GAS_RATE)
PRODUCER_LIQUID_RATE = int(ProducerControlModeTag.LIQUID_RATE)


class GroupInputs(typing.NamedTuple):
    """The arrays of a compiled well system the group loops read, and the targets they write."""

    group_kinds: IntArray[OneDimension]
    """Per group, `GroupKind`."""

    group_modes: IntArray[OneDimension]
    """Per group, its control mode tag."""

    group_targets: NumberArray[OneDimension]
    """Per group, its target rate, `NaN` where unset. A rate cutback lowers it in place."""

    member_offsets: IntArray[OneDimension]
    """Where each group's members start in `member_wells`, with one extra entry."""

    member_wells: IntArray[OneDimension]
    """The well rows of every group's members, group after group."""

    limits: CompiledGroupLimits
    """The groups' economic limits."""

    well_kinds: IntArray[OneDimension]
    """Per well, `WellKind`."""

    control_modes: IntArray[OneDimension]
    """Per well, the control mode it was given, a group's allocation not in place."""

    target_rates: NumberArray[OneDimension]
    """Per well, the rate target it was given."""

    guide_rates: NumberArray[OneDimension]
    """Per well, its guide rate, `NaN` for none."""

    injected_phases: IntArray[OneDimension]
    """Per well, the `FluidPhaseTag` it injects."""

    potentials: NumberArray[TwoDimensions]
    """Per well, its potential surface oil, water and gas rates and reservoir volume rate, `NaN`
    before it has been solved."""

    weights: NumberArray[OneDimension]
    """Per well, the weight the group that allocates it gives it."""

    schedule_statuses: IntArray[OneDimension]
    """Per well, whether the schedule has put it in effect."""

    open_statuses: IntArray[OneDimension]
    """Per well, shut, open or stopped."""

    crossflow_flags: IntArray[OneDimension]
    """Per well, whether it allows crossflow."""

    well_offsets: IntArray[OneDimension]
    """Where each well's connections start, with one extra entry."""

    completion_statuses: IntArray[OneDimension]
    """Per connection, whether its completion is open."""

    connection_schedule_statuses: IntArray[OneDimension]
    """Per connection, whether the schedule has put it in effect."""

    row_statuses: IntArray[OneDimension]
    """Per connection, whether its cell has a solver row."""


class GroupScratch(typing.NamedTuple):
    """
    The buffers the allocation and the redistribution of the groups work in, made once for a
    system and reused by every call. A group's entries start at its `member_offsets`.
    """

    allocated_counts: IntArray[OneDimension]
    """Per group, how many members were given a share, or -1 for a group with no target to share."""

    allocated_rows: IntArray[OneDimension]
    """The members given a share, in the order of the group's members."""

    actual_rates: NumberArray[OneDimension]
    """What each allocated member delivered, in the quantity its target is in."""

    headroom_rows: IntArray[OneDimension]
    """The allocated members that reached their target, in the same order."""

    retired: IntArray[OneDimension]
    """Per allocated member, whether it fell short during the redistribution in hand."""

    solve_rows: IntArray[OneDimension]
    """Per well, the wells of the last round of re-solves, in its first `STATE_SOLVE_COUNT` entries."""

    sorted_rows: IntArray[OneDimension]
    """The wells of a round, costliest first."""

    ordered_rows: IntArray[OneDimension]
    """The wells of a round, in the order the kernel takes them."""

    resolved_again: IntArray[OneDimension]
    """Per well, whether any round solved it again."""

    owner_groups: IntArray[OneDimension]
    """
    Per well, the last group, in the order of the groups, that gave it a share, `UNSET_INT` for a well
    no group allocated. A well in nested groups is the nested group's, whose share it took.
    """

    state: IntArray[OneDimension]
    """The `STATE_*` counters."""


class GroupPass(typing.NamedTuple):
    """Everything a group loop reads and writes of one pass over the wells."""

    groups: GroupInputs
    """The groups, and the wells' own controls."""

    inputs: CompiledWellInputs
    """What the kernels read about every well."""

    wellbores: CompiledWellbores
    """The correlation of every well."""

    surface_samples: CompiledSurfaceSamples
    """The surface samples of every well."""

    vfps: CompiledVFPTables
    """The VFP table of every well."""

    tubing_fluids: CompiledTubingFluidTables
    """The tubing fluid table of every well."""

    fluids: ConnectionFluids
    """Stacked reservoir conditions at the flowing connections of every well."""

    solve_scratch: CompiledScratch
    """The buffers a well's solve works in."""

    outputs: CompiledWellOutputs
    """The arrays of the wells workspace the kernels write."""

    settings: CompiledSettings
    """Numbers shared by every well, with the strict tolerance."""

    relaxed_settings: CompiledSettings
    """The same with the relaxed tolerance."""

    relative_costs: NumberArray[OneDimension]
    """Per well, what solving it costs, to spread a round over the threads."""

    group_control_modes: IntArray[OneDimension]
    """Per well, the control mode its group allocated it, `UNSET_INT` for none."""

    group_target_rates: NumberArray[OneDimension]
    """Per well, the rate target its group allocated it, `NaN` for none."""


def build_group_inputs(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
) -> GroupInputs:
    """
    Collects the arrays of a system's groups and wells that the group loops use, without copying.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: This run's `WellsWorkspace`, which holds the potentials and the weights.
    :returns: The inputs, which share memory with both.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    controls = compiled_system.controls
    perforations = compiled_system.perforations
    return GroupInputs(
        group_kinds=group_controls.group_kinds,
        group_modes=group_controls.control_modes,
        group_targets=group_controls.target_rates,
        member_offsets=group_controls.member_offsets,
        member_wells=group_controls.member_well_indices,
        limits=group_controls.limits,
        well_kinds=compiled_system.well_kinds,
        control_modes=controls.control_modes,
        target_rates=controls.target_rates,
        guide_rates=controls.guide_rates,
        injected_phases=controls.injected_phases,
        potentials=workspace.potentials,
        weights=workspace.group_weights,
        schedule_statuses=compiled_system.schedule_statuses,
        open_statuses=compiled_system.open_statuses,
        crossflow_flags=compiled_system.crossflow_flags,
        well_offsets=perforations.well_offsets,
        completion_statuses=perforations.completion_statuses,
        connection_schedule_statuses=perforations.schedule_statuses,
        row_statuses=perforations.row_statuses,
    )


def build_group_scratch(*, compiled_system: CompiledWellSystem) -> GroupScratch:
    """
    Allocates the buffers of the group loops for a system.

    :param compiled_system: The compiled well system, with group controls.
    :returns: Buffers sized by the system's wells, groups and members.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    n_wells = len(compiled_system.names)
    n_groups = len(group_controls.names)
    n_members = int(group_controls.member_well_indices.shape[0])
    return GroupScratch(
        allocated_counts=np.zeros(n_groups, dtype=np.int64),
        allocated_rows=np.zeros(n_members, dtype=np.int64),
        actual_rates=np.zeros(n_members, dtype=np.float64),
        headroom_rows=np.zeros(n_members, dtype=np.int64),
        retired=np.zeros(n_members, dtype=np.int64),
        solve_rows=np.zeros(n_wells, dtype=np.int64),
        sorted_rows=np.zeros(n_wells, dtype=np.int64),
        ordered_rows=np.zeros(n_wells, dtype=np.int64),
        resolved_again=np.zeros(n_wells, dtype=np.int64),
        owner_groups=np.full(n_wells, UNSET_INT, dtype=np.int64),
        state=np.zeros(STATE_SIZE, dtype=np.int64),
    )


def get_group_scratch(
    *, compiled_system: CompiledWellSystem, plan_cache: dict[str, typing.Any] | None
) -> GroupScratch:
    """
    Finds the buffers of the group loops, which are made once and kept in `plan_cache` for as long
    as the system's wells, groups and members keep their counts.

    :param compiled_system: The compiled well system, with group controls.
    :param plan_cache: Where the compiled passes keep what they reuse between calls, or `None`.
    :returns: The buffers.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    shape = (
        len(compiled_system.names),
        len(group_controls.names),
        int(group_controls.member_well_indices.shape[0]),
    )
    if plan_cache is not None:
        kept = plan_cache.get("group_scratch")
        if kept is not None and kept[0] == shape:
            return kept[1]

    scratch = build_group_scratch(compiled_system=compiled_system)
    if plan_cache is not None:
        plan_cache["group_scratch"] = (shape, scratch)
    return scratch


def build_group_pass(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
) -> GroupPass:
    """
    Gathers what a group loop needs of a pass over the wells, without copying.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: This run's `WellsWorkspace`, whose group allocation the loops write.
    :param wells_pass: The pass the wells were built for.
    :returns: The group pass, which shares memory with both.
    """
    return GroupPass(
        groups=build_group_inputs(compiled_system=compiled_system, workspace=workspace),
        inputs=wells_pass.inputs,
        wellbores=wells_pass.wellbores,
        surface_samples=wells_pass.surface_samples,
        vfps=wells_pass.vfps,
        tubing_fluids=wells_pass.tubing_fluids,
        fluids=wells_pass.fluids,
        solve_scratch=wells_pass.scratch,
        outputs=wells_pass.outputs,
        settings=wells_pass.settings,
        relaxed_settings=wells_pass.relaxed_settings,
        relative_costs=wells_pass.relative_costs,
        group_control_modes=workspace.group_control_modes,
        group_target_rates=workspace.group_target_rates,
    )


@numba.njit(cache=True, error_model="numpy")
def is_flowing_well(well_row: Integer, groups: GroupInputs) -> Boolean:
    """
    Whether a well has a connection that flows: the well is in effect and open, or stopped with
    crossflow allowed, and one of its connections is open, in effect and has a solver row.

    :param well_row: The well's row.
    :param groups: The system's arrays.
    :returns: `True` if the well has at least one flowing connection.
    """
    open_status = groups.open_statuses[well_row]
    if (
        groups.schedule_statuses[well_row] == 0
        or open_status == 0
        or (open_status == STOPPED_WELL and groups.crossflow_flags[well_row] == 0)
    ):
        return False

    for row in range(groups.well_offsets[well_row], groups.well_offsets[well_row + 1]):
        if (
            groups.completion_statuses[row] == 1
            and groups.connection_schedule_statuses[row] == 1
            and groups.row_statuses[row] == 1
        ):
            return True
    return False


@numba.njit(cache=True, error_model="numpy")
def get_group_controlled_rate(
    well_row: Integer,
    groups: GroupInputs,
    outputs: CompiledWellOutputs,
    group_control_modes: IntArray[OneDimension],
) -> Number:
    """
    Reads a member's own resolved rate in the quantity its allocated control targets, the one
    value comparable with its allocated target: a surface rate of one phase, or of oil and water
    for a liquid rate, or the reservoir total of the three phases. An injector's is the magnitude
    of what it injects, as its target is.

    :param well_row: The member's row, which must be resolved.
    :param groups: The system's arrays.
    :param outputs: The resolved rates.
    :param group_control_modes: Per well, the mode its group allocated it.
    :returns: The rate, or `NaN` for a control mode with no rate target.
    """
    mode = groups.control_modes[well_row]
    if group_control_modes[well_row] != UNSET_INT:
        mode = group_control_modes[well_row]

    reservoir = (
        outputs.oil_rates[well_row] + outputs.water_rates[well_row] + outputs.gas_rates[well_row]
    )
    if groups.well_kinds[well_row] == INJECTOR_KIND:
        if mode == INJECTOR_RATE:
            phase = groups.injected_phases[well_row]
            if phase == PHASE_OIL:
                return abs(outputs.surface_oil_rates[well_row])
            if phase == PHASE_WATER:
                return abs(outputs.surface_water_rates[well_row])
            return abs(outputs.surface_gas_rates[well_row])
        if mode == INJECTOR_RESERVOIR_VOLUME_RATE:
            return abs(reservoir)
        return np.nan

    if mode == PRODUCER_OIL_RATE:
        return outputs.surface_oil_rates[well_row]
    if mode == PRODUCER_WATER_RATE:
        return outputs.surface_water_rates[well_row]
    if mode == PRODUCER_GAS_RATE:
        return outputs.surface_gas_rates[well_row]
    if mode == PRODUCER_LIQUID_RATE:
        return outputs.surface_oil_rates[well_row] + outputs.surface_water_rates[well_row]
    if mode == PRODUCER_RESERVOIR_VOLUME_RATE:
        return reservoir
    return np.nan


@numba.njit(cache=True, error_model="numpy")
def sync_well_targets(group_pass: GroupPass) -> None:
    """
    Puts the controls and targets a group has allocated into the inputs of the pass, so that the
    wells solved next are solved against them: a well under group control takes the mode and
    target its group gave it, every other well its own.

    :param group_pass: The pass, whose `inputs.control_modes` and `inputs.target_rates` are
        rewritten.
    """
    groups = group_pass.groups
    modes = group_pass.inputs.control_modes
    targets = group_pass.inputs.target_rates
    for well_row in range(modes.shape[0]):
        mode = groups.control_modes[well_row]
        target = groups.target_rates[well_row]
        group_mode = INJECTOR_GROUP_MODE
        if groups.well_kinds[well_row] != INJECTOR_KIND:
            group_mode = PRODUCER_GROUP_MODE
        if group_pass.group_control_modes[well_row] != UNSET_INT and mode == group_mode:
            mode = group_pass.group_control_modes[well_row]
            target = group_pass.group_target_rates[well_row]
        modes[well_row] = mode
        targets[well_row] = target


@numba.njit(cache=True, error_model="numpy")
def order_rows_for_threads(
    rows: IntArray[OneDimension],
    count: Integer,
    relative_costs: NumberArray[OneDimension],
    thread_count: Integer,
    chunk_size: Integer,
    sorted_rows: IntArray[OneDimension],
    ordered_rows: IntArray[OneDimension],
) -> None:
    """
    Orders wells so the threads that solve them finish at about the same time: the costliest
    first, and with one block of wells per thread (`chunk_size` of 0) dealt out one to each block
    in turn. A well is solved from its own inputs and writes its own rows, so the order never
    changes a result.

    :param rows: The wells to solve, in their first `count` entries.
    :param count: How many wells.
    :param relative_costs: Per well, what solving it costs, in any one unit.
    :param thread_count: How many threads solve them.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :param sorted_rows: Work buffer of at least `count` entries.
    :param ordered_rows: Written, in its first `count` entries, with the order to solve them in.
    """
    for index in range(count):
        row = rows[index]
        cost = relative_costs[row]
        place = index
        while place > 0 and relative_costs[sorted_rows[place - 1]] < cost:
            sorted_rows[place] = sorted_rows[place - 1]
            place -= 1
        sorted_rows[place] = row

    if chunk_size > 0:
        for index in range(count):
            ordered_rows[index] = sorted_rows[index]
        return

    position = 0
    for block in range(thread_count):
        for index in range(block, count, thread_count):
            ordered_rows[position] = sorted_rows[index]
            position += 1


@numba.njit(cache=True, error_model="numpy")
def has_interruption(
    rows: IntArray[OneDimension],
    count: Integer,
    outputs: CompiledWellOutputs,
    end_run_flags: IntArray[OneDimension],
) -> Boolean:
    """
    Whether a round left a well failed, or shut by an economic limit that is flagged to end the run.

    :param rows: The wells of the round, in their first `count` entries.
    :param count: How many wells.
    :param outputs: The statuses and shut-in flags the round wrote.
    :param end_run_flags: Per well limit row, whether its breach ends the run.
    :returns: `True` if the round must be raised from.
    """
    for index in range(count):
        row = rows[index]
        code = outputs.statuses[row]
        if code >= FIRST_FAILURE_CODE:
            return True
        if code == RESOLVED and outputs.economic_shutins[row] != 0:
            limit_row = outputs.active_limit_rows[row]
            if limit_row >= 0 and end_run_flags[limit_row] != 0:
                return True
    return False


@numba.njit(cache=True, error_model="numpy")
def solve_group_rows(
    group_row: Integer,
    group_pass: GroupPass,
    scratch: GroupScratch,
    rows: IntArray[OneDimension],
    count: Integer,
    thread_count: Integer,
    chunk_size: Integer,
) -> Boolean:
    """
    Solves the wells of a round again, in one parallel call, from the bracket and against the
    targets their groups hold now. Every well is written before the round is judged, so none is
    left half done.

    :param group_row: The group the round is for, recorded if the round stops the loops.
    :param group_pass: The pass.
    :param scratch: The group buffers, which keep the round's wells and its counters.
    :param rows: The wells to solve, in their first `count` entries.
    :param count: How many wells.
    :param thread_count: How many threads solve them.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: `True` if the round left a well failed or shut by a limit that ends the run, after
        which the loops stop. The group and the wells are in `scratch`.
    """
    sync_well_targets(group_pass=group_pass)
    if count == 0:
        scratch.state[STATE_SOLVE_COUNT] = 0
        return False

    for index in range(count):
        row = rows[index]
        scratch.solve_rows[index] = row
        scratch.resolved_again[row] = 1
    scratch.state[STATE_SOLVE_COUNT] = count
    scratch.state[STATE_ROUNDS] += 1
    scratch.state[STATE_RESOLVED_WELLS] += count

    order_rows_for_threads(
        rows=rows,
        count=count,
        relative_costs=group_pass.relative_costs,
        thread_count=thread_count,
        chunk_size=chunk_size,
        sorted_rows=scratch.sorted_rows,
        ordered_rows=scratch.ordered_rows,
    )
    resolve_wells_kernel(
        rows=scratch.ordered_rows[:count],  # type: ignore[arg-type]
        inputs=group_pass.inputs,
        wellbores=group_pass.wellbores,
        surface_samples=group_pass.surface_samples,
        vfps=group_pass.vfps,
        tubing_fluids=group_pass.tubing_fluids,
        fluids=group_pass.fluids,
        scratch=group_pass.solve_scratch,
        outputs=group_pass.outputs,
        settings=group_pass.settings,
        relaxed_settings=group_pass.relaxed_settings,
        cold=True,
    )
    if has_interruption(
        rows=scratch.solve_rows,
        count=count,
        outputs=group_pass.outputs,
        end_run_flags=group_pass.inputs.limit_end_run_flags,
    ):
        scratch.state[STATE_INTERRUPT] = INTERRUPT_WELL
        scratch.state[STATE_GROUP] = group_row
        return True
    return False


def raise_interruption(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    scratch: GroupScratch,
) -> None:
    """
    Raises what stopped the group loops, after every well of the round that stopped them was
    written: a well shut by a limit that ends the run first, then the first well that failed in
    the order it was solved in, naming the others.

    :param compiled_system: The compiled well system, with group controls.
    :param workspace: The wells workspace the round wrote.
    :param wells_pass: The pass, whose VFP tables give the number a failure names.
    :param scratch: The group buffers, which keep the round's wells and the group it was for.
    :raises StopSimulation: If a well breached an economic limit flagged to end the run.
    :raises BORESError: The exception of the first well that failed, naming it and its group.
    """
    group_controls = typing.cast("typing.Any", compiled_system.group_controls)
    group_name = group_controls.names[int(scratch.state[STATE_GROUP])]
    rows = scratch.solve_rows[: int(scratch.state[STATE_SOLVE_COUNT])]
    describe_well = describe_well_failure(compiled_system=compiled_system, workspace=workspace)
    raise_stop_simulation(compiled_system=compiled_system, workspace=workspace, rows=rows)  # type: ignore[arg-type]
    raise_failures(
        workspace=workspace,
        wells_pass=wells_pass,
        rows=rows,  # type: ignore[arg-type]
        describe=lambda well_row: f"Group {group_name!r}, " + describe_well(well_row),
    )


def report_resolved_again(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    scratch: GroupScratch,
) -> None:
    """
    Tells the user what the last solve of each well that the group loops solved again found that
    is not a failure: a rate or tubing head pressure target it missed, or a VFP table looked up
    outside its axes. Each well is reported once, whatever the number of rounds it was solved in.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace the rounds wrote.
    :param wells_pass: The pass.
    :param scratch: The group buffers, whose record of the wells solved again is cleared.
    """
    if not scratch.state[STATE_ROUNDS]:
        return

    rows = np.flatnonzero(scratch.resolved_again)
    scratch.resolved_again[rows] = 0
    if rows.size and (workspace.notices[rows].any() or wells_pass.selection.plan.warning_tables):
        report_notices(
            compiled_system=compiled_system,
            workspace=workspace,
            wells_pass=wells_pass,
            rows=rows,  # type: ignore[arg-type]
        )
