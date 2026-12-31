"""
Which wells a compiled pass takes, and what it needs to know about them beforehand.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.constants import c
from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import (
    Boolean,
    BooleanArray,
    IntArray,
    Integer,
    NumberArray,
    OneDimension,
)
from bores.wells.hydraulics.base import (
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import VFPTable, VFPTables
from bores.wells.resolution.controls import (
    INJECTOR_BHP,
    INJECTOR_CONTROLLABLE,
    INJECTOR_KIND,
    INJECTOR_THP,
    PRODUCER_BHP,
    PRODUCER_CONTROLLABLE,
    PRODUCER_THP,
    is_mode_in,
)
from bores.wells.resolution.sweep.inputs import (
    CompiledScratch,
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    build_compiled_fluid_tables,
    build_compiled_surface_samples,
    build_compiled_vfp_tables,
    build_compiled_wellbores,
    build_scratch,
    build_settings,
    build_well_outputs,
    stack_connection_fluids,
)
from bores.wells.resolution.tubing.performance import resolve_well_tubing
from bores.wells.resolution.validation import validate_well_resolution
from bores.wells.runtime.compile import (
    STOPPED_WELL_TAG,
    UNSET_INT,
    CompiledWellSystem,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
)
from bores.wells.runtime.workspace import DerivativeScratch, WellsWorkspace


def order_wells_for_threads(
    *,
    rows: IntArray[OneDimension],
    relative_costs: NumberArray[OneDimension],
    thread_count: Integer,
    chunk_size: Integer,
) -> IntArray[OneDimension]:
    """
    Orders wells so the threads that resolve them finish at about the same time.

    With dynamic scheduling a thread that finishes takes the next well, so the costliest wells go
    first. With static scheduling each thread gets one block of consecutive wells, so the wells
    are dealt out from costliest to cheapest, one to each block in turn, which gives every block
    the same mix of costs.

    :param rows: The rows of the wells to resolve.
    :param relative_costs: What resolving each of those wells costs, in any one unit.
    :param thread_count: How many threads resolve the wells.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: The same rows, in the order to resolve them.
    """
    costliest_first = rows[np.argsort(-relative_costs, kind="stable")]
    if chunk_size > 0:
        return typing.cast("IntArray[OneDimension]", costliest_first)
    return typing.cast(
        "IntArray[OneDimension]",
        np.concatenate([costliest_first[block::thread_count] for block in range(thread_count)]),
    )


class WellSelection(typing.NamedTuple):
    """The wells a compiled pass takes, and what is known about every well before it runs."""

    in_effect: BooleanArray[OneDimension]
    """Per well, whether the schedule has put it in effect."""

    taken: list[int]
    """
    The rows of the wells the pass takes, in order: a well in effect that has a control to solve,
    or no flowing connection to record as shut.
    """

    wellbore_models: list[WellBoreModel | None]
    """Per well, its correlation, `None` for a well with none or one that is not taken."""

    vfp_tables: list[VFPTable | None]
    """Per well, its VFP table, `None` for a well with none or one that is not taken."""

    surface_sample_by_well: list[SurfaceSample | None]
    """Per well, its surface sample, `None` for one with none or one that is not taken."""

    control_modes: IntArray[OneDimension]
    """Per well, the control mode it is resolved under, a group's allocation put in place."""

    target_rates: NumberArray[OneDimension]
    """Per well, the rate target it is resolved under, a group's allocation put in place."""

    is_injector: BooleanArray[OneDimension]
    """Per well, whether it is an injector."""

    thp_mode: BooleanArray[OneDimension]
    """Per well, whether its control is a tubing head pressure."""

    has_thp_limit: BooleanArray[OneDimension]
    """Per well, whether it has a tubing head pressure limit."""

    plan: "WellPlan"
    """What the selection was made from, shared by calls while the wells stay as they were."""


def select_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None,
    plan_cache: dict[str, typing.Any] | None = None,
    reuse_buffers: Boolean = False,
) -> WellSelection:
    """
    Chooses the wells a compiled pass takes: every well in effect that has a control to solve, or
    no connection that flows, which the pass records as shut.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param options: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any.
    :param plan_cache: Where the plan of the wells is kept between calls. It is made again when
        the arrays it was made from, the tubing of a candidate (by identity), the tunables or
        the precision differ from what it was made with.
    :param reuse_buffers: Whether the target rates are written into the plan's own buffer, for a
        caller that is done with one selection before it makes the next.
    :returns: The selection.
    :raises ValidationError: If the workspace is not in the compute precision, or a well cannot be
        resolved, as `validate_well_resolution` finds.
    """
    n_wells = len(compiled_system.names)
    dtype = np.dtype(get_compute_dtype())
    if workspace.bhps.dtype != dtype:
        raise ValidationError(
            f"The wells workspace is in {workspace.bhps.dtype} but the compute precision is "
            f"{dtype}. Build the workspace in the compute precision."
        )

    controls = compiled_system.controls
    perforations = compiled_system.perforations
    limits = controls.limits
    group_modes = workspace.group_control_modes

    # What the plan of the wells depends on is compared on every call, not versioned: a schedule
    # action, a group's cutback or a raw write changes these arrays in place. The bytes are
    # compared, which is stricter than the values: a plan may be made again too often but is never
    # kept after its inputs changed
    inputs_now = (
        compiled_system.schedule_statuses,
        compiled_system.open_statuses,
        compiled_system.crossflow_flags,
        perforations.completion_statuses,
        perforations.schedule_statuses,
        perforations.row_statuses,
        perforations.well_offsets,
        controls.control_modes,
        controls.well_kinds,
        controls.vfp_table_numbers,
        group_modes,
        limits.kinds,
        limits.min_values,
        limits.max_values,
        limits.well_offsets,
    )
    plan = plan_cache.get("plan") if plan_cache is not None else None
    if plan is not None and plan.options == options and plan.dtype == dtype:
        tubings_now = [get_tubing_performance(row) for row in plan.candidates]
        if not (
            all(a is b for a, b in zip(tubings_now, plan.tubings, strict=True))
            and all(
                kept.dtype == now.dtype
                and kept.shape == now.shape
                and hold_the_same_bytes(
                    first=np.ravel(kept).view(np.uint8), second=np.ravel(now).view(np.uint8)
                )
                for kept, now in zip(plan.inputs, inputs_now, strict=True)
            )
        ):
            plan = None
    else:
        plan = None
    if plan is None:
        plan = plan_wells(
            compiled_system=compiled_system,
            workspace=workspace,
            options=options,
            dtype=dtype,
            inputs_now=inputs_now,
            get_tubing_performance=get_tubing_performance,
        )
        if plan_cache is not None:
            plan_cache["plan"] = plan

    buffers = get_plan_buffers(compiled_system=compiled_system, plan=plan)
    target_rates = buffers.target_rates if reuse_buffers else np.empty_like(controls.target_rates)
    np.copyto(target_rates, controls.target_rates)
    np.copyto(
        target_rates,
        workspace.group_target_rates,
        where=plan.group_substituted,
        casting="unsafe",
    )

    wellbore_models: list[WellBoreModel | None] = [None] * n_wells
    vfp_tables: list[VFPTable | None] = [None] * n_wells
    surface_sample_by_well: list[SurfaceSample | None] = [None] * n_wells
    for row, wellbore, vfp_table in plan.eligible:
        # Only a correlation reads a surface sample: a VFP table and a tubing fluid table do not
        surface_sample_by_well[row] = (
            get_surface_sample(row)
            if get_surface_sample is not None and wellbore is not None
            else None
        )
        wellbore_models[row] = wellbore
        vfp_tables[row] = vfp_table
    return WellSelection(
        in_effect=buffers.in_effect,
        taken=plan.taken,
        wellbore_models=wellbore_models,
        vfp_tables=vfp_tables,
        surface_sample_by_well=surface_sample_by_well,
        control_modes=plan.control_modes,
        target_rates=target_rates,
        is_injector=buffers.is_injector,
        thp_mode=plan.thp_mode,
        has_thp_limit=plan.has_thp_limit,
        plan=plan,
    )


class WellPlan(typing.NamedTuple):
    """
    What follows from the controls, statuses, limits and tubing of the wells alone, kept between
    calls while they stay equal to what it was made from.
    """

    inputs: tuple[NumberArray[OneDimension], ...]
    """Copies of the arrays the plan was made from."""

    tubings: list[typing.Any]
    """What `get_tubing_performance` gave for each candidate, compared by identity."""

    options: WellSolveOptions
    """The tunables it was made with."""

    dtype: np.dtype
    """The compute precision it was made with."""

    candidates: list[int]
    """The wells that are in effect, have a flowing connection, and a control or a stop to solve."""

    taken: list[int]
    """The wells the pass takes: the candidates, and the wells in effect that flow nothing."""

    eligible: list[tuple[int, WellBoreModel | None, VFPTable | None]]
    """The candidates with their correlation and VFP table."""

    warning_tables: list[tuple[int, VFPTable]]
    """The candidates whose VFP table warns when a lookup falls outside it."""

    control_modes: IntArray[OneDimension]
    """Per well, its control mode with a group's allocation in place."""

    group_substituted: BooleanArray[OneDimension]
    """Per well, whether a group's allocation stands in for its own control."""

    needs_thp: BooleanArray[OneDimension]
    """Per well, whether it has a tubing head pressure control or limit."""

    thp_mode: BooleanArray[OneDimension]
    """Per well, whether its control is a tubing head pressure."""

    has_thp_limit: BooleanArray[OneDimension]
    """Per well, whether it has a tubing head pressure limit."""

    flowing_rows: IntArray[OneDimension]
    """The row of each flowing connection in the per-connection arrays of the system."""

    flowing_offsets: IntArray[OneDimension]
    """Per well, where its flowing connections start in `flowing_rows`, with one extra entry."""

    scratch: CompiledScratch
    """The buffers the wells work in, one slice per well by `flowing_offsets`."""

    wellbores: dict[tuple[int, ...], CompiledWellbores]
    """The compiled correlations of the wells a call took, by which models they are."""

    tubing_fluids: dict[tuple[int, ...], CompiledTubingFluidTables]
    """The compiled tubing fluid tables of the wells a call took, by which models they are."""

    vfps: dict[tuple[int, ...], CompiledVFPTables]
    """The compiled VFP tables of the wells a call took, by which tables they are."""

    derivative_blocks: dict[tuple[int, int], DerivativeScratch]
    """The buffers every thread computes derivatives in, by most connections and thread limit."""

    memo: dict[typing.Hashable, typing.Any]
    """
    What follows from the plan alone and is worked out once: the cost of each well, the order the
    wells are given to the threads in, the settings of the pass, and the last stacked layout that
    was checked. It goes with the plan, so a changed plan starts it again.
    """


class PlanBuffers(typing.NamedTuple):
    """
    What follows from a plan alone, and the arrays each call refills from the wells, made once for
    the plan. A selection or pass that shares them is good until the next one of the same plan.
    """

    in_effect: BooleanArray[OneDimension]
    """Per well, whether the schedule has put it in effect."""

    is_injector: BooleanArray[OneDimension]
    """Per well, whether it is an injector."""

    target_rates: NumberArray[OneDimension]
    """Per well, its rate target, refilled by each selection."""

    control_modes: IntArray[OneDimension]
    """Per well, its control mode, refilled by each pass, which may change it."""

    counts: IntArray[OneDimension]
    """Per well, its flowing connections."""

    taken: IntArray[OneDimension]
    """`WellPlan.taken` as an array."""

    fluid_starts: IntArray[OneDimension]
    """Per well, where its connections start in the stacked fluids, refilled by each pass."""

    needs_thp: IntArray[OneDimension]
    """`WellPlan.needs_thp` as integers."""

    has_table: BooleanArray[OneDimension]
    """Per well, whether a table gives its tubing head pressure whatever its surface sample."""

    has_wellbore: BooleanArray[OneDimension]
    """Per well, whether it is taken with a correlation."""

    reports_thp: IntArray[OneDimension]
    """Per well, whether its tubing head pressure is reported, refilled by each pass."""

    connections: dict[str, NumberArray[OneDimension]]
    """The values at the flowing connections, by their name, refilled by each pass."""


def get_plan_buffers(*, compiled_system: CompiledWellSystem, plan: "WellPlan") -> PlanBuffers:
    """
    Gives the buffers of a plan, made on the first call for it.

    :param compiled_system: The compiled well system the plan was made from.
    :param plan: The plan, which keeps them.
    :returns: The buffers.
    """
    kept = plan.memo.get("buffers")
    if kept is not None:
        return kept

    n_wells = len(compiled_system.names)
    counts = np.diff(plan.flowing_offsets)
    has_table = np.zeros(n_wells, dtype=np.bool_)
    has_wellbore = np.zeros(n_wells, dtype=np.bool_)
    for row, wellbore, vfp_table in plan.eligible:
        has_wellbore[row] = wellbore is not None
        has_table[row] = vfp_table is not None or (
            wellbore is not None and wellbore.tubing_fluid_table is not None
        )

    buffers = PlanBuffers(
        in_effect=compiled_system.schedule_statuses != 0,  # type: ignore[arg-type]
        is_injector=compiled_system.controls.well_kinds == INJECTOR_KIND,  # type: ignore[arg-type]
        target_rates=compiled_system.controls.target_rates.copy(),
        control_modes=plan.control_modes.copy(),
        counts=counts,  # type: ignore[arg-type]
        taken=np.asarray(plan.taken, dtype=np.int64),  # type: ignore[arg-type]
        fluid_starts=np.full(n_wells, -1, dtype=np.int64),  # type: ignore[arg-type]
        needs_thp=np.asarray(plan.needs_thp, dtype=np.int64),  # type: ignore[arg-type]
        has_table=has_table,  # type: ignore[arg-type]
        has_wellbore=has_wellbore,  # type: ignore[arg-type]
        reports_thp=np.zeros(n_wells, dtype=np.int64),  # type: ignore[arg-type]
        connections={},
    )
    plan.memo["buffers"] = buffers
    return buffers


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def hold_the_same_bytes(first: npt.NDArray, second: npt.NDArray) -> Boolean:
    """
    Whether two arrays of bytes of the same length are equal, so that a value that is not a
    number equals itself and a negative zero differs from zero.

    :param first: An array.
    :param second: An array.
    :returns: Whether every byte is equal.
    """
    for i in range(first.shape[0]):
        if first[i] != second[i]:
            return False
    return True


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def gather_rows(source: npt.NDArray, rows: npt.NDArray, out: npt.NDArray) -> None:
    """
    Writes `source[rows]` into `out`, converting to the type of `out`.

    :param source: The values.
    :param rows: The rows to take.
    :param out: Shape `(len(rows),)`, written.
    """
    for i in range(rows.shape[0]):
        out[i] = source[rows[i]]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def mark_reported_thp(
    has_table: npt.NDArray, has_wellbore: npt.NDArray, available: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes 1 for each well whose tubing head pressure is reported and 0 for the others: a well
    with a table, or with a correlation and a surface sample.

    :param has_table: Per well, whether a table gives it.
    :param has_wellbore: Per well, whether it has a correlation.
    :param available: Per well, 1 if it has a surface sample.
    :param out: Written.
    """
    for row in range(out.shape[0]):
        out[row] = 1 if has_table[row] or (has_wellbore[row] and available[row] == 1) else 0


def gather_connections(
    *,
    buffers: PlanBuffers,
    name: str,
    source: npt.NDArray,
    rows: IntArray[OneDimension],
    dtype: np.dtype,
) -> npt.NDArray:
    """
    Gathers a value at the flowing connections into a buffer of the plan.

    :param buffers: The buffers of the plan.
    :param name: Which value this is.
    :param source: The values of every connection.
    :param rows: The flowing connections.
    :param dtype: The type of the buffer.
    :returns: The buffer.
    """
    out = buffers.connections.get(name)
    if out is None or out.dtype != dtype or out.shape[0] != rows.shape[0]:
        out = np.empty(rows.shape[0], dtype=dtype)
        buffers.connections[name] = out
    gather_rows(source=source, rows=rows, out=out)
    return out


def plan_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    dtype: np.dtype,
    inputs_now: tuple[NumberArray[OneDimension], ...],
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
) -> WellPlan:
    """
    Works out which wells a compiled pass takes from their controls, statuses, limits and
    tubing, which is everything but their surface samples, and checks that each can be resolved.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param options: Solver tunables.
    :param dtype: The compute precision.
    :param inputs_now: The arrays this is made from, `select_wells`.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :returns: The plan.
    :raises ValidationError: If a well cannot be resolved, `validate_well_resolution`.
    """
    controls = compiled_system.controls
    limits = controls.limits
    is_injector = controls.well_kinds == INJECTOR_KIND
    in_effect = compiled_system.schedule_statuses != 0

    control_modes = controls.control_modes.copy()
    group_modes = workspace.group_control_modes
    group_tag = np.where(
        is_injector, int(InjectorControlModeTag.GROUP), int(ProducerControlModeTag.GROUP)
    )
    allocated = group_modes != UNSET_INT
    group_substituted = allocated & (control_modes == group_tag)
    control_modes[group_substituted] = group_modes[group_substituted]

    controllable = np.where(
        is_injector,
        is_mode_in(INJECTOR_CONTROLLABLE, control_modes),
        is_mode_in(PRODUCER_CONTROLLABLE, control_modes),
    )
    flowing_rows, flowing_offsets = get_flowing_layout(compiled_system=compiled_system)
    any_flowing = np.diff(flowing_offsets) > 0
    stopped = compiled_system.open_statuses == STOPPED_WELL_TAG
    unset = np.where(
        is_injector, int(InjectorControlModeTag.UNSET), int(ProducerControlModeTag.UNSET)
    )

    # A well under group control that its group has not given a target is refused, unless it flows
    # nothing: it is then recorded as shut, whatever it is controlled by
    awaiting_allocation = (control_modes == group_tag) & ~allocated & any_flowing & ~stopped
    validate_well_resolution(
        compiled_system=compiled_system,
        get_tubing_performance=get_tubing_performance,
        options=options,
        group_allocated=~awaiting_allocation | ~in_effect,
    )

    thp_total = np.concatenate((
        [0],
        np.cumsum(
            (limits.kinds == int(LimitKind.THP))
            & ~(np.isnan(limits.min_values) & np.isnan(limits.max_values))
        ),
    ))
    has_thp_limit = thp_total[limits.well_offsets[1:]] != thp_total[limits.well_offsets[:-1]]
    thp_mode = (is_injector & (control_modes == INJECTOR_THP)) | (
        ~is_injector & (control_modes == PRODUCER_THP)
    )
    candidates = np.flatnonzero(in_effect & any_flowing & (controllable | stopped)).tolist()
    recorded_shut = in_effect & ~any_flowing & (control_modes != unset)
    taken = np.flatnonzero(
        (in_effect & any_flowing & (controllable | stopped)) | recorded_shut
    ).tolist()

    tubings: list[typing.Any] = []
    eligible: list[tuple[int, WellBoreModel | None, VFPTable | None]] = []
    warning_tables: list[tuple[int, VFPTable]] = []
    for row in candidates:
        performance = get_tubing_performance(row)
        tubings.append(performance)
        tubing = resolve_well_tubing(
            tubing_performance=performance, compiled_system=compiled_system, well_row=row
        )
        if options.connection_pressure_mode != ConnectionPressureMode.HELD_HEADS and (
            tubing.wellbore is not None
            or options.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC
        ):
            raise ValidationError(
                f"Well {compiled_system.names[row]!r} has a column between its datum and its "
                "connections, and the pass does not weigh it. Give the connection pressures less "
                "the head of each well's column, with `connection_pressure_mode` set to "
                "`ConnectionPressureMode.HELD_HEADS`."
            )

        eligible.append((row, tubing.wellbore, tubing.vfp_table))
        if tubing.vfp_table is not None and tubing.vfp_table.warn_on_extrapolation:
            warning_tables.append((row, tubing.vfp_table))
    return WellPlan(
        inputs=tuple(array.copy() for array in inputs_now),
        tubings=tubings,
        options=options,
        dtype=dtype,
        candidates=candidates,
        taken=taken,
        eligible=eligible,
        warning_tables=warning_tables,
        control_modes=control_modes,  # type: ignore[arg-type]
        group_substituted=group_substituted,  # type: ignore[arg-type]
        needs_thp=has_thp_limit | thp_mode,  # type: ignore[arg-type]
        thp_mode=thp_mode,  # type: ignore[arg-type]
        has_thp_limit=has_thp_limit,  # type: ignore[arg-type]
        flowing_rows=flowing_rows,
        flowing_offsets=flowing_offsets,
        scratch=build_scratch(flowing_total=int(flowing_offsets[-1]), dtype=dtype),
        wellbores={},
        tubing_fluids={},
        vfps={},
        derivative_blocks={},
        memo={},
    )


def get_compiled_wellbores(*, selection: WellSelection) -> CompiledWellbores:
    """
    Gives the compiled correlations of the wells a selection took, built once for as long as the
    same plan holds and the same wells are taken.

    :param selection: The wells taken.
    :returns: The correlations as arrays.
    """
    key = tuple(id(model) for model in selection.wellbore_models)
    kept = selection.plan.wellbores.get(key)
    if kept is None:
        kept = build_compiled_wellbores(wellbore_models=selection.wellbore_models)
        selection.plan.wellbores.clear()
        selection.plan.wellbores[key] = kept
    return kept


def get_compiled_tubing_fluids(*, selection: WellSelection) -> CompiledTubingFluidTables:
    """
    Gives the compiled tubing fluid tables of the wells a selection took, built once for as long
    as the same plan holds and the same wells are taken.

    :param selection: The wells taken.
    :returns: The tables as arrays, and which well uses which.
    """
    key = tuple(id(model) for model in selection.wellbore_models)
    kept = selection.plan.tubing_fluids.get(key)
    if kept is None:
        kept = build_compiled_fluid_tables(wellbore_models=selection.wellbore_models)
        selection.plan.tubing_fluids.clear()
        selection.plan.tubing_fluids[key] = kept
    return kept


def get_compiled_vfps(
    *, selection: WellSelection, compiled_system: CompiledWellSystem
) -> CompiledVFPTables:
    """
    Gives the compiled VFP tables of the wells a selection took, built once for as long as the
    same plan holds and the same tables are used, with the artificial lift quantities as they are
    now.

    :param selection: The wells taken.
    :param compiled_system: The compiled well system, whose artificial lift quantities are read.
    :returns: The tables, which well uses which, and the lift quantity of each well.
    """
    key = tuple(id(table) for table in selection.vfp_tables)
    kept = selection.plan.vfps.get(key)
    if kept is None:
        kept = build_compiled_vfp_tables(
            vfp_tables=selection.vfp_tables,
            artificial_lift_quantities=compiled_system.controls.artificial_lift_quantities,
        )
        selection.plan.vfps.clear()
        selection.plan.vfps[key] = kept
    return kept._replace(
        well_artificial_lift_quantities=np.asarray(
            compiled_system.controls.artificial_lift_quantities, dtype=np.float64
        )  # type: ignore[arg-type]
    )


def get_flowing_layout(
    *, compiled_system: CompiledWellSystem
) -> tuple[IntArray[OneDimension], IntArray[OneDimension]]:
    """
    Finds the connections that flow, which are in effect and open and on a well that is in effect
    and either open or stopped with crossflow allowed, and where each well's begin among them.
    It agrees with `CompiledWellSystem.get_flowing_connection_rows`, which whatever supplies the
    connection fluids follows.

    :param compiled_system: The compiled well system.
    :returns: `(flowing_rows, flowing_offsets)`: the row of each flowing connection in the
        per-connection arrays of the system, and per well where its flowing connections start in
        that list, with one extra entry.
    """
    perforations = compiled_system.perforations
    open_statuses = compiled_system.open_statuses
    well_flows = (compiled_system.schedule_statuses != 0) & (
        (open_statuses == 1)
        | ((open_statuses == STOPPED_WELL_TAG) & (compiled_system.crossflow_flags != 0))
    )
    flowing = (
        np.repeat(well_flows, np.diff(perforations.well_offsets))
        & (perforations.completion_statuses == 1)
        & (perforations.schedule_statuses == 1)
        & (perforations.row_statuses == 1)
    )
    flowing_total = np.concatenate(([0], np.cumsum(flowing)))
    return (
        typing.cast("IntArray[OneDimension]", np.flatnonzero(flowing)),
        typing.cast("IntArray[OneDimension]", flowing_total[perforations.well_offsets]),
    )


def build_well_inputs(
    *,
    compiled_system: CompiledWellSystem,
    selection: WellSelection,
    fluid_starts: IntArray[OneDimension],
    surface_samples: CompiledSurfaceSamples,
    dtype: np.dtype,
) -> CompiledWellInputs:
    """
    Puts what a compiled pass reads about every well into arrays.

    :param compiled_system: The compiled well system.
    :param selection: The wells taken, `select_wells`.
    :param fluid_starts: Per well, where its connections start in the stacked connection fluids.
    :param surface_samples: The surface samples of every well.
    :param dtype: The compute precision.
    :returns: The inputs. Per-connection values are of the flowing connections only.
    """
    controls = compiled_system.controls
    perforations = compiled_system.perforations
    limits = controls.limits
    offsets = perforations.well_offsets
    control_modes = selection.control_modes
    target_rates = selection.target_rates
    flowing_rows = selection.plan.flowing_rows
    flowing_offsets = selection.plan.flowing_offsets
    branch_indices = perforations.branch_indices
    buffers = get_plan_buffers(compiled_system=compiled_system, plan=selection.plan)
    mark_reported_thp(
        has_table=buffers.has_table,
        has_wellbore=buffers.has_wellbore,
        available=surface_samples.available,
        out=buffers.reports_thp,
    )

    def gather(name: str, source: npt.NDArray, to: np.dtype = dtype) -> typing.Any:
        return gather_connections(
            buffers=buffers, name=name, source=source, rows=flowing_rows, dtype=to
        )

    return CompiledWellInputs(
        perforation_offsets=offsets,
        flowing_offsets=flowing_offsets,
        flowing_rows=flowing_rows,
        well_indices=gather("well_indices", perforations.well_indices),
        representative_depths=gather("representative_depths", perforations.representative_depths),
        representative_measured_depths=gather(
            "representative_measured_depths", perforations.representative_measured_depths
        ),
        connection_conductivities=gather(
            "connection_conductivities", perforations.connection_conductivities
        ),
        d_coefficients=gather("d_coefficients", perforations.d_coefficients),
        injectivity_pressures=gather("injectivity_pressures", perforations.injectivity_pressures),
        injectivity_gradients=gather("injectivity_gradients", perforations.injectivity_gradients),
        injectivity_modes=gather(
            "injectivity_modes",
            perforations.injectivity_modes,
            perforations.injectivity_modes.dtype,
        ),
        injectivity_peaks=gather("injectivity_peaks", perforations.injectivity_peaks),
        branch_indices=gather("branch_indices", branch_indices, branch_indices.dtype)
        if len(branch_indices)
        else branch_indices,
        branch_offsets=compiled_system.branch_offsets,
        branch_numbers=compiled_system.branch_numbers,
        branch_parents=compiled_system.branch_parents,
        junction_measured_depths=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(compiled_system.junction_measured_depths, dtype=dtype),
        ),
        junction_depths=typing.cast(
            "NumberArray[OneDimension]", np.asarray(compiled_system.junction_depths, dtype=dtype)
        ),
        reference_depths=compiled_system.reference_depths,
        reference_measured_depths=compiled_system.reference_measured_depths,
        d_factors=compiled_system.d_factors,
        crossflow_flags=compiled_system.crossflow_flags,
        well_kinds=controls.well_kinds,
        injected_phases=controls.injected_phases,
        open_statuses=compiled_system.open_statuses,
        control_modes=control_modes,
        needs_thp=buffers.needs_thp,
        target_rates=target_rates,
        surface_rate_weights=np.ascontiguousarray(controls.surface_rate_weights),  # type: ignore[arg-type]
        target_bhps=controls.target_bhps,
        target_thps=controls.target_thps,
        reports_thp=buffers.reports_thp,
        limit_well_offsets=limits.well_offsets,
        limit_kinds=limits.kinds,
        limit_quantities=limits.quantities,
        limit_min_values=limits.min_values,
        limit_max_values=limits.max_values,
        limit_workover_actions=limits.workover_actions,
        limit_end_run_flags=limits.end_run_flags,
        fluid_starts=fluid_starts,
    )


class WellPass(typing.NamedTuple):
    """
    Everything one pass over the wells reads and writes, built once for a call and shared by the
    resolution, the re-solves of a group and the derivatives.
    """

    selection: WellSelection
    """The wells taken, with their tubing and surface samples."""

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

    scratch: CompiledScratch
    """The buffers the wells work in."""

    outputs: CompiledWellOutputs
    """The arrays of the wells workspace the kernels write."""

    settings: CompiledSettings
    """Numbers shared by every well, with the strict tolerance."""

    relaxed_settings: CompiledSettings
    """The same with the relaxed tolerance."""

    relative_costs: NumberArray[OneDimension]
    """Per well, what resolving it costs, in any one unit, to spread the wells over the threads."""

    options: WellSolveOptions
    """The tunables the pass was built with."""


def build_well_pass(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None,
    surface_samples: CompiledSurfaceSamples | None = None,
    stacked_fluids: tuple[ConnectionFluids, IntArray[OneDimension]] | None = None,
    plan_cache: dict[str, typing.Any] | None = None,
) -> WellPass:
    """
    Gathers what a pass over the wells needs.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param options: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_connection_fluids: Given a well row, its flowing connections' conditions. Not
        called when `stacked_fluids` is given.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any. Not called
        when `surface_samples` is given.
    :param surface_samples: The surface samples of every well already as arrays, for a caller that
        fills them itself.
    :param stacked_fluids: The connection fluids of every well already in one array per property,
        well after well, and where each well's begin.
    :param plan_cache: Where the plan of the wells is kept between calls.
    :returns: The pass.
    :raises ValidationError: If a well cannot be resolved, the fluids are not in the compute
        precision, or a well is given other connections than the ones that flow.
    """
    dtype = np.dtype(get_compute_dtype())
    selection = select_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        options=options,
        get_tubing_performance=get_tubing_performance,
        get_surface_sample=None if surface_samples is not None else get_surface_sample,
        plan_cache=plan_cache,
        reuse_buffers=True,
    )
    if surface_samples is None:
        surface_samples = build_compiled_surface_samples(samples=selection.surface_sample_by_well)
    plan = selection.plan
    buffers = get_plan_buffers(compiled_system=compiled_system, plan=plan)
    # The pass rewrites its own modes when a group allocates again, never those the plan keeps
    np.copyto(buffers.control_modes, plan.control_modes)
    selection = selection._replace(control_modes=buffers.control_modes)
    counts = buffers.counts
    taken = buffers.taken
    fluid_starts = buffers.fluid_starts
    fluid_starts.fill(-1)
    if stacked_fluids is not None:
        if stacked_fluids[0].pressures.dtype != dtype:
            raise ValidationError(
                f"The connection fluids are in {stacked_fluids[0].pressures.dtype} but the "
                f"compute precision is {dtype}. Gather them in the compute precision."
            )
        kernel_fluids = stacked_fluids[0]
        fluid_starts[taken] = stacked_fluids[1][taken]
        check_layout_once(
            compiled_system=compiled_system,
            plan=plan,
            counts=counts,  # type: ignore[arg-type]
            taken=taken,  # type: ignore[arg-type]
            starts=stacked_fluids[1],
            total=len(stacked_fluids[0].pressures),
        )
    else:
        flowing = [row for row in selection.taken if counts[row] > 0]
        gathered: list[ConnectionFluids] = []
        for row in flowing:
            fluids = get_connection_fluids(row)
            if len(fluids.pressures) != counts[row]:
                raise ValidationError(
                    f"`resolve_wells`: `well_row` {row} has {counts[row]} flowing "
                    f"connections but was given {len(fluids.pressures)} connections in "
                    "`connection_fluids`. These must match 1:1."
                )
            gathered.append(fluids)
        if gathered:
            fluid_starts[flowing] = np.concatenate(([0], np.cumsum(counts[flowing])[:-1]))
            kernel_fluids = stack_connection_fluids(fluids=gathered, dtype=dtype)
        else:
            kernel_fluids = ConnectionFluids(
                *(np.empty(0, dtype=dtype) for _ in ConnectionFluids._fields)  # type: ignore[arg-type]
            )

    relative_costs = get_relative_costs(
        compiled_system=compiled_system,
        selection=selection,
        counts=counts,  # type: ignore[arg-type]
    )
    settings, relaxed_settings = get_settings(
        compiled_system=compiled_system, plan=plan, options=options, dtype=dtype
    )
    return WellPass(
        selection=selection,
        inputs=build_well_inputs(
            compiled_system=compiled_system,
            selection=selection,
            fluid_starts=fluid_starts,
            surface_samples=surface_samples,
            dtype=dtype,
        ),
        wellbores=get_compiled_wellbores(selection=selection),
        surface_samples=surface_samples,
        vfps=get_compiled_vfps(selection=selection, compiled_system=compiled_system),
        tubing_fluids=get_compiled_tubing_fluids(selection=selection),
        fluids=kernel_fluids,
        scratch=plan.scratch,
        outputs=build_well_outputs(workspace=workspace),
        settings=settings,
        relaxed_settings=relaxed_settings,
        relative_costs=relative_costs,
        options=options,
    )


def get_thread_order(
    *,
    plan: WellPlan,
    name: str,
    rows: IntArray[OneDimension],
    relative_costs: NumberArray[OneDimension],
    thread_count: Integer,
    chunk_size: Integer,
) -> IntArray[OneDimension]:
    """
    Gives `order_wells_for_threads` of the wells of a pass, worked out once for as long as the
    plan, the threads and the chunk size stay the same.

    :param plan: The plan of the wells, which keeps the order.
    :param name: Which order this is, as the plan keeps several.
    :param rows: The rows of the wells to resolve, which follow from the plan.
    :param relative_costs: What resolving each of those wells costs, in the order of `rows`.
    :param thread_count: How many threads resolve the wells.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: The rows in the order to resolve them, shared between calls. Do not write to it.
    """
    key = (name, thread_count, chunk_size)
    kept = plan.memo.get(key)
    if kept is None:
        kept = order_wells_for_threads(
            rows=rows,
            relative_costs=relative_costs,
            thread_count=thread_count,
            chunk_size=chunk_size,
        )
        plan.memo[key] = kept
    return kept


def get_relative_costs(
    *,
    compiled_system: CompiledWellSystem,
    selection: WellSelection,
    counts: IntArray[OneDimension],
) -> NumberArray[OneDimension]:
    """
    Gives what resolving each well costs, in any one unit, to spread the wells over the threads.
    It follows from the plan alone, so it is worked out once for as long as the plan holds.

    :param compiled_system: The compiled well system.
    :param selection: The wells taken.
    :param counts: Per well, its flowing connections.
    :returns: The costs, shared between the passes of the plan. Do not write to it.
    """
    plan = selection.plan
    kept = plan.memo.get("relative_costs")
    if kept is not None:
        return kept
    controls = compiled_system.controls
    bhp_mode = (selection.is_injector & (selection.control_modes == INJECTOR_BHP)) | (
        ~selection.is_injector & (selection.control_modes == PRODUCER_BHP)
    )
    limit_counts = np.diff(controls.limits.well_offsets)
    # Measured per well, one under BHP control takes about a quarter of what one under oil rate
    # control takes, which takes about two thirds of what one under THP control takes. A stopped
    # well bisects, as a rate does, and a shut one does nothing.
    relative_costs = (
        np.where(selection.thp_mode, 11, np.where(bhp_mode, 2, 7))
        + 4 * selection.has_thp_limit
        + (limit_counts > 0)
    )
    relative_costs = np.where(compiled_system.open_statuses == STOPPED_WELL_TAG, 7, relative_costs)
    relative_costs = np.where(counts > 0, relative_costs, 0)
    plan.memo["relative_costs"] = relative_costs
    return typing.cast("NumberArray[OneDimension]", relative_costs)


def get_settings(
    *,
    compiled_system: CompiledWellSystem,
    plan: WellPlan,
    options: WellSolveOptions,
    dtype: np.dtype,
) -> tuple[CompiledSettings, CompiledSettings]:
    """
    Gives the numbers every well of a pass shares, with the strict tolerance and with the relaxed
    one. They are built again only when a value they are made of differs from what they were
    built with, which is read on each call because the unit constants can be set between calls.

    :param compiled_system: The compiled well system.
    :param plan: The plan of the wells, which keeps them.
    :param options: Solver tunables.
    :param dtype: The compute precision.
    :returns: The settings and the relaxed settings, shared between passes. Do not write to them.
    """
    key = (
        options.radial_flow_constant,
        options.maximum_well_iterations,
        options.well_convergence_tolerance,
        options.relaxed_well_convergence_tolerance,
        options.maximum_well_pressure_iterations,
        options.producer_bhp_floor,
        options.injector_bhp_bracket_multiplier,
        options.enforce_economic_limits,
        get_stb_to_volume_factor(compiled_system.unit_system),
        c.WELL_RATE_TARGET_WARNING_TOLERANCE,
        c.WELL_THP_TARGET_WARNING_TOLERANCE,
        dtype,
        compiled_system.controls.surface_rate_weights.dtype,
    )
    kept = plan.memo.get("settings")
    if kept is not None and kept[0] == key:
        return kept[1]
    pair = (
        build_settings(compiled_system=compiled_system, options=options, dtype=dtype),
        build_settings(
            compiled_system=compiled_system, options=options, dtype=dtype, relaxed=True
        ),
    )
    plan.memo["settings"] = (key, pair)
    return pair


def check_layout_once(
    *,
    compiled_system: CompiledWellSystem,
    plan: WellPlan,
    counts: IntArray[OneDimension],
    taken: IntArray[OneDimension],
    starts: IntArray[OneDimension],
    total: Integer,
) -> None:
    """
    Runs `check_stacked_layout` unless the same layout passed it already under the same plan: its
    answer follows from the plan, where the stacked fluids begin and how long they are.

    :param compiled_system: The compiled well system, for the names.
    :param plan: The plan of the wells, which keeps the layout that passed.
    :param counts: Per well, its flowing connections now.
    :param taken: The rows of the wells the pass takes.
    :param starts: Per well, where its connections begin in the stacked fluids.
    :param total: The connections in the stacked fluids.
    :raises ValidationError: As `check_stacked_layout`.
    """
    kept = plan.memo.get("layout")
    if kept is not None and kept[1] == total and np.array_equal(kept[0], starts):
        return
    check_stacked_layout(
        compiled_system=compiled_system, counts=counts, taken=taken, starts=starts, total=total
    )
    plan.memo["layout"] = (np.array(starts, copy=True), total)


def check_stacked_layout(
    *,
    compiled_system: CompiledWellSystem,
    counts: IntArray[OneDimension],
    taken: IntArray[OneDimension],
    starts: IntArray[OneDimension],
    total: Integer,
) -> None:
    """
    Checks that each well the pass takes has as many connections in the stacked fluids as it has
    flowing connections now, which they would not after a completion was opened or shut, or a
    well's crossflow or row status changed, since the fluids were gathered. The last well's span
    ends at the end of the fluids, which can hold more than the connections now flowing.

    :param compiled_system: The compiled well system, for the names.
    :param counts: Per well, its flowing connections now.
    :param taken: The rows of the wells the pass takes.
    :param starts: Per well, where its connections begin in the stacked fluids.
    :param total: The connections in the stacked fluids.
    :raises ValidationError: Naming the first well whose stacked connections differ from its
        flowing connections.
    """
    rows = taken[counts[taken] > 0]
    if len(rows) == 0:
        return
    bounds = np.append(np.unique(starts[starts >= 0]), total)
    stacked = bounds[np.searchsorted(bounds, starts[rows], side="right")] - starts[rows]
    # The stacked fluids can be a buffer longer than the connections now flowing, so the last
    # well's span only has to hold its connections
    last = starts[rows] == bounds[-2]
    wrong = np.flatnonzero(np.where(last, stacked < counts[rows], stacked != counts[rows]))
    if len(wrong):
        row = int(rows[wrong[0]])
        raise ValidationError(
            f"Well '{compiled_system.names[row]}' has {counts[row]} flowing connections but "
            f"{stacked[wrong[0]]} connections in the stacked fluids. A completion, a row status "
            "or the crossflow of the well changed after the fluids were gathered; gather them "
            "again."
        )


def refresh_well_targets(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, wells_pass: WellPass
) -> None:
    """
    Puts the controls and targets a group has allocated since the pass was built into the pass, in
    place, so that the wells that are solved again are solved against them.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param wells_pass: The pass, whose `control_modes` and `target_rates` are rewritten.
    """
    controls = compiled_system.controls
    plan = wells_pass.selection.plan
    group_tag = plan.memo.get("group_tag")
    if group_tag is None:
        group_tag = np.where(
            wells_pass.selection.is_injector,
            int(InjectorControlModeTag.GROUP),
            int(ProducerControlModeTag.GROUP),
        )
        plan.memo["group_tag"] = group_tag
    group_modes = workspace.group_control_modes
    substituted = (group_modes != UNSET_INT) & (controls.control_modes == group_tag)
    modes = wells_pass.inputs.control_modes
    modes[:] = controls.control_modes
    modes[substituted] = group_modes[substituted]
    target_rates = wells_pass.inputs.target_rates
    target_rates[:] = controls.target_rates
    target_rates[substituted] = workspace.group_target_rates[substituted]
