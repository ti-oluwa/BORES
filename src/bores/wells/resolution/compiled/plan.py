"""
Which wells a compiled pass takes, and what it needs to know about them beforehand.
"""

import typing

import numpy as np

from bores.precision import get_compute_dtype
from bores.types import (
    BooleanArray,
    IntArray,
    Integer,
    NumberArray,
    OneDimension,
)
from bores.wells.compile import (
    UNSET_INT,
    CompiledWellSystem,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
)
from bores.wells.hydraulics.base import (
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTable, VFPTables
from bores.wells.resolution.compiled.common import (
    CORRELATION_TAGS,
    INJECTOR_CONTROLLABLE,
    INJECTOR_KIND,
    INJECTOR_THP,
    PRODUCER_CONTROLLABLE,
    PRODUCER_THP,
    is_mode_in,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    build_compiled_fluid_tables,
    build_compiled_vfp_tables,
    build_compiled_wellbores,
)
from bores.wells.resolution.engine import is_held_to_zero_rate
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.tubing import resolve_well_tubing
from bores.wells.workspace import (
    WellsWorkspace,
)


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
    """The wells a compiled pass can take, and what is known about every well before it runs."""

    in_effect: BooleanArray[OneDimension]
    """Per well, whether the schedule has put it in effect."""

    taken: list[int]
    """The rows of the wells the compiled pass takes, in order."""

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
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None,
    plan_cache: dict[str, typing.Any] | None = None,
) -> WellSelection | None:
    """
    Chooses the wells the compiled pass takes.

    A well is taken if it is in effect, open with at least one flowing connection, and under BHP,
    rate or THP control. A VFP table or a tubing fluid table does not keep it out. A well under THP
    control or with a THP limit is taken only if it can evaluate a tubing head pressure without
    anything it does not have: a VFP table, a tubing fluid table, or a wellbore model with a
    surface sample.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param spec: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any.
    :param plan_cache: Where the plan of the wells is kept between calls. It is made again when
        the arrays it was made from, the tubing of a candidate (by identity), the tunables or
        the precision differ from what it was made with.
    :returns: The selection, or `None` when compiled resolution is off or the workspace is not in
        the compute precision.
    """
    n_wells = len(compiled_system.names)
    dtype = np.dtype(get_compute_dtype())
    in_effect = compiled_system.schedule_statuses != 0
    if not spec.use_compiled_resolution or workspace.bhps.dtype != dtype:
        return None

    controls = compiled_system.controls
    perforations = compiled_system.perforations
    limits = controls.limits
    group_modes = workspace.group_control_modes
    is_injector = controls.well_kinds == INJECTOR_KIND

    # What the plan of the wells depends on is compared on every call, not versioned: a schedule
    # action, a group's cutback or a raw write changes these arrays in place. The bytes are
    # compared, which is stricter than the values: a plan may be made again too often but is never
    # kept after its inputs changed
    inputs_now = (
        compiled_system.schedule_statuses,
        compiled_system.open_statuses,
        perforations.completion_statuses,
        perforations.schedule_statuses,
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
    tubings_now: list[typing.Any] | None = None
    if plan is not None and plan.spec == spec and plan.dtype == dtype:
        tubings_now = [get_tubing_performance(row) for row in plan.candidates]
        if not (
            all(a is b for a, b in zip(tubings_now, plan.tubings, strict=True))
            and all(
                kept.dtype == now.dtype
                and kept.shape == now.shape
                and kept.tobytes() == now.tobytes()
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
            spec=spec,
            dtype=dtype,
            inputs_now=inputs_now,
            get_tubing_performance=get_tubing_performance,
        )
        if plan_cache is not None:
            plan_cache["plan"] = plan

    target_rates = controls.target_rates.copy()
    group_substituted = plan.group_substituted
    target_rates[group_substituted] = workspace.group_target_rates[group_substituted]

    taken: list[int] = []
    wellbore_models: list[WellBoreModel | None] = [None] * n_wells
    vfp_tables: list[VFPTable | None] = [None] * n_wells
    surface_sample_by_well: list[SurfaceSample | None] = [None] * n_wells
    for row, wellbore, vfp_table in plan.eligible:
        # Only a correlation reads a surface sample: a VFP table and a tubing fluid table do not
        surface_sample = (
            get_surface_sample(row)
            if get_surface_sample is not None and wellbore is not None
            else None
        )
        if plan.needs_thp[row] and not (
            vfp_table is not None
            or (wellbore is not None and wellbore.tubing_fluid_table is not None)
            or (wellbore is not None and surface_sample is not None)
        ):
            continue
        if is_held_to_zero_rate(
            is_injector=bool(is_injector[row]),
            control_mode=plan.control_modes[row],
            target_rate=target_rates[row],
        ):
            # Resolved as a stopped well, which the compiled pass has no kernel for
            continue
        taken.append(row)
        surface_sample_by_well[row] = surface_sample
        wellbore_models[row] = wellbore
        vfp_tables[row] = vfp_table
    return WellSelection(
        in_effect=in_effect,  # type: ignore[arg-type]
        taken=taken,
        wellbore_models=wellbore_models,
        vfp_tables=vfp_tables,
        surface_sample_by_well=surface_sample_by_well,
        control_modes=plan.control_modes,
        target_rates=target_rates,
        is_injector=is_injector,  # type: ignore[arg-type]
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

    spec: WellControlSpec
    """The tunables it was made with."""

    dtype: np.dtype
    """The compute precision it was made with."""

    candidates: list[int]
    """The wells that are in effect, open with a flowing connection, and under a control a pass takes."""

    eligible: list[tuple[int, WellBoreModel | None, VFPTable | None]]
    """The candidates a compiled pass can take, with their correlation and VFP table."""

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

    wellbores: dict[tuple[int, ...], CompiledWellbores]
    """The compiled correlations of the wells a call took, by which models they are."""

    tubing_fluids: dict[tuple[int, ...], CompiledTubingFluidTables]
    """The compiled tubing fluid tables of the wells a call took, by which models they are."""

    vfps: dict[tuple[int, ...], CompiledVFPTables]
    """The compiled VFP tables of the wells a call took, by which tables they are."""


def plan_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    dtype: np.dtype,
    inputs_now: tuple[NumberArray[OneDimension], ...],
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
) -> WellPlan:
    """
    Works out which wells a compiled pass could take from their controls, statuses, limits and
    tubing, which is everything but their surface samples.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, whose group allocation is read.
    :param spec: Solver tunables.
    :param dtype: The compute precision.
    :param inputs_now: The arrays this is made from, `select_wells`.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :returns: The plan.
    """
    controls = compiled_system.controls
    limits = controls.limits
    is_injector = controls.well_kinds == INJECTOR_KIND
    in_effect = compiled_system.schedule_statuses != 0

    control_modes = controls.control_modes.copy()
    group_modes = workspace.group_control_modes
    group_substituted = (group_modes != UNSET_INT) & (
        control_modes
        == np.where(
            is_injector, int(InjectorControlModeTag.GROUP), int(ProducerControlModeTag.GROUP)
        )
    )
    control_modes[group_substituted] = group_modes[group_substituted]

    controllable = np.where(
        is_injector,
        is_mode_in(INJECTOR_CONTROLLABLE, control_modes),
        is_mode_in(PRODUCER_CONTROLLABLE, control_modes),
    )
    flowing_rows, flowing_offsets = get_flowing_layout(compiled_system=compiled_system)
    any_flowing = np.diff(flowing_offsets) > 0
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
    candidates = np.flatnonzero(
        in_effect & (compiled_system.open_statuses == 1) & controllable & any_flowing
    ).tolist()

    tubings: list[typing.Any] = []
    eligible: list[tuple[int, WellBoreModel | None, VFPTable | None]] = []
    for row in candidates:
        performance = get_tubing_performance(row)
        tubings.append(performance)
        tubing = resolve_well_tubing(
            tubing_performance=performance, compiled_system=compiled_system, well_row=row
        )
        wellbore = tubing.wellbore
        vfp_table = tubing.vfp_table
        if wellbore is None and spec.connection_pressure_mode == ConnectionPressureMode.HYDRAULIC:
            continue
        if wellbore is not None and wellbore.name not in CORRELATION_TAGS:
            continue
        if vfp_table is not None and not can_compile_vfp_table(table=vfp_table):
            continue
        eligible.append((row, wellbore, vfp_table))
    return WellPlan(
        inputs=tuple(array.copy() for array in inputs_now),
        tubings=tubings,
        spec=spec,
        dtype=dtype,
        candidates=candidates,
        eligible=eligible,
        control_modes=control_modes,  # type: ignore[arg-type]
        group_substituted=group_substituted,  # type: ignore[arg-type]
        needs_thp=has_thp_limit | thp_mode,  # type: ignore[arg-type]
        thp_mode=thp_mode,  # type: ignore[arg-type]
        has_thp_limit=has_thp_limit,  # type: ignore[arg-type]
        flowing_rows=flowing_rows,
        flowing_offsets=flowing_offsets,
        wellbores={},
        tubing_fluids={},
        vfps={},
    )


def can_compile_vfp_table(*, table: VFPTable) -> bool:
    """
    Checks whether a compiled pass can look a VFP table up. It cannot if the table logs a warning
    when a lookup falls outside it, which compiled code cannot do, or if it has too few tubing
    head pressures to find one from a bottom-hole pressure, which is an error to report.

    :param table: The VFP table.
    :returns: Whether a compiled pass can use it.
    """
    return not table.warn_on_extrapolation and len(table.grid.thps) >= 2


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
    Finds the connections that flow, which are in effect and open, and where each well's begin
    among them.

    :param compiled_system: The compiled well system.
    :returns: `(flowing_rows, flowing_offsets)`: the row of each flowing connection in the
        per-connection arrays of the system, and per well where its flowing connections start in
        that list, with one extra entry.
    """
    perforations = compiled_system.perforations
    flowing = (
        (perforations.completion_statuses == 1)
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
    dtype: np.dtype,
) -> CompiledWellInputs:
    """
    Puts what a compiled pass reads about every well into arrays.

    :param compiled_system: The compiled well system.
    :param selection: The wells taken, `select_wells`.
    :param fluid_starts: Per well, where its connections start in the stacked connection fluids.
    :param dtype: The compute precision.
    :returns: The inputs. Per-connection values are of the flowing connections only.
    """
    controls = compiled_system.controls
    perforations = compiled_system.perforations
    limits = controls.limits
    offsets = perforations.well_offsets
    control_modes = selection.control_modes
    target_rates = selection.target_rates
    wellbore_models = selection.wellbore_models
    surface_sample_by_well = selection.surface_sample_by_well
    flowing_rows = selection.plan.flowing_rows
    flowing_offsets = selection.plan.flowing_offsets
    branch_indices = perforations.branch_indices
    return CompiledWellInputs(
        perforation_offsets=offsets,
        flowing_offsets=flowing_offsets,
        flowing_rows=flowing_rows,
        well_indices=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.well_indices[flowing_rows], dtype=dtype),
        ),
        representative_depths=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.representative_depths[flowing_rows], dtype=dtype),
        ),
        representative_measured_depths=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.representative_measured_depths[flowing_rows], dtype=dtype),
        ),
        connection_conductivities=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.connection_conductivities[flowing_rows], dtype=dtype),
        ),
        branch_indices=branch_indices[flowing_rows] if len(branch_indices) else branch_indices,  # type: ignore[arg-type]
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
        control_modes=control_modes,
        target_rates=target_rates,
        surface_rate_weights=controls.surface_rate_weights,
        target_bhps=controls.target_bhps,
        target_thps=controls.target_thps,
        reports_thp=typing.cast(
            "IntArray[OneDimension]",
            np.array(
                [
                    int(
                        table is not None
                        or (wellbore is not None and wellbore.tubing_fluid_table is not None)
                        or (wellbore is not None and sample is not None)
                    )
                    for wellbore, sample, table in zip(
                        wellbore_models, surface_sample_by_well, selection.vfp_tables, strict=True
                    )
                ],
                dtype=np.int64,
            ),
        ),
        limit_well_offsets=limits.well_offsets,
        limit_kinds=limits.kinds,
        limit_quantities=limits.quantities,
        limit_min_values=limits.min_values,
        limit_max_values=limits.max_values,
        limit_workover_actions=limits.workover_actions,
        limit_end_run_flags=limits.end_run_flags,
        fluid_starts=fluid_starts,
    )
