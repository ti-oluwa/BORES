"""`CompiledWellSystem` resolution for one timestep."""

import math
import typing

import attrs

from bores.errors import ValidationError, WellConvergenceError
from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    IntArray,
    Integer,
    OneDimension,
    TwoDimensions,
)
from bores.wells.compile import (
    UNSET_INT,
    CompiledWellSystem,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.resolution import compiled
from bores.wells.resolution.compiled import compute_wells_derivatives
from bores.wells.resolution.derivatives import compute_well_derivatives
from bores.wells.resolution.engine import resolve_well_control
from bores.wells.resolution.groups.allocation import (
    allocate_group_targets,
    redistribute_group_shortfall,
)
from bores.wells.resolution.groups.limits import (
    GroupEconomicLimitOutcome,
    enforce_group_economic_limits,
)
from bores.wells.resolution.spec import UnitFactors, WellControlSpec
from bores.wells.workspace import WellsWorkspace

__all__ = ["resolve_wells"]


def describe_well_control(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> str:
    """
    Describes the control a well is resolved under, for an error that names the well.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace, whose group allocation is read.
    :param well_row: The well's row.
    :returns: The control mode and its target, such as `under OIL_RATE control with a target of
        1500.0` or `under BHP control at 1000.0`.
    """
    controls = compiled_system.controls
    is_injector = controls.well_kinds[well_row] == WellKind.INJECTOR
    mode = controls.control_modes[well_row]
    target_rate = controls.target_rates[well_row]
    group_tag = InjectorControlModeTag.GROUP if is_injector else ProducerControlModeTag.GROUP
    group_mode = workspace.group_control_modes[well_row]
    if mode == group_tag and group_mode != UNSET_INT:
        mode = group_mode
        target_rate = workspace.group_target_rates[well_row]

    tags = InjectorControlModeTag if is_injector else ProducerControlModeTag
    name = tags(mode).name
    if mode == tags.BHP:
        return f"under {name} control at {controls.target_bhps[well_row]}"
    if mode == tags.THP:
        return f"under {name} control at {controls.target_thps[well_row]}"
    return f"under {name} control with a target of {target_rate}"


def resolve_well_with_relaxed_retry(
    *,
    compiled_system: CompiledWellSystem,
    well_row: Integer,
    tubing_performance: WellBoreModel | VFPTables | None,
    connection_fluids: ConnectionFluids,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    surface_sample: SurfaceSample | None = None,
) -> None:
    """
    Resolves one well, and if it does not settle at the spec's strict tolerance, once more at the
    relaxed one before giving it up.

    OPM Flow also lets a well that misses its strict tolerance go on at a looser one. The well's
    arrays are overwritten by every attempt, so the second attempt starts from scratch.

    :param compiled_system: The compiled well system.
    :param well_row: The well's row.
    :param tubing_performance: What relates the well's BHP to its THP, if anything.
    :param connection_fluids: The conditions at the well's flowing connections.
    :param workspace: The wells workspace, updated in place.
    :param spec: Solver tunables, with the strict tolerance.
    :param surface_sample: The well's surface fluids, if it needs them.
    :raises WellConvergenceError: If the well does not settle at the relaxed tolerance either, or
        the relaxed tolerance is not looser than the strict one.
    """
    try:
        resolve_well_control(
            compiled_system=compiled_system,
            well_row=well_row,
            tubing_performance=tubing_performance,
            connection_fluids=connection_fluids,
            workspace=workspace,
            spec=spec,
            surface_sample=surface_sample,
        )
    except WellConvergenceError:
        if spec.relaxed_well_convergence_tolerance <= spec.well_convergence_tolerance:
            raise
        resolve_well_control(
            compiled_system=compiled_system,
            well_row=well_row,
            tubing_performance=tubing_performance,
            connection_fluids=connection_fluids,
            workspace=workspace,
            spec=attrs.evolve(
                spec, well_convergence_tolerance=spec.relaxed_well_convergence_tolerance
            ),
            surface_sample=surface_sample,
        )


def resolve_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None = None,
    get_connection_derivatives: typing.Callable[[Integer], ConnectionDerivatives] | None = None,
    enforce_economic_limits: Boolean | None = None,
    only_binding_thp: Boolean = False,
    stacked_fluids: tuple[ConnectionFluids, IntArray[OneDimension]] | None = None,
    stacked_derivatives: ConnectionDerivatives | None = None,
    bhp_response: FloatArray[TwoDimensions] | None = None,
    response_done: BooleanArray[OneDimension] | None = None,
    plan_cache: dict[str, typing.Any] | None = None,
) -> dict[str, GroupEconomicLimitOutcome]:
    """
    Resolves every well in `compiled_system` for one timestep, in the
    order a `GRUP`-mode well and a group economic limit both need:

    1. Allocates every group's own target across its `GRUP`-mode members
       (`allocate_group_targets`), giving each a concrete mode and target for this pass.
       A group whose own control mode has no directly allocatable target
       (`FLD`/`NONE`/`VREP`/`REIN`) is skipped. Its members are
       controlled some other way, not this group's own target.
    2. Resolves every active well's control, now that none are left in `GRUP` mode. The wells
       `compiled.resolve_wells` can take are resolved together in one compiled pass across
       threads, and the rest one at a time (`resolve_well_control`).
    3. Redistributes any shortfall left in a group's own target across
       whichever of its members have headroom
       (`redistribute_group_shortfall`), re-resolving each one boosted.
    4. Enforces every group's own `GECON` limits
       (`enforce_group_economic_limits`), which may shut a member well,
       cut a group's target, or both with each followed by its own
       reallocation and re-resolution of the wells it affects, so the
       workspace is fully consistent before this function returns.
    5. If `get_connection_derivatives` is given, computes every well's derivatives
       (`compute_well_derivatives`) from the settled solution.

    :param compiled_system: The compiled well system to resolve.
    :param workspace: This run's `WellsWorkspace`, updated in place.
    :param spec: Solver tunables, shared by every well and group.
    :param get_tubing_performance: Given a well row, what relates its BHP to its THP
        (a `WellBoreModel` or a `VFPTables` collection), or `None` if it has none.
    :param get_connection_fluids: Given a well row, its active, open
        connections' current reservoir conditions.
    :param get_surface_sample: Given a well row, its surface
        fluid properties, or `None` if it has no THP control/limit to
        check. Omit if no well in the system ever needs this.
    :param get_connection_derivatives: Given a well row, how its connections' fluid properties
        change with their cells' unknowns. Omit to skip computing the well derivatives, which
        need a workspace built with `well_offsets`.
    :param enforce_economic_limits: Overrides `spec.enforce_economic_limits` when given; `None`
        uses the spec. Whether `WECON` and `GECON` limits are checked and acted on.
        A solver turns it off inside its Newton iterations, where an unconverged pressure must
        not shut a well or cut a group's target for good, and checks once on the converged state.
        With it off the group limits are skipped and `economic_shutins` is left as it is.
    :param stacked_fluids: Passed to `compiled.resolve_wells`: every well's connection fluids
        already stacked, with where each well's begin.
    :param only_binding_thp: Passed to `compute_well_derivatives`: skip the tubing head pressure
        derivatives of a well that is not held to its tubing head pressure.
    :param stacked_derivatives: How `stacked_fluids` change with the cells' unknowns, in the same
        order. With it, `bhp_response` and `only_binding_thp`, the wells that
        `compute_wells_derivatives` can take get their derivatives in one compiled pass.
    :param bhp_response: Shape `(n_perforations, 3)`. How each well's bottom-hole pressure
        changes with its cells, written for the wells that one compiled pass takes.
    :param plan_cache: Where the plan of the compiled passes is kept between calls, passed to
        `select_wells`.
    :param response_done: Shape `(n_wells,)`, written. Whether `bhp_response` has the row of
        each well.
    :returns: Each group's own `enforce_group_economic_limits` outcome,
        keyed by group name. Empty if `compiled_system.group_controls` is `None`.
    """
    # One copy of the spec per call, with the unit constants worked out afresh for it
    if (
        enforce_economic_limits is not None
        and enforce_economic_limits != spec.enforce_economic_limits
    ):
        spec = attrs.evolve(
            spec,
            enforce_economic_limits=bool(enforce_economic_limits),
            unit_factors=UnitFactors(),
        )
    else:
        spec = attrs.evolve(spec, unit_factors=UnitFactors())

    group_controls = compiled_system.group_controls
    workspace.group_control_modes[:] = UNSET_INT
    workspace.group_target_rates[:] = math.nan
    allocated_wells_by_group: dict[str, tuple[str, ...]] = {}

    if group_controls is not None:
        for group_name in group_controls.names:
            try:
                allocated_wells_by_group[group_name] = allocate_group_targets(
                    group_name, well_system=compiled_system, workspace=workspace
                )
            except ValidationError:
                # This group's own control mode has no directly
                # allocatable rate target. Its members are controlled
                # some other way, not this group's own target.
                continue

    for well_row in compiled.resolve_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_connection_fluids=get_connection_fluids,
        get_surface_sample=get_surface_sample,
        stacked_fluids=stacked_fluids,
        plan_cache=plan_cache,
    ):
        try:
            resolve_well_with_relaxed_retry(
                compiled_system=compiled_system,
                well_row=well_row,
                tubing_performance=get_tubing_performance(well_row),
                connection_fluids=get_connection_fluids(well_row),
                workspace=workspace,
                spec=spec,
                surface_sample=(get_surface_sample(well_row) if get_surface_sample else None),
            )
        except WellConvergenceError as exc:
            raise WellConvergenceError(
                f"Well {compiled_system.names[well_row]!r}, "
                f"{describe_well_control(compiled_system=compiled_system, workspace=workspace, well_row=well_row)}: {exc}"
            ) from exc

    outcomes: dict[str, GroupEconomicLimitOutcome] = {}
    if group_controls is not None:
        for group_name, allocated_wells in allocated_wells_by_group.items():
            if not allocated_wells:
                continue
            redistribute_group_shortfall(
                group_name=group_name,
                allocated_wells=allocated_wells,
                well_system=compiled_system,
                workspace=workspace,
                spec=spec,
                get_tubing_performance=get_tubing_performance,
                get_connection_fluids=get_connection_fluids,
                get_surface_sample=get_surface_sample,
            )

        group_limits = group_controls.limits
        for group_row, group_name in enumerate(group_controls.names):
            has_limits = (
                group_limits.group_offsets[group_row] != group_limits.group_offsets[group_row + 1]
            )
            if not has_limits or not spec.enforce_economic_limits:
                continue
            outcomes[group_name] = enforce_group_economic_limits(
                group_name=group_name,
                well_system=compiled_system,
                workspace=workspace,
                spec=spec,
                get_tubing_performance=get_tubing_performance,
                get_connection_fluids=get_connection_fluids,
                get_surface_sample=get_surface_sample,
            )

    if get_connection_derivatives is not None:
        rows: typing.Iterable[Integer] = range(len(compiled_system.names))
        if response_done is not None:
            response_done[:] = False

        if (
            only_binding_thp
            and stacked_fluids is not None
            and stacked_derivatives is not None
            and bhp_response is not None
        ):
            rows = compute_wells_derivatives(
                compiled_system=compiled_system,
                workspace=workspace,
                spec=spec,
                get_tubing_performance=get_tubing_performance,
                get_surface_sample=get_surface_sample,
                stacked_fluids=stacked_fluids,
                stacked_derivatives=stacked_derivatives,
                bhp_response=bhp_response,
                plan_cache=plan_cache,
            ).tolist()
            if response_done is not None:
                response_done[:] = True
                response_done[rows] = False

        for well_row in rows:
            compute_well_derivatives(
                compiled_system=compiled_system,
                well_row=well_row,
                tubing_performance=get_tubing_performance(well_row),
                connection_fluids=get_connection_fluids(well_row),
                connection_derivatives=get_connection_derivatives(well_row),
                workspace=workspace,
                spec=spec,
                surface_sample=(get_surface_sample(well_row) if get_surface_sample else None),
                only_binding_thp=only_binding_thp,
            )
    return outcomes
