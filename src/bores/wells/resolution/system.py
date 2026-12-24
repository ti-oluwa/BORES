"""`CompiledWellSystem` resolution for one timestep."""

import math
import typing

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    IntArray,
    Integer,
    OneDimension,
    TwoDimensions,
)
from bores.wells.compile import UNSET_INT, CompiledWellSystem
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.resolution import compiled
from bores.wells.resolution.compiled import compute_wells_derivatives
from bores.wells.resolution.compiled.derivatives import stack_connection_derivatives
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
    2. Resolves every well in effect, now that none are left in `GRUP` mode, in one compiled
       pass across threads (`compiled.resolve_wells`): each under its control, or for no flow in
       total if it is stopped or held to a rate of zero, or recorded as shut if nothing flows.
       A well that fails is raised once every well is written.
    3. Redistributes any shortfall left in a group's own target across
       whichever of its members have headroom
       (`redistribute_group_shortfall`), re-resolving the ones boosted in one pass.
    4. Enforces every group's own `GECON` limits
       (`enforce_group_economic_limits`), which may shut a member well,
       cut a group's target, or both with each followed by its own
       reallocation and re-resolution of the wells it affects, so the
       workspace is fully consistent before this function returns.
    5. If `get_connection_derivatives` is given, computes every well's derivatives
       (`compute_wells_derivatives`) from the settled solution, in one pass that shares the
       inputs of step 2.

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
        already stacked, with where each well's begin, in the compute precision.
    :param only_binding_thp: Skip the tubing head pressure derivatives of a well that is not held
        to its tubing head pressure.
    :param stacked_derivatives: How `stacked_fluids` change with the cells' unknowns, in the same
        order. Gathered from `get_connection_derivatives` if not given.
    :param bhp_response: Shape `(n_perforations, 3)`. How each well's bottom-hole pressure
        changes with its cells, written for the wells in effect. A scratch array if not given.
    :param plan_cache: Where the plan of the compiled passes is kept between calls, passed to
        `select_wells`.
    :param response_done: Shape `(n_wells,)`, written. Whether `bhp_response` has the row of
        each well. A pending well has none.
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
            enforce_economic_limits=enforce_economic_limits,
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

    wells_pass = compiled.resolve_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_connection_fluids=get_connection_fluids,
        get_surface_sample=get_surface_sample,
        stacked_fluids=stacked_fluids,
        plan_cache=plan_cache,
    )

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
                wells_pass=wells_pass,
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
                wells_pass=wells_pass,
            )

    if get_connection_derivatives is not None:
        if stacked_derivatives is None:
            counts = np.diff(wells_pass.selection.plan.flowing_offsets)
            stacked_derivatives = stack_connection_derivatives(
                derivatives=[
                    get_connection_derivatives(row)
                    for row in wells_pass.selection.taken
                    if counts[row] > 0
                ],
                dtype=workspace.bhps.dtype,
            )
        if bhp_response is None:
            bhp_response = np.zeros((compiled_system.perforations.cell_indices.shape[0], 3))

        rows = compute_wells_derivatives(
            compiled_system=compiled_system,
            workspace=workspace,
            wells_pass=wells_pass,
            stacked_derivatives=stacked_derivatives,
            bhp_response=bhp_response,
            every_thp=not only_binding_thp,
        )
        if response_done is not None:
            response_done[:] = False
            response_done[rows] = True
    return outcomes
