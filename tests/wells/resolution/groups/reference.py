"""
The group allocation, redistribution and limit enforcement that the compiled group kernels
replaced, kept in plain Python as the reference they are held to. Every comparison of the compiled
groups with this reference goes through `resolve_by_reference`, so the day these loops are replaced
by stored values only that function changes.
"""

import math
import typing

import attrs
import numpy as np

from bores.errors import StopSimulation, ValidationError
from bores.types import Integer, Number
from bores.wells.compile import (
    GROUP_TO_INJECTOR_MODE_TAG,
    GROUP_TO_PRODUCER_MODE_TAG,
    UNSET_INT,
    CompiledWellSystem,
    FluidPhaseTag,
    GroupKind,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
    WorkoverActionTag,
)
from bores.wells.hydraulics.base import ConnectionFluids
from bores.wells.resolution import compiled
from bores.wells.resolution.compiled.plan import WellPass
from bores.wells.resolution.compiled.resolve import resolve_group_members
from bores.wells.resolution.groups.limits import GroupEconomicLimitOutcome
from bores.wells.resolution.limits import check_economic_violation
from bores.wells.resolution.spec import UnitFactors, WellControlSpec
from bores.wells.workspace import WellsWorkspace


def sum_rates(
    *, workspace: WellsWorkspace, rows: typing.Sequence[Integer]
) -> tuple[Number, Number, Number]:
    """Sums the surface oil, water and gas rates of the wells in `rows`, in order."""
    oil = water = gas = 0.0
    for row in rows:
        oil += workspace.surface_oil_rates[row]
        water += workspace.surface_water_rates[row]
        gas += workspace.surface_gas_rates[row]
    return oil, water, gas


def weight_of(guide_rates: typing.Any, row: Integer) -> Number:
    """A guide rate, with an unset one counting as 1."""
    weight = guide_rates[row]
    return 1.0 if math.isnan(weight) else weight


def allocate_group_targets(
    group_name: str, well_system: CompiledWellSystem, workspace: WellsWorkspace
) -> tuple[str, ...]:
    """Splits a group's target over its eligible `GRUP` members by guide rate."""
    group_controls = well_system.group_controls
    assert group_controls is not None
    group_row = group_controls.group_row(name=group_name)
    group_kind = group_controls.group_kinds[group_row]
    group_mode = group_controls.control_modes[group_row]
    is_injection = group_kind == GroupKind.INJECTOR
    target_mode_tag = (
        GROUP_TO_INJECTOR_MODE_TAG.get(group_mode)
        if is_injection
        else GROUP_TO_PRODUCER_MODE_TAG.get(group_mode)
    )
    if target_mode_tag is None:
        raise ValidationError(f"Group {group_name!r} has no allocatable control mode.")

    target_rate = group_controls.target_rates[group_row]
    if np.isnan(target_rate):
        raise ValidationError(f"Group {group_name!r}'s control has no `target_rate`.")

    start = group_controls.member_offsets[group_row]
    stop = group_controls.member_offsets[group_row + 1]
    group_mode_tag = InjectorControlModeTag.GROUP if is_injection else ProducerControlModeTag.GROUP
    expected_kind = WellKind.INJECTOR if is_injection else WellKind.PRODUCER
    controls = well_system.controls
    eligible = [
        int(row)
        for row in group_controls.member_well_indices[start:stop]
        if well_system.well_kinds[row] == expected_kind
        and controls.control_modes[row] == group_mode_tag
        and workspace.economic_shutins[row] == 0
        and len(well_system.get_flowing_connection_rows(well_row=row)) > 0
    ]
    if not eligible:
        return ()

    total_weight = 0.0
    for row in eligible:
        total_weight += weight_of(controls.guide_rates, row)
    for row in eligible:
        weight = weight_of(controls.guide_rates, row)
        workspace.group_target_rates[row] = target_rate * (weight / total_weight)
        workspace.group_control_modes[row] = target_mode_tag
    return tuple(well_system.names[row] for row in eligible)


def get_group_controlled_rate(
    *, well_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> Number:
    """A member's own resolved rate, in the quantity its group target is in."""
    controls = well_system.controls
    mode = controls.control_modes[well_row]
    if workspace.group_control_modes[well_row] != UNSET_INT:
        mode = workspace.group_control_modes[well_row]

    if well_system.well_kinds[well_row] == WellKind.INJECTOR:
        if mode == InjectorControlModeTag.RATE:
            phase = controls.injected_phases[well_row]
            if phase == FluidPhaseTag.OIL:
                return workspace.surface_oil_rates[well_row]
            if phase == FluidPhaseTag.WATER:
                return workspace.surface_water_rates[well_row]
            return workspace.surface_gas_rates[well_row]
        return (
            workspace.oil_rates[well_row]
            + workspace.water_rates[well_row]
            + workspace.gas_rates[well_row]
        )

    if mode == ProducerControlModeTag.OIL_RATE:
        return workspace.surface_oil_rates[well_row]
    if mode == ProducerControlModeTag.WATER_RATE:
        return workspace.surface_water_rates[well_row]
    if mode == ProducerControlModeTag.GAS_RATE:
        return workspace.surface_gas_rates[well_row]
    if mode == ProducerControlModeTag.LIQUID_RATE:
        return workspace.surface_oil_rates[well_row] + workspace.surface_water_rates[well_row]
    return (
        workspace.oil_rates[well_row]
        + workspace.water_rates[well_row]
        + workspace.gas_rates[well_row]
    )


def redistribute_group_shortfall(
    *,
    allocated_wells: typing.Sequence[str],
    well_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    wells_pass: WellPass,
) -> None:
    """Moves what members cannot deliver to the members that can, until it clears."""
    if not allocated_wells:
        return
    controls = well_system.controls
    members = [well_system.well_row(name=name) for name in allocated_wells]
    targets = workspace.group_target_rates
    for _ in range(spec.maximum_well_iterations):
        total_shortfall = 0.0
        headroom: list[int] = []
        for row in members:
            target = targets[row]
            if math.isnan(target):
                continue
            actual = get_group_controlled_rate(
                well_system=well_system, workspace=workspace, well_row=row
            )
            gap = target - actual
            tolerance = (
                abs(target) * spec.well_convergence_tolerance
                if target != 0
                else (spec.well_convergence_tolerance)
            )
            if gap > tolerance:
                total_shortfall += gap
                targets[row] = actual
            elif gap <= tolerance:
                headroom.append(row)
        if total_shortfall <= 0 or not headroom:
            break

        total_weight = 0.0
        for row in headroom:
            total_weight += weight_of(controls.guide_rates, row)
        for row in headroom:
            targets[row] += total_shortfall * (weight_of(controls.guide_rates, row) / total_weight)
        resolve_group_members(
            compiled_system=well_system, workspace=workspace, wells_pass=wells_pass, rows=headroom
        )


def reallocate_and_reresolve(
    *,
    group_name: str,
    well_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    open_members: typing.Sequence[Integer],
    wells_pass: WellPass,
) -> tuple[str, ...]:
    """Allocates a group's target again over its open members, and solves them again."""
    open_set = set(open_members)
    reallocated = allocate_group_targets(group_name, well_system, workspace)
    reresolved = [name for name in reallocated if well_system.well_row(name=name) in open_set]
    resolve_group_members(
        compiled_system=well_system,
        workspace=workspace,
        wells_pass=wells_pass,
        rows=[well_system.well_row(name=name) for name in reresolved],
    )
    redistribute_group_shortfall(
        allocated_wells=reresolved,
        well_system=well_system,
        workspace=workspace,
        spec=spec,
        wells_pass=wells_pass,
    )
    return tuple(reresolved)


def shut_in_member_well(
    well_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> None:
    """Zeroes one member's rates, as an economic shut-in does."""
    workspace.economic_shutins[well_row] = 1
    workspace.group_control_modes[well_row] = UNSET_INT
    workspace.group_target_rates[well_row] = math.nan
    for name in (
        "oil_rates",
        "water_rates",
        "gas_rates",
        "surface_oil_rates",
        "surface_water_rates",
        "surface_gas_rates",
    ):
        getattr(workspace, name)[well_row] = 0.0

    start = well_system.perforations.well_offsets[well_row]
    stop = well_system.perforations.well_offsets[well_row + 1]
    resolved = ~np.isnan(workspace.connection_pressures[start:stop])
    for name in ("connection_oil_rates", "connection_water_rates", "connection_gas_rates"):
        getattr(workspace, name)[start:stop][resolved] = 0.0


def enforce_group_economic_limits(
    *,
    group_name: str,
    well_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    wells_pass: WellPass,
) -> GroupEconomicLimitOutcome:
    """Drives a group to a state that meets its `GECON` limits."""
    group_controls = well_system.group_controls
    assert group_controls is not None
    group_row = group_controls.group_row(name=group_name)
    limits = group_controls.limits
    limits_start = limits.group_offsets[group_row]
    limits_end = limits.group_offsets[group_row + 1]
    if limits_start == limits_end:
        return GroupEconomicLimitOutcome(
            satisfied=True, shut_wells=(), rate_cutback_applied=False, reallocated_wells=()
        )

    start = group_controls.member_offsets[group_row]
    stop = group_controls.member_offsets[group_row + 1]
    expected_kind = (
        WellKind.INJECTOR
        if group_controls.group_kinds[group_row] == GroupKind.INJECTOR
        else WellKind.PRODUCER
    )
    open_members = [
        int(row)
        for row in group_controls.member_well_indices[start:stop]
        if well_system.well_kinds[row] == expected_kind
        and workspace.economic_shutins[row] == 0
        and not math.isnan(workspace.bhps[row])
    ]
    guide_rates = well_system.controls.guide_rates
    shut_wells: list[str] = []
    reallocated_wells: list[str] = []
    cutback = False

    def violated() -> int:
        oil, water, gas = sum_rates(workspace=workspace, rows=open_members)
        from bores.types import PhaseValues

        return int(
            check_economic_violation(
                limits=limits,
                limits_start=limits_start,
                limits_end=limits_end,
                rates=PhaseValues(oil=oil, water=water, gas=gas),  # type: ignore[arg-type]
                skip_unenforced=False,
            )
        )

    def outcome(*, satisfied: bool) -> GroupEconomicLimitOutcome:
        return GroupEconomicLimitOutcome(
            satisfied=satisfied,
            shut_wells=tuple(shut_wells),
            rate_cutback_applied=cutback,
            reallocated_wells=tuple(reallocated_wells),
        )

    for _ in range(spec.maximum_well_iterations):
        row = violated()
        if row == UNSET_INT:
            return outcome(satisfied=True)

        action = WorkoverActionTag(limits.workover_actions[row])
        end_run = bool(limits.end_run_flags[row])
        if action == WorkoverActionTag.NONE:
            return outcome(satisfied=False)
        if action == WorkoverActionTag.RATE:
            if end_run:
                raise StopSimulation(f"Group {group_name!r} breached a `GECON` limit.")
            group_controls.target_rates[group_row] *= spec.group_rate_cutback_factor
            cutback = True
        else:
            if not open_members:
                if end_run:
                    raise StopSimulation(f"Group {group_name!r} has no member left to shut.")
                return outcome(satisfied=False)
            weights = [weight_of(guide_rates, row) for row in open_members]
            candidate = open_members[int(np.argmin(weights))]
            shut_in_member_well(well_system, workspace, candidate)
            shut_wells.append(well_system.names[candidate])
            open_members.remove(candidate)
            if end_run:
                raise StopSimulation(f"Group {group_name!r} shut {candidate} and ends the run.")

        resolved = reallocate_and_reresolve(
            group_name=group_name,
            well_system=well_system,
            workspace=workspace,
            spec=spec,
            open_members=open_members,
            wells_pass=wells_pass,
        )
        reallocated_wells.extend(name for name in resolved if name not in reallocated_wells)

    return outcome(satisfied=violated() == UNSET_INT)


def resolve_by_reference(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], typing.Any],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    enforce_economic_limits: bool | None = None,
) -> dict[str, GroupEconomicLimitOutcome]:
    """
    Resolves the wells of a system with the groups handled in plain Python, one group and one
    member at a time, as the compiled group kernels must agree with.
    """
    if enforce_economic_limits is not None:
        spec = attrs.evolve(spec, enforce_economic_limits=enforce_economic_limits)
    spec = attrs.evolve(spec, unit_factors=UnitFactors())
    group_controls = compiled_system.group_controls
    workspace.group_control_modes[:] = UNSET_INT
    workspace.group_target_rates[:] = math.nan
    allocated: dict[str, tuple[str, ...]] = {}
    if group_controls is not None:
        for name in group_controls.names:
            try:
                allocated[name] = allocate_group_targets(name, compiled_system, workspace)
            except ValidationError:
                continue

    wells_pass = compiled.resolve_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_connection_fluids=get_connection_fluids,
    )
    outcomes: dict[str, GroupEconomicLimitOutcome] = {}
    if group_controls is None:
        return outcomes

    for wells in allocated.values():
        redistribute_group_shortfall(
            allocated_wells=wells,
            well_system=compiled_system,
            workspace=workspace,
            spec=spec,
            wells_pass=wells_pass,
        )
    limits = group_controls.limits
    for row, name in enumerate(group_controls.names):
        if limits.group_offsets[row] == limits.group_offsets[row + 1]:
            continue
        if not spec.enforce_economic_limits:
            continue
        outcomes[name] = enforce_group_economic_limits(
            group_name=name,
            well_system=compiled_system,
            workspace=workspace,
            spec=spec,
            wells_pass=wells_pass,
        )
    return outcomes


WORKSPACE_FIELDS = (
    "bhps",
    "oil_rates",
    "water_rates",
    "gas_rates",
    "surface_oil_rates",
    "surface_water_rates",
    "surface_gas_rates",
    "connection_oil_rates",
    "connection_water_rates",
    "connection_gas_rates",
    "group_control_modes",
    "group_target_rates",
    "economic_shutins",
)
"""The arrays of the wells workspace that the group loops leave their result in."""


def compare_with_reference(
    make_deck: typing.Callable[[], typing.Any],
    *,
    enforce_economic_limits: bool | None = None,
) -> tuple[typing.Any, typing.Any, dict[str, GroupEconomicLimitOutcome]]:
    """
    Resolves one deck with the compiled groups and an identical one with the reference, and checks
    that they agree on every array the groups write, on the groups' own targets and on the
    outcomes of the limits. This is the only place the two are compared.

    :param make_deck: Builds a fresh, unresolved `GroupDeck`. Called twice.
    :param enforce_economic_limits: Passed to both.
    :returns: The compiled path's deck and the reference's deck, and the outcomes of the compiled
        path, for the checks that are about more than agreement.
    """
    from bores.wells.resolution import groups as _groups  # noqa: F401
    from bores.wells.resolution.system import resolve_wells

    compiled_deck, reference_deck = make_deck(), make_deck()
    actual = resolve_wells(
        compiled_system=compiled_deck.compiled,
        workspace=compiled_deck.workspace,
        spec=attrs.evolve(compiled_deck.spec, retire_short_group_members=False),
        get_tubing_performance=compiled_deck.get_tubing,
        get_connection_fluids=compiled_deck.get_fluids,
        enforce_economic_limits=enforce_economic_limits,
    )
    expected = resolve_by_reference(
        compiled_system=reference_deck.compiled,
        workspace=reference_deck.workspace,
        spec=reference_deck.spec,
        get_tubing_performance=reference_deck.get_tubing,
        get_connection_fluids=reference_deck.get_fluids,
        enforce_economic_limits=enforce_economic_limits,
    )
    for name in WORKSPACE_FIELDS:
        np.testing.assert_allclose(
            getattr(compiled_deck.workspace, name),
            getattr(reference_deck.workspace, name),
            rtol=1e-12,
            atol=1e-12,
            err_msg=name,
        )
    np.testing.assert_allclose(
        compiled_deck.compiled.group_controls.target_rates,  # type: ignore[union-attr]
        reference_deck.compiled.group_controls.target_rates,  # type: ignore[union-attr]
        rtol=1e-14,
    )
    assert actual == expected
    return compiled_deck, reference_deck, actual
