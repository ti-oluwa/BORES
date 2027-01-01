"""Loads a (resolved) compiled well structure back into rich, readable objects."""

import attrs
import numpy as np

from bores.types import Boolean, FluidPhase, Integer, UnitSystem
from bores.utils import none_if_nan
from bores.wells.base import CompletionStatus, Perforation, Well, Wells, WellStatus, WellType
from bores.wells.controls import (
    BHPLimit,
    DrawdownLimit,
    EconomicLimit,
    EconomicQuantity,
    InjectorControl,
    InjectorControlMode,
    Limit,
    ProducerControl,
    ProducerControlMode,
    RateLimit,
    RateQuantity,
    THPLimit,
    WellControl,
    WellControls,
    WorkoverAction,
)
from bores.wells.groups import (
    GroupControl,
    GroupControls,
    GroupInjectorControlMode,
    GroupProducerControlMode,
)
from bores.wells.model import WellSystem
from bores.wells.runtime.compile import (
    INJECTOR_KIND,
    UNSET_INT,
    CompiledGroupControls,
    CompiledGroupLimits,
    CompiledPerforations,
    CompiledWellControls,
    CompiledWellSystem,
    EconomicQuantityTag,
    FluidPhaseTag,
    GroupInjectorControlModeTag,
    GroupKind,
    GroupProducerControlModeTag,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    RateQuantityTag,
    WellKind,
    WorkoverActionTag,
    get_well_open_status,
)

__all__ = [
    "decompile_control",
    "decompile_group_control",
    "decompile_group_controls",
    "decompile_group_limit",
    "decompile_limit",
    "decompile_perforation",
    "decompile_perforations",
    "decompile_well",
    "decompile_well_control",
    "decompile_well_controls",
    "decompile_well_perforations",
    "decompile_well_system",
    "decompile_wells",
    "has_decompilable_control",
]

PRODUCER_MODE_FROM_TAG = {
    ProducerControlModeTag.OIL_RATE: ProducerControlMode.OIL_RATE,
    ProducerControlModeTag.WATER_RATE: ProducerControlMode.WATER_RATE,
    ProducerControlModeTag.GAS_RATE: ProducerControlMode.GAS_RATE,
    ProducerControlModeTag.LIQUID_RATE: ProducerControlMode.LIQUID_RATE,
    ProducerControlModeTag.RESERVOIR_VOLUME_RATE: ProducerControlMode.RESERVOIR_VOLUME_RATE,
    ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE: ProducerControlMode.HISTORY_RESERVOIR_VOLUME_RATE,
    ProducerControlModeTag.BHP: ProducerControlMode.BHP,
    ProducerControlModeTag.THP: ProducerControlMode.THP,
    ProducerControlModeTag.GROUP: ProducerControlMode.GROUP,
}
INJECTOR_MODE_FROM_TAG = {
    InjectorControlModeTag.RATE: InjectorControlMode.RATE,
    InjectorControlModeTag.RESERVOIR_VOLUME_RATE: InjectorControlMode.RESERVOIR_VOLUME_RATE,
    InjectorControlModeTag.BHP: InjectorControlMode.BHP,
    InjectorControlModeTag.THP: InjectorControlMode.THP,
    InjectorControlModeTag.GROUP: InjectorControlMode.GROUP,
}
GROUP_PRODUCER_MODE_FROM_TAG = {
    GroupProducerControlModeTag.OIL_RATE: GroupProducerControlMode.OIL_RATE,
    GroupProducerControlModeTag.WATER_RATE: GroupProducerControlMode.WATER_RATE,
    GroupProducerControlModeTag.GAS_RATE: GroupProducerControlMode.GAS_RATE,
    GroupProducerControlModeTag.LIQUID_RATE: GroupProducerControlMode.LIQUID_RATE,
    GroupProducerControlModeTag.RESERVOIR_VOLUME_RATE: (
        GroupProducerControlMode.RESERVOIR_VOLUME_RATE
    ),
    GroupProducerControlModeTag.FIELD: GroupProducerControlMode.FIELD,
    GroupProducerControlModeTag.NONE: GroupProducerControlMode.NONE,
}
GROUP_INJECTOR_MODE_FROM_TAG = {
    GroupInjectorControlModeTag.RATE: GroupInjectorControlMode.RATE,
    GroupInjectorControlModeTag.RESERVOIR_VOLUME_RATE: (
        GroupInjectorControlMode.RESERVOIR_VOLUME_RATE
    ),
    GroupInjectorControlModeTag.VOIDAGE_REPLACEMENT: GroupInjectorControlMode.VOIDAGE_REPLACEMENT,
    GroupInjectorControlModeTag.REINJECTION: GroupInjectorControlMode.REINJECTION,
    GroupInjectorControlModeTag.FIELD: GroupInjectorControlMode.FIELD,
}
RATE_QUANTITY_FROM_TAG = {
    RateQuantityTag.OIL: RateQuantity.OIL,
    RateQuantityTag.WATER: RateQuantity.WATER,
    RateQuantityTag.GAS: RateQuantity.GAS,
    RateQuantityTag.LIQUID: RateQuantity.LIQUID,
    RateQuantityTag.RESERVOIR: RateQuantity.RESERVOIR,
}
ECONOMIC_QUANTITY_FROM_TAG = {
    EconomicQuantityTag.WATER_CUT: EconomicQuantity.WATER_CUT,
    EconomicQuantityTag.GOR: EconomicQuantity.GOR,
    EconomicQuantityTag.WATER_GAS_RATIO: EconomicQuantity.WATER_GAS_RATIO,
    EconomicQuantityTag.OIL_RATE: EconomicQuantity.OIL_RATE,
    EconomicQuantityTag.GAS_RATE: EconomicQuantity.GAS_RATE,
}
WORKOVER_ACTION_FROM_TAG = {
    WorkoverActionTag.WELL: WorkoverAction.WELL,
    WorkoverActionTag.PLUG: WorkoverAction.PLUG,
    WorkoverActionTag.CON: WorkoverAction.CON,
    WorkoverActionTag.PLUS_CON: WorkoverAction.PLUS_CON,
}
FLUID_PHASE_FROM_TAG = {
    FluidPhaseTag.OIL: FluidPhase.OIL,
    FluidPhaseTag.WATER: FluidPhase.WATER,
    FluidPhaseTag.GAS: FluidPhase.GAS,
}
WELL_TYPE_FROM_KIND = {
    WellKind.PRODUCER: WellType.PRODUCER,
    WellKind.INJECTOR: WellType.INJECTOR,
}


def get_well_status(tag: Integer) -> WellStatus:
    """
    Converts a compiled well-status tag back to `WellStatus`. Inverse of
    `bores.wells.runtime.compile.get_well_status_tag`.

    :param tag: `1` for `ACTIVE`, `0` for `PENDING`.
    :returns: The matching `WellStatus`.
    """
    return WellStatus.ACTIVE if tag else WellStatus.PENDING


def get_completion_status(tag: Integer) -> CompletionStatus:
    """
    Converts a compiled completion-status tag back to `CompletionStatus`.
    Inverse of `bores.wells.runtime.compile.get_completion_status_tag`.

    :param tag: `1` for `OPEN`, `0` for `SHUT`.
    :returns: The matching `CompletionStatus`.
    """
    return CompletionStatus.OPEN if tag else CompletionStatus.SHUT


def decompile_perforation(
    perforation: Perforation,
    perforations: CompiledPerforations,
    row: Integer,
    *,
    include_connection_factor: Boolean = True,
) -> Perforation:
    """
    Rebuilds one rich perforation from a single compiled connection row.

    `perforation` supplies every field the compiled layer doesn't carry, such as the depth range.
    The open/shut status, schedule status, skin, wellbore radius and saturation region are read
    from the compiled row, so the result shows any change made since the run began.

    With `include_connection_factor`, the connection's current well index is given as
    `connection_factor_override`, and the original `connection_factor_multiplier` is dropped
    since the index already includes it. That shows what a connection is flowing with now,
    including a `WPIMULT` applied during the run. Leave it off when the perforation stands for
    a whole completion spanning several cells, since one index cannot describe all of them.

    :param perforation: The source rich `Perforation`,
        matched via `CompiledPerforations.perforation_indices`.
    :param perforations: `CompiledPerforations` for the whole system.
    :param row: The compiled connection row to read current state from.
    :param include_connection_factor: Whether to show the row's current well index.
    :returns: `perforation`, evolved with the compiled row's current state.
    """
    saturation_region = perforations.saturation_regions[row]
    status = get_completion_status(perforations.completion_statuses[row])
    schedule_status = get_well_status(perforations.schedule_statuses[row])
    saturation_region = None if saturation_region == UNSET_INT else int(saturation_region)
    if include_connection_factor:
        return attrs.evolve(
            perforation,
            status=status,
            schedule_status=schedule_status,
            skin=perforations.skins[row],
            wellbore_radius=perforations.wellbore_radii[row],
            saturation_region=saturation_region,
            connection_factor_override=perforations.well_indices[row],
            connection_factor_multiplier=None,
        )
    return attrs.evolve(
        perforation,
        status=status,
        schedule_status=schedule_status,
        skin=perforations.skins[row],
        wellbore_radius=perforations.wellbore_radii[row],
        saturation_region=saturation_region,
    )


def decompile_perforations(
    wells: Wells, well_name: str, perforations: CompiledPerforations, well_row: Integer
) -> tuple[Perforation, ...]:
    """
    Rebuilds one well's per-connection rich perforations from its rows of
    `CompiledPerforations`.

    Returns one entry per compiled connection row for this well, not one
    per rich perforation - a rich perforation whose trajectory crosses
    several grid cells produces several consecutive rows here, each
    rebuilt from that row's own current state, including its current well index.
    Matched through `CompiledPerforations.perforation_indices`, not row
    position, since a well with any multi-cell perforation would
    otherwise misalign. Use `decompile_well_perforations` instead when
    rebuilding a standalone `Well`, which wants one entry per original
    completion, not one per grid cell.

    :param wells: The original rich `Wells` this system was compiled
        from. The compiled layer keeps no reference back to these, so
        this is required to get anything but positions and cell indices.
    :param well_name: This well's name, to look it up in `wells`.
    :param perforations: `CompiledPerforations` for the whole system.
    :param well_row: This well's row, positionally aligned with
        `CompiledWellSystem.names`.
    :returns: One rich `Perforation` per compiled connection row for
        this well, in `CompiledPerforations` row order.
    """
    row_start = perforations.well_offsets[well_row]
    row_end = perforations.well_offsets[well_row + 1]
    rich_perforations = wells[well_name].perforations
    ordinals = perforations.perforation_indices[row_start:row_end].tolist()
    return tuple(
        decompile_perforation(rich_perforations[ordinal], perforations, row)
        for row, ordinal in enumerate(ordinals, start=row_start)
    )


def decompile_well_perforations(
    wells: Wells, well_name: str, perforations: CompiledPerforations, well_row: Integer
) -> tuple[Perforation, ...]:
    """
    Rebuilds one well's rich perforations at completion granularity - one
    entry per original `Well.perforations` entry, not one per grid cell -
    for reconstructing a standalone `Well`.

    A completion whose trajectory or depth range crosses several grid
    cells produced several consecutive rows in `CompiledPerforations`;
    those rows can end up patched independently of each other (a
    per-connection `WELOPEN` naming specific cells within one wide
    completion). This collapses each such group back to one
    representative perforation using its first row, so it cannot show
    that kind of within-completion divergence, nor a changed well index,
    since one index cannot describe several cells. Use `decompile_perforations`
    when that level of detail matters. It gives one entry per connection, as
    `PerforationState` does.

    :param wells: The original rich `Wells` this system was compiled from.
    :param well_name: This well's name, to look it up in `wells`.
    :param perforations: `CompiledPerforations` for the whole system.
    :param well_row: This well's row.
    :returns: One rich `Perforation` per original completion, in the
        same order as the source `Well.perforations`.
    """
    row_start = perforations.well_offsets[well_row]
    row_end = perforations.well_offsets[well_row + 1]
    rich_perforations = wells[well_name].perforations
    ordinals = perforations.perforation_indices[row_start:row_end].tolist()

    rebuilt = []
    previous_ordinal = None
    for offset, ordinal in enumerate(ordinals):
        if ordinal == previous_ordinal:
            continue
        previous_ordinal = ordinal
        rebuilt.append(
            decompile_perforation(
                rich_perforations[ordinal],
                perforations,
                row_start + offset,
                include_connection_factor=False,
            )
        )
    return tuple(rebuilt)


def decompile_group_limit(
    group_limits: CompiledGroupLimits, row: Integer, unit_system: UnitSystem
) -> EconomicLimit:
    """
    Rebuilds one group's rich `EconomicLimit` from a single row of `CompiledGroupLimits`.

    :param group_limits: The compiled group limits.
    :param row: The row to rebuild.
    :param unit_system: Unit system to tag the rebuilt limit with.
    :returns: The rebuilt `EconomicLimit`.
    """
    return EconomicLimit(
        quantity=ECONOMIC_QUANTITY_FROM_TAG[group_limits.quantities[row]],
        min_value=none_if_nan(group_limits.min_values[row]),
        max_value=none_if_nan(group_limits.max_values[row]),
        workover_action=WORKOVER_ACTION_FROM_TAG[group_limits.workover_actions[row]],
        end_run=bool(group_limits.end_run_flags[row]),
        unit_system=unit_system,
    )


def decompile_group_control(
    group_controls: CompiledGroupControls, row: Integer, unit_system: UnitSystem
) -> GroupControl:
    """
    Rebuilds one rich `GroupControl` from a single row of `CompiledGroupControls`.

    :param group_controls: The compiled group controls.
    :param row: The row to rebuild.
    :param unit_system: Unit system to tag the rebuilt control with.
    :returns: The rebuilt `GroupControl`.
    """
    target_rate = none_if_nan(group_controls.target_rates[row])
    injected_phase_tag = group_controls.injected_phases[row]
    limits_start = group_controls.limits.group_offsets[row]
    limits_end = group_controls.limits.group_offsets[row + 1]
    limits = tuple(
        decompile_group_limit(group_controls.limits, limit_row, unit_system)
        for limit_row in range(limits_start, limits_end)
    )

    if group_controls.group_kinds[row] == GroupKind.INJECTOR:
        return GroupControl(
            mode=GROUP_INJECTOR_MODE_FROM_TAG[group_controls.control_modes[row]],
            target_rate=target_rate,
            injected_phase=(
                FLUID_PHASE_FROM_TAG[injected_phase_tag]
                if injected_phase_tag != UNSET_INT
                else None
            ),
            limits=limits,
            unit_system=unit_system,
        )
    return GroupControl(
        mode=GROUP_PRODUCER_MODE_FROM_TAG[group_controls.control_modes[row]],
        target_rate=target_rate,
        limits=limits,
        unit_system=unit_system,
    )


def decompile_group_controls(
    group_controls: CompiledGroupControls | None, unit_system: UnitSystem
) -> GroupControls | None:
    """
    Rebuilds a rich `GroupControls` from `CompiledGroupControls`.

    Rebuilds each group's control mode, target and economic limits, not its resolved
    membership - `CompiledGroupControls.member_well_indices` is a
    solve-time convenience (already-resolved well positions for
    allocation), not something a rich `GroupControl` itself carries. The
    group hierarchy (`WellGroups`) this was compiled against is the
    source of truth for membership, separately from this.

    :param group_controls: `CompiledGroupControls`, or `None` if no group
        has an explicit control.
    :param unit_system: Unit system to tag every rebuilt control with.
    :returns: `GroupControls` keyed by group name, or `None` if
        `group_controls` is `None`.
    """
    if group_controls is None:
        return None
    controls = GroupControls(controls={}, unit_system=unit_system)
    for row, name in enumerate(group_controls.names):
        controls.set(name, decompile_group_control(group_controls, row, unit_system))
    return controls


def decompile_limit(
    controls: CompiledWellControls, row: Integer, unit_system: UnitSystem
) -> Limit:
    """
    Rebuilds one rich `Limit` from a single row of `CompiledLimits`.

    :param controls: This well's `CompiledWellControls`, for `.limits`.
    :param row: The row to rebuild.
    :param unit_system: Unit system to tag the rebuilt limit with.
    :returns: The rebuilt `BHPLimit`, `THPLimit`, `RateLimit`, or `EconomicLimit`.
    :raises ValueError: If the row's `LimitKind` isn't recognized.
    """
    limits = controls.limits
    kind = limits.kinds[row]

    if kind == LimitKind.BHP:
        return BHPLimit(
            min_value=none_if_nan(limits.min_values[row]),
            max_value=none_if_nan(limits.max_values[row]),
            unit_system=unit_system,
        )
    if kind == LimitKind.THP:
        return THPLimit(
            min_value=none_if_nan(limits.min_values[row]),
            max_value=none_if_nan(limits.max_values[row]),
            unit_system=unit_system,
        )
    if kind == LimitKind.RATE:
        max_value = none_if_nan(limits.max_values[row])
        assert max_value is not None, "`LimitKind.RATE` `max_value` row cannot be None"
        return RateLimit(
            quantity=RATE_QUANTITY_FROM_TAG[limits.quantities[row]],
            max_value=max_value,
            unit_system=unit_system,
        )
    if kind == LimitKind.DRAWDOWN:
        max_value = none_if_nan(limits.max_values[row])
        assert max_value is not None, "`LimitKind.DRAWDOWN` `max_value` row cannot be None"
        return DrawdownLimit(
            quantity=RATE_QUANTITY_FROM_TAG[limits.quantities[row]],
            max_value=max_value,
            unit_system=unit_system,
        )
    if kind == LimitKind.ECONOMIC:
        return EconomicLimit(
            quantity=ECONOMIC_QUANTITY_FROM_TAG[limits.quantities[row]],
            min_value=none_if_nan(limits.min_values[row]),
            max_value=none_if_nan(limits.max_values[row]),
            workover_action=WORKOVER_ACTION_FROM_TAG[limits.workover_actions[row]],
            end_run=bool(limits.end_run_flags[row]),
            unit_system=unit_system,
        )
    raise ValueError(f"Unknown `LimitKind`: {kind!r}.")


def decompile_control(
    controls: CompiledWellControls,
    well_row: Integer,
    well_limits: tuple[Limit, ...],
    unit_system: UnitSystem,
) -> WellControl:
    """
    Rebuilds one well's rich `ProducerControl`/`InjectorControl` from its
    row in `CompiledWellControls`.

    Read from the compiled row rather than looked up from the well's
    original rich control, since the compiled row is the one that could
    have moved since compile time (e.g, from a group allocation share, a `WELTARG`
    event), and it should be what this reflects.

    :param controls: `CompiledWellControls` for the whole system.
    :param well_row: This well's row.
    :param well_limits: This well's already-rebuilt limits, in `CompiledLimits` row order.
    :param unit_system: Unit system to tag the rebuilt control with.
    :returns: The rebuilt `ProducerControl` or `InjectorControl`.
    """
    target_rate = none_if_nan(controls.target_rates[well_row])
    target_bhp = none_if_nan(controls.target_bhps[well_row])
    target_thp = none_if_nan(controls.target_thps[well_row])
    efficiency_factor = controls.efficiency_factors[well_row]
    guide_rate = none_if_nan(controls.guide_rates[well_row])
    vfp_table = controls.get_vfp_table_number(well_row=well_row)

    if controls.well_kinds[well_row] == INJECTOR_KIND:
        return InjectorControl(
            injected_phase=FLUID_PHASE_FROM_TAG[controls.injected_phases[well_row]],
            mode=INJECTOR_MODE_FROM_TAG[controls.control_modes[well_row]],
            target_rate=target_rate,
            target_bhp=target_bhp,
            target_thp=target_thp,
            limits=well_limits,
            efficiency_factor=efficiency_factor,
            guide_rate=guide_rate,
            vfp_table=vfp_table,
            unit_system=unit_system,
        )
    observed_oil, observed_water, observed_gas = (
        none_if_nan(rate) for rate in controls.observed_rates[well_row]
    )
    return ProducerControl(
        observed_oil_rate=observed_oil,
        observed_water_rate=observed_water,
        observed_gas_rate=observed_gas,
        mode=PRODUCER_MODE_FROM_TAG[controls.control_modes[well_row]],
        target_rate=target_rate,
        target_bhp=target_bhp,
        target_thp=target_thp,
        limits=well_limits,
        efficiency_factor=efficiency_factor,
        guide_rate=guide_rate,
        vfp_table=vfp_table,
        artificial_lift_quantity=controls.artificial_lift_quantities[well_row],
        unit_system=unit_system,
    )


def decompile_well_control(
    controls: CompiledWellControls, well_row: Integer, unit_system: UnitSystem
) -> WellControl:
    """
    Rebuilds one well's rich `WellControl`, own limits included, from its
    row in `CompiledWellControls`.

    Composes `decompile_limit` for every one of this well's rows in
    `controls.limits`, then `decompile_control` for the control target
    itself.

    :param controls: `CompiledWellControls` for the whole system.
    :param well_row: This well's row.
    :param unit_system: Unit system to tag the rebuilt control and limits with.
    :returns: The rebuilt `ProducerControl` or `InjectorControl`.
    """
    limits_start = controls.limits.well_offsets[well_row]
    limits_end = controls.limits.well_offsets[well_row + 1]
    well_limits = tuple(
        decompile_limit(controls, row, unit_system)
        for row in range(limits_start, limits_end)
        if not (
            controls.limits.kinds[row] in (LimitKind.BHP, LimitKind.THP, LimitKind.DRAWDOWN)
            and np.isnan(controls.limits.min_values[row])
            and np.isnan(controls.limits.max_values[row])
        )
    )
    return decompile_control(controls, well_row, well_limits, unit_system)


def has_decompilable_control(controls: CompiledWellControls, well_row: Integer) -> Boolean:
    """
    Checks whether a well has a control that a rich `WellControl` can describe.

    A well with no control yet has an `UNSET` mode, which compiles from a well with no entry in
    `WellControls`, so it decompiles to no entry. An injector that has not been given a phase to
    inject has none to describe either, since `InjectorControl` needs one.

    :param controls: `CompiledWellControls` for the whole system.
    :param well_row: The well's row.
    :returns: Whether the well's row holds a control.
    """
    if controls.well_kinds[well_row] == INJECTOR_KIND:
        return (
            controls.control_modes[well_row] != InjectorControlModeTag.UNSET
            and controls.injected_phases[well_row] != UNSET_INT
        )
    return controls.control_modes[well_row] != ProducerControlModeTag.UNSET


def decompile_well_controls(compiled_system: CompiledWellSystem) -> WellControls:
    """
    Rebuilds a rich `WellControls` from every well's row in a `CompiledWellSystem`.

    :param compiled_system: The compiled system to read from.
    :returns: `WellControls` keyed by well name, one entry per row in
        `compiled_system.names`.
    """
    controls = compiled_system.controls
    unit_system = compiled_system.unit_system
    result = {
        well_name: decompile_well_control(controls, well_row, unit_system)
        for well_row, well_name in enumerate(compiled_system.names)
        if has_decompilable_control(controls, well_row)
    }
    return WellControls(controls=result, unit_system=unit_system)


def decompile_well(wells: Wells, compiled_system: CompiledWellSystem, well_row: Integer) -> Well:
    """
    Rebuilds one rich `Well` from its row in a `CompiledWellSystem`.

    `surface_location`, `trajectory`, `preferred_phase`, `group`, and
    `pvt_region` are read straight from the matching original in `wells`,
    since the compiled layer carries no geometry or grouping data at all -
    there's nothing to rebuild them from. `well_type`, `reference_depth`,
    `schedule_status`, and `open_status` come from `compiled_system` directly, and
    `perforations` is rebuilt via `decompile_well_perforations`, so all
    five reflect any in-place patch made since compile time.

    :param wells: The original rich `Wells` this system was compiled from.
    :param compiled_system: The compiled system to read from.
    :param well_row: This well's row, positionally aligned with
        `compiled_system.names`.
    :returns: The rebuilt `Well`.
    """
    well_name = compiled_system.names[well_row]
    well = wells[well_name]
    perforations = decompile_well_perforations(
        wells,
        well_name=well_name,
        perforations=compiled_system.perforations,
        well_row=well_row,
    )
    return attrs.evolve(
        well,
        well_type=WELL_TYPE_FROM_KIND[compiled_system.well_kinds[well_row]],
        reference_depth=compiled_system.reference_depths[well_row],
        schedule_status=get_well_status(compiled_system.schedule_statuses[well_row]),
        open_status=get_well_open_status(tag=compiled_system.open_statuses[well_row]),
        perforations=perforations,
    )


def decompile_wells(wells: Wells, compiled_system: CompiledWellSystem) -> Wells:
    """
    Rebuilds every well in a `CompiledWellSystem` as rich `Wells`.

    :param wells: The original rich `Wells` this system was compiled from.
    :param compiled_system: The compiled system to read from.
    :returns: `Wells` keyed by name, one entry per row in
        `compiled_system.names`.
    """
    rebuilt = {
        well_name: decompile_well(wells, compiled_system, well_row)
        for well_row, well_name in enumerate(compiled_system.names)
    }
    return Wells(wells=rebuilt, unit_system=compiled_system.unit_system)


def decompile_well_system(
    well_system: WellSystem, compiled_system: CompiledWellSystem
) -> WellSystem:
    """
    Rebuilds a full rich `WellSystem` from a `CompiledWellSystem`.

    `wells`, `well_controls`, and `group_controls` are rebuilt entirely
    from `compiled_system`, so they reflect any in-place patch made to it
    since compile time. `tubing_performance`,
    `groups`, and `spec` are carried over from `well_system`
    unchanged.

    :param well_system: The original rich `WellSystem` `compiled_system`
        was compiled from.
    :param compiled_system: The compiled system to read `wells`,
        `well_controls`, and `group_controls` from.
    :returns: A new `WellSystem` reflecting `compiled_system`'s current state.
    """
    return attrs.evolve(
        well_system,
        wells=decompile_wells(well_system.wells, compiled_system),
        well_controls=decompile_well_controls(compiled_system),
        group_controls=decompile_group_controls(
            compiled_system.group_controls, compiled_system.unit_system
        ),
    )
