"""Top-level well-control resolution. One well's row per call."""

import logging
import math
import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.pvt.data import get_stb_to_volume_factor
from bores.constants import c
from bores.errors import StopSimulation, ValidationError
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.compile import (
    STOPPED_WELL_TAG,
    UNSET_INT,
    CompiledWellSystem,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.resolution.limits import apply_limits
from bores.wells.resolution.solvers import (
    ALL_PHASES,
    PRODUCER_RATE_MODE_PHASES,
    get_column_scale,
    get_pressure_bracket,
    phase_mask,
    solve_bhp,
    solve_bhp_injector,
    solve_bhp_producer,
    solve_connection_pressures_and_rates,
    solve_rate_injector,
    solve_rate_producer,
    solve_stopped_well,
)
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.resolution.tubing import (
    WellTubing,
    attach_flowing_fluid,
    compute_tubing_head_pressure,
    resolve_well_tubing,
)
from bores.wells.workspace import (
    ConnectionRates,
    PerforationWorkspace,
    WellsWorkspace,
    build_perforation_workspace,
    get_connection_rates,
    sum_connection_rates,
)

__all__ = [
    "build_well_perforation_workspace",
    "describe_well_control",
    "get_rate_target_value",
    "record_shut_well",
    "report_tubing_head_pressure",
    "resolve_well_control",
    "warn_if_rate_target_missed",
    "warn_if_thp_target_missed",
]

logger = logging.getLogger(__name__)


def record_shut_well(
    *,
    compiled_system: CompiledWellSystem,
    well_row: Integer,
    workspace: WellsWorkspace,
) -> None:
    """
    Records a well that is shut, or has no open connection in effect, as flowing nothing.

    Every rate of the well, at reservoir and surface conditions, is zero. Its bottom-hole and
    tubing-head pressures are `NaN`, since a well that is not flowing from the reservoir has no
    flowing pressure. Its connections carry zero rate and no pressure, and no limit binds.

    :param compiled_system: The compiled well system.
    :param well_row: Which well, by row index into `compiled_system`.
    :param workspace: The system-wide `WellsWorkspace` to update in place.
    """
    workspace.bhps[well_row] = np.nan
    workspace.thps[well_row] = np.nan
    workspace.oil_rates[well_row] = 0.0
    workspace.water_rates[well_row] = 0.0
    workspace.gas_rates[well_row] = 0.0
    workspace.surface_oil_rates[well_row] = 0.0
    workspace.surface_water_rates[well_row] = 0.0
    workspace.surface_gas_rates[well_row] = 0.0
    workspace.active_limit_rows[well_row] = UNSET_INT
    workspace.economic_shutins[well_row] = 0
    perforations = compiled_system.perforations
    start, end = perforations.well_offsets[well_row], perforations.well_offsets[well_row + 1]
    workspace.connection_pressures[start:end] = np.nan
    workspace.connection_oil_rates[start:end] = 0.0
    workspace.connection_water_rates[start:end] = 0.0
    workspace.connection_gas_rates[start:end] = 0.0
    block_start = workspace.derivative_offsets[well_row]
    block_end = workspace.derivative_offsets[well_row + 1]
    workspace.dq_dx_connection[block_start:block_end] = 0.0
    workspace.dqs_dx_connection[block_start:block_end] = 0.0
    workspace.dq_dbhp_connection[start:end] = 0.0
    workspace.dqs_dbhp_connection[start:end] = 0.0
    workspace.dq_dx_well[start:end] = 0.0
    workspace.dqs_dx_well[start:end] = 0.0
    workspace.dq_dbhp_well[well_row] = 0.0
    workspace.dqs_dbhp_well[well_row] = 0.0
    workspace.dthp_dbhp[well_row] = np.nan
    workspace.dthp_dx[start:end] = np.nan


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


def build_well_perforation_workspace(
    *,
    compiled_system: CompiledWellSystem,
    well_row: Integer,
    active_open: IntArray[OneDimension],
    connection_fluids: ConnectionFluids,
    dtype: npt.DTypeLike = None,
) -> PerforationWorkspace:
    """
    Builds the `PerforationWorkspace` of one well from the rows of its flowing connections.

    :param compiled_system: The compiled well system.
    :param well_row: Which well, by row index into `compiled_system`.
    :param active_open: The well's flowing connection rows, as
        `compiled_system.get_flowing_connection_rows` gives them.
    :param connection_fluids: Reservoir conditions at those connections, in the same order.
    :param dtype: Array data type. `bores.precision.get_compute_dtype()` if not given.
    :returns: The well's perforation workspace.
    """
    perforations = compiled_system.perforations
    first = compiled_system.branch_offsets[well_row]
    last = compiled_system.branch_offsets[well_row + 1]
    branches = (
        None
        if first == last
        else BranchTree(
            branch_indices=perforations.branch_indices[active_open],  # type: ignore[arg-type]
            branch_numbers=compiled_system.branch_numbers[first:last],  # type: ignore[arg-type]
            branch_parents=compiled_system.branch_parents[first:last],  # type: ignore[arg-type]
            junction_measured_depths=compiled_system.junction_measured_depths[first:last],  # type: ignore[arg-type]
            junction_depths=compiled_system.junction_depths[first:last],  # type: ignore[arg-type]
        )
    )
    return build_perforation_workspace(
        surface_rate_weights=compiled_system.controls.surface_rate_weights[well_row],
        well_indices=typing.cast(
            "NumberArray[OneDimension]", perforations.well_indices[active_open]
        ),
        representative_depths=typing.cast(
            "NumberArray[OneDimension]", perforations.representative_depths[active_open]
        ),
        representative_measured_depths=typing.cast(
            "NumberArray[OneDimension]", perforations.representative_measured_depths[active_open]
        ),
        connection_fluids=connection_fluids,
        reference_measured_depth=compiled_system.reference_measured_depths[well_row],
        branches=branches,
        connection_conductivities=typing.cast(
            "NumberArray[OneDimension]",
            perforations.connection_conductivities[active_open],
        ),
        d_factor=compiled_system.d_factors[well_row],
        allows_crossflow=compiled_system.get_allows_crossflow(well_row=well_row),
        stb_to_volume_factor=get_stb_to_volume_factor(compiled_system.unit_system),
        dtype=dtype,
    )


def warn_if_thp_target_missed(*, well_name: str, target_thp: Number, achieved_thp: Number) -> None:
    """
    Logs a warning if a well under THP control did not reach its target.

    A well can miss its target when it asks for more than the reservoir can deliver, or when the
    tubing performance jumps with flow rate, as the flow pattern changes in some wellbore
    correlations. The tubing head pressure then skips over the target as the bottom-hole pressure
    changes, so no bottom-hole pressure gives it. The solve returns the nearest bottom-hole
    pressure it found.

    :param well_name: Name of the well, for the message.
    :param target_thp: The tubing head pressure the well was asked to reach.
    :param achieved_thp: The tubing head pressure at the bottom-hole pressure the solve returned.
    """
    if not (math.isfinite(achieved_thp) and target_thp > 0.0):
        return

    miss = abs(achieved_thp - target_thp) / target_thp
    if miss > c.WELL_THP_TARGET_WARNING_TOLERANCE:
        logger.warning(
            "Well %r did not reach its THP target of %.1f: the nearest bottom-hole pressure "
            "found gives %.1f (%.1f%% off). The target may be more than the reservoir can deliver, "
            "or the tubing performance may jump with flow rate at this operating point, so that "
            "no bottom-hole pressure gives it.",
            well_name,
            target_thp,
            achieved_thp,
            100.0 * miss,
        )


def get_rate_target_value(
    *,
    control_mode: Integer,
    is_injector: Boolean,
    injected_phase: Integer,
    rates: PhaseValues,
    surface_rates: PhaseValues,
    surface_rate_weights: NumberArray[OneDimension],
) -> Number | None:
    """
    Gives the quantity a well's rate control is matching, from the rates it resolved to.

    :param control_mode: The well's `ProducerControlModeTag` or `InjectorControlModeTag`.
    :param is_injector: Whether the well is an injector.
    :param injected_phase: `FluidPhaseTag` of the phase an injector injects.
    :param rates: The well's reservoir-condition phase rates.
    :param surface_rates: The well's surface-condition phase rates.
    :param surface_rate_weights: What a unit of each phase's surface rate counts toward a target.
    :returns: The rate the target is compared with, or `None` for a control that is not a rate.
    """
    if is_injector:
        if control_mode not in (
            InjectorControlModeTag.RATE,
            InjectorControlModeTag.RESERVOIR_VOLUME_RATE,
        ):
            return None
        phases = phase_mask(phase_tag=injected_phase)
        in_reservoir = control_mode == InjectorControlModeTag.RESERVOIR_VOLUME_RATE
    else:
        phases = PRODUCER_RATE_MODE_PHASES.get(control_mode)
        if phases is None:
            return None
        in_reservoir = control_mode == ProducerControlModeTag.RESERVOIR_VOLUME_RATE

    if in_reservoir:
        return phases.oil * rates.oil + phases.water * rates.water + phases.gas * rates.gas
    return (
        phases.oil * surface_rate_weights[0] * surface_rates.oil
        + phases.water * surface_rate_weights[1] * surface_rates.water
        + phases.gas * surface_rate_weights[2] * surface_rates.gas
    )


def warn_if_rate_target_missed(
    *, well_name: str, target_rate: Number, achieved_rate: Number
) -> None:
    """
    Logs a warning if a well under rate control did not reach its target.

    A well can miss its target when it asks for more than the reservoir can deliver at the
    lowest bottom-hole pressure it is searched down to, or when its rate jumps with the
    bottom-hole pressure, as a connection turns from taking fluid to giving it, so that no
    pressure gives the target. The solve returns the nearest bottom-hole pressure it found.
    A target of zero is never warned about: how near to nothing is near enough depends on how
    much the well flows, which the search judges, and a well held to no rate is shut in effect.

    :param well_name: Name of the well, for the message.
    :param target_rate: The rate the well was asked to reach.
    :param achieved_rate: The rate at the bottom-hole pressure the solve returned.
    """
    if not (math.isfinite(achieved_rate) and math.isfinite(target_rate)) or target_rate == 0.0:
        return

    miss = abs(achieved_rate - target_rate) / max(abs(target_rate), 1.0)
    if miss > c.WELL_RATE_TARGET_WARNING_TOLERANCE:
        logger.warning(
            "Well %r did not reach its rate target of %.1f: the nearest bottom-hole pressure "
            "found gives %.1f (%.1f%% off). The target may be more than the reservoir can deliver, "
            "or the rate may jump with the bottom-hole pressure at this operating point, so that "
            "no pressure gives it.",
            well_name,
            target_rate,
            achieved_rate,
            100.0 * miss,
        )


def report_tubing_head_pressure(
    *,
    tubing: WellTubing,
    reference_depth: Number,
    bhp: Number,
    rates: PhaseValues,
    surface_rates: PhaseValues,
    surface_sample: SurfaceSample | None,
    is_injector: Boolean,
    connection_rates: ConnectionRates,
    well_row: Integer,
    workspace: WellsWorkspace,
) -> None:
    """
    Records the tubing head pressure of a resolved well, for a well that has a tubing model to
    evaluate it with. Leaves it untouched for a well that has none.

    :param tubing: The well's tubing.
    :param reference_depth: The well's BHP and THP reporting datum.
    :param bhp: The well's resolved bottom-hole pressure.
    :param rates: The well's resolved reservoir-condition phase rates.
    :param surface_rates: The well's resolved surface-condition phase rates.
    :param surface_sample: Fluid properties at surface conditions, if the well has any.
    :param is_injector: Whether the well is an injector.
    :param connection_rates: The reservoir-condition phase rates at each flowing connection.
    :param well_row: The well's row in `workspace`.
    :param workspace: Receives the tubing head pressure in `thps`.
    """
    if not (
        tubing.vfp_table is not None
        or tubing.uses_tubing_fluid_table
        or (tubing.wellbore is not None and surface_sample is not None)
    ):
        return None

    total_rate = rates.oil + rates.water + rates.gas
    if (
        tubing.needs_surface_sample
        and total_rate == 0
        and surface_sample is not None
        and math.isnan(surface_sample.density)
    ):
        # With no flow, the fluid in the tubing is unknown unless the sample gives its density.
        workspace.thps[well_row] = math.nan
        return None
    try:
        workspace.thps[well_row] = compute_tubing_head_pressure(
            tubing=tubing,
            reference_depth=reference_depth,
            reference_pressure=bhp,
            rates=rates,
            surface_rates=surface_rates,
            surface_sample=surface_sample,
            is_injector=is_injector,
            connection_rates=connection_rates,
        )
    except ValidationError:
        # A tubing head pressure that is only reported, and cannot be found, is not a number
        workspace.thps[well_row] = math.nan
    return None


ZERO_RATE_PRODUCER_MODES = (
    ProducerControlModeTag.OIL_RATE,
    ProducerControlModeTag.WATER_RATE,
    ProducerControlModeTag.GAS_RATE,
    ProducerControlModeTag.LIQUID_RATE,
    ProducerControlModeTag.RESERVOIR_VOLUME_RATE,
    ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE,
)
"""The producer control modes that hold a well to a rate, so that a target of zero stops it."""


def is_held_to_zero_rate(
    *, is_injector: Boolean, control_mode: Integer, target_rate: Number
) -> Boolean:
    """
    Whether a well's control asks it for no rate at all, and so holds it to no flow in total.

    A producer asked for zero oil, water, gas, liquid or reservoir volume is resolved as a stopped
    well, whichever phase the target names: nothing leaves or enters the well
    in total, and its connections only exchange fluid through the wellbore. Held to zero of one
    phase only, a well with crossflow can meet its target at many pressures, such as with gas
    alone flowing, and take fluid from nowhere. A history-matched well whose measured rates are
    all zero has a target of zero, so it is held to nothing too.

    :param is_injector: Whether the well is an injector. An injector held to zero rate is a
        rate solve like any other.
    :param control_mode: The control mode tag in effect, after a group allocation took its place.
    :param target_rate: The rate target in effect, after a group allocation took its place.
    :returns: `True` for a producer under a rate control whose target is zero.
    """
    return (
        not is_injector and control_mode in ZERO_RATE_PRODUCER_MODES and bool(target_rate == 0.0)
    )


def is_stopped_well(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> Boolean:
    """
    Whether a well is resolved as a stopped well: held to no flow in total whatever it was asked
    for, which is a stopped well, or a well whose control, or the control its group allocated it,
    asks for a rate of zero.

    :param compiled_system: The compiled well system.
    :param workspace: The workspace the well is resolved into, which holds the group's allocation.
    :param well_row: The well's row in `compiled_system`.
    :returns: `True` for a stopped well.
    """
    controls = compiled_system.controls
    is_injector = bool(controls.well_kinds[well_row] == WellKind.INJECTOR)
    control_mode = controls.control_modes[well_row]
    target_rate = controls.target_rates[well_row]
    group_mode = workspace.group_control_modes[well_row]
    if group_mode != UNSET_INT and control_mode == (
        InjectorControlModeTag.GROUP if is_injector else ProducerControlModeTag.GROUP
    ):
        control_mode = group_mode
        target_rate = workspace.group_target_rates[well_row]

    return bool(
        compiled_system.open_statuses[well_row] == STOPPED_WELL_TAG
        or is_held_to_zero_rate(
            is_injector=is_injector, control_mode=control_mode, target_rate=target_rate
        )
    )


def resolve_well_control(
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
    Resolves one well's control and writes the result into `resolution`'s row at `well_row`.

    A `PENDING` well (`compiled_system.schedule_statuses[well_row] == 0`)
    or an `UNSET`-mode well is left untouched (still `NaN`/`UNSET_INT`/`0`
    from `compile_well_resolution`) as there's nothing to resolve.

    An active well that is shut (`compiled_system.open_statuses[well_row] == 0`), or has no
    open connection in effect, flows nothing, and `record_shut_well` writes that. On every call,
    the connections of an active well that are not flowing, whether shut or yet to come into
    effect, are given zero rate and no pressure, so nothing from an earlier call lingers on them.

    :param compiled_system: The compiled well system.
    :param well_row: Which well, by row index into `compiled_system`.
    :param tubing_performance: What relates this well's BHP to its THP: a `WellBoreModel`,
        a `VFPTables` collection (the well's control selects its table by number), or `None`.
        THP control, a `THPLimit`, and THP reporting require one, regardless of
        `spec.connection_pressure_mode`. A `WellBoreModel` distributes pressure across
        connections; a well without one follows `spec.connection_pressure_mode`.
    :param connection_fluids: Reservoir conditions at this well's flowing connections, in the
        order of `compiled_system.get_flowing_connection_rows(well_row=well_row)`. Empty for a
        well that is shut or has no open connection in effect.
    :param workspace: The system-wide `WellsWorkspace` to update in place.
    :param spec: Solver tunables.
    :param surface_sample: Required to compute THP with a `WellBoreModel` that has no
        `tubing_fluid_table`, or to resolve a `THP`-mode control or check a `THPLimit` with one.
        A VFP table, or a `WellBoreModel` with `tubing_fluid_table`, doesn't need it. Omit if none of
        those apply to this well.
    :raises ValidationError: If `control_modes[well_row]` isn't a
        recognized tag for this well's `well_kinds[well_row]`, if this
        well is under THP control or has a `THPLimit`/THP reporting
        requested and it has neither a `WellBoreModel` nor a VFP table, or if it has no
        `WellBoreModel` and `spec.connection_pressure_mode` is `HYDRAULIC`
        while this well still needs connection-pressure distribution.
    """
    if compiled_system.schedule_statuses[well_row] == 0:
        return

    controls = compiled_system.controls
    tubing = resolve_well_tubing(
        tubing_performance=tubing_performance,
        compiled_system=compiled_system,
        well_row=well_row,
    )
    control_mode = controls.control_modes[well_row]
    target_rate = controls.target_rates[well_row]
    well_kind = controls.well_kinds[well_row]
    is_injector = well_kind == WellKind.INJECTOR
    group_mode = workspace.group_control_modes[well_row]
    if group_mode != UNSET_INT and control_mode == (
        InjectorControlModeTag.GROUP if is_injector else ProducerControlModeTag.GROUP
    ):
        control_mode = group_mode
        target_rate = workspace.group_target_rates[well_row]

    reference_depth = compiled_system.reference_depths[well_row]
    perforations = compiled_system.perforations
    perforation_start, perforation_end = (
        perforations.well_offsets[well_row],
        perforations.well_offsets[well_row + 1],
    )
    active_open = compiled_system.get_flowing_connection_rows(well_row=well_row)
    if len(active_open) != len(connection_fluids.pressures):
        raise ValidationError(
            f"`resolve_well_control`: `well_row` {well_row} has {len(active_open)} "
            f"flowing connections but was given {len(connection_fluids.pressures)} "
            "connections in `connection_fluids`. These must match 1:1."
        )
    if len(active_open) == 0:
        if control_mode != (
            InjectorControlModeTag.UNSET if is_injector else ProducerControlModeTag.UNSET
        ):
            record_shut_well(
                compiled_system=compiled_system, well_row=well_row, workspace=workspace
            )
        return

    is_open = np.zeros(perforation_end - perforation_start, dtype=np.bool_)
    is_open[active_open - perforation_start] = True
    not_open = np.flatnonzero(~is_open) + perforation_start
    workspace.connection_pressures[not_open] = np.nan
    workspace.connection_oil_rates[not_open] = 0.0
    workspace.connection_water_rates[not_open] = 0.0
    workspace.connection_gas_rates[not_open] = 0.0

    perforation_workspace = build_well_perforation_workspace(
        compiled_system=compiled_system,
        well_row=well_row,
        active_open=active_open,
        connection_fluids=connection_fluids,
    )

    is_stopped = is_stopped_well(
        compiled_system=compiled_system, workspace=workspace, well_row=well_row
    )
    if is_stopped:
        injected_phase = controls.injected_phases[well_row]
        relevant_phases = phase_mask(injected_phase) if is_injector else ALL_PHASES
        tubing = attach_flowing_fluid(
            tubing=tubing,
            workspace=perforation_workspace,
            relevant_phases=relevant_phases,
        )
        bhp, connection_pressures, rates, surface_rates = solve_stopped_well(
            is_injector=is_injector,
            injected_phase=injected_phase,
            tubing=tubing,
            reference_depth=reference_depth,
            workspace=perforation_workspace,
            spec=spec,
        )
    elif is_injector:
        if control_mode == InjectorControlModeTag.UNSET:
            return
        injected_phase = controls.injected_phases[well_row]
        relevant_phases = phase_mask(injected_phase)
        tubing = attach_flowing_fluid(
            tubing=tubing,
            workspace=perforation_workspace,
            relevant_phases=relevant_phases,
        )
        if control_mode in (
            InjectorControlModeTag.RATE,
            InjectorControlModeTag.RESERVOIR_VOLUME_RATE,
        ):
            bhp, connection_pressures, rates, surface_rates = solve_rate_injector(
                control_mode=control_mode,
                target_rate=target_rate,
                injected_phase=injected_phase,
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                spec=spec,
            )
        elif control_mode == InjectorControlModeTag.BHP:
            bhp, connection_pressures, rates, surface_rates = solve_bhp_injector(
                target_bhp=controls.target_bhps[well_row],
                injected_phase=injected_phase,
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                spec=spec,
            )
        elif control_mode == InjectorControlModeTag.THP:
            if surface_sample is None and tubing.needs_surface_sample:
                raise ValidationError("A THP-mode injector requires `surface_sample`.")
            if not tubing.can_evaluate_thp:
                raise ValidationError(
                    "A THP-mode injector requires a `WellBoreModel` or VFP table, "
                    "regardless of `spec.connection_pressure_mode`."
                )
            min_pressure, max_pressure = get_pressure_bracket(
                workspace=perforation_workspace,
                reference_depth=reference_depth,
                column_scale=get_column_scale(tubing=tubing, spec=spec),
                is_injector=True,
                spec=spec,
            )
            bhp, _, _ = solve_bhp(
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                relevant_phases=relevant_phases,
                is_injector=True,
                target=controls.target_thps[well_row],
                min_pressure=min_pressure,
                max_pressure=max_pressure,
                spec=spec,
                metric="thp",
                surface_sample=surface_sample,
            )
            connection_pressures, rates, surface_rates = solve_connection_pressures_and_rates(
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                reference_pressure=bhp,
                relevant_phases=relevant_phases,
                is_injector=True,
                spec=spec,
            )
        elif control_mode == InjectorControlModeTag.GROUP:
            raise ValidationError(
                f"Well row {well_row} is under `GRUP` control. Resolve group "
                "allocation (wells.resolution.groups.allocation) into a concrete "
                "rate/BHP target before calling `resolve_well_control`."
            )
        else:
            raise ValidationError(f"Unknown InjectorControlModeTag: {control_mode!r}.")
    else:
        if control_mode == ProducerControlModeTag.UNSET:
            return

        relevant_phases = ALL_PHASES
        tubing = attach_flowing_fluid(
            tubing=tubing,
            workspace=perforation_workspace,
            relevant_phases=relevant_phases,
        )
        if control_mode in (
            ProducerControlModeTag.OIL_RATE,
            ProducerControlModeTag.WATER_RATE,
            ProducerControlModeTag.GAS_RATE,
            ProducerControlModeTag.LIQUID_RATE,
            ProducerControlModeTag.RESERVOIR_VOLUME_RATE,
            ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE,
        ):
            bhp, connection_pressures, rates, surface_rates = solve_rate_producer(
                control_mode=control_mode,
                target_rate=target_rate,
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                spec=spec,
            )
        elif control_mode == ProducerControlModeTag.BHP:
            bhp, connection_pressures, rates, surface_rates = solve_bhp_producer(
                target_bhp=controls.target_bhps[well_row],
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                spec=spec,
            )
        elif control_mode == ProducerControlModeTag.THP:
            if surface_sample is None and tubing.needs_surface_sample:
                raise ValidationError("A THP-mode producer requires `surface_sample`.")
            if not tubing.can_evaluate_thp:
                raise ValidationError(
                    "A THP-mode producer requires a `WellBoreModel` or VFP table, "
                    "regardless of `spec.connection_pressure_mode`."
                )
            min_pressure, max_pressure = get_pressure_bracket(
                workspace=perforation_workspace,
                reference_depth=reference_depth,
                column_scale=get_column_scale(tubing=tubing, spec=spec),
                is_injector=False,
                spec=spec,
            )
            bhp, _, _ = solve_bhp(
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                relevant_phases=relevant_phases,
                is_injector=False,
                target=controls.target_thps[well_row],
                min_pressure=min_pressure,
                max_pressure=max_pressure,
                spec=spec,
                metric="thp",
                surface_sample=surface_sample,
            )
            connection_pressures, rates, surface_rates = solve_connection_pressures_and_rates(
                tubing=tubing,
                reference_depth=reference_depth,
                workspace=perforation_workspace,
                reference_pressure=bhp,
                relevant_phases=relevant_phases,
                is_injector=False,
                spec=spec,
            )
        elif control_mode == ProducerControlModeTag.GROUP:
            raise ValidationError(
                f"Well row {well_row} is under `GRUP` control. Resolve group "
                "allocation (wells.resolution.groups.allocation) into a concrete "
                "rate/BHP target before calling `resolve_well_control`."
            )
        else:
            raise ValidationError(f"Unknown `ProducerControlModeTag`: {control_mode!r}.")

    limits = controls.limits
    if is_stopped:
        active_limit_row = UNSET_INT
        economic_shutin = False
    else:
        limits_start, limits_end = (
            limits.well_offsets[well_row],
            limits.well_offsets[well_row + 1],
        )
        min_pressure, max_pressure = get_pressure_bracket(
            workspace=perforation_workspace,
            reference_depth=reference_depth,
            column_scale=get_column_scale(tubing=tubing, spec=spec),
            is_injector=is_injector,
            spec=spec,
        )
        (
            bhp,
            connection_pressures,
            rates,
            surface_rates,
            active_limit_row,
            economic_shutin,
        ) = apply_limits(
            limits=limits,
            limits_start=limits_start,
            limits_end=limits_end,
            tubing=tubing,
            reference_depth=reference_depth,
            workspace=perforation_workspace,
            relevant_phases=relevant_phases,
            is_injector=is_injector,
            bhp=bhp,
            connection_pressures=connection_pressures,
            rates=rates,
            surface_rates=surface_rates,
            min_pressure=min_pressure,
            max_pressure=max_pressure,
            spec=spec,
            surface_sample=surface_sample,
        )

    reported_rates, reported_surface_rates = rates, surface_rates
    if is_injector and not economic_shutin and perforation_workspace.allows_crossflow:
        if (
            (perforation_workspace.connection_oil_rates < 0.0).any()
            or (perforation_workspace.connection_water_rates < 0.0).any()
            or (perforation_workspace.connection_gas_rates < 0.0).any()
        ):
            reported_rates, reported_surface_rates = sum_connection_rates(
                workspace=perforation_workspace, is_injector=True
            )

    workspace.bhps[well_row] = bhp
    workspace.oil_rates[well_row] = reported_rates.oil
    workspace.water_rates[well_row] = reported_rates.water
    workspace.gas_rates[well_row] = reported_rates.gas
    workspace.surface_oil_rates[well_row] = reported_surface_rates.oil
    workspace.surface_water_rates[well_row] = reported_surface_rates.water
    workspace.surface_gas_rates[well_row] = reported_surface_rates.gas
    workspace.active_limit_rows[well_row] = active_limit_row
    if spec.enforce_economic_limits:
        workspace.economic_shutins[well_row] = 1 if economic_shutin else 0
    workspace.connection_pressures[active_open] = connection_pressures
    if economic_shutin:
        workspace.connection_oil_rates[active_open] = 0.0
        workspace.connection_water_rates[active_open] = 0.0
        workspace.connection_gas_rates[active_open] = 0.0
    else:
        # workspace's own per-connection scratch arrays hold whatever the
        # last solve call for this well wrote into them which is the governing
        # one, whether that was the nominal resolution or `apply_limits`'
        # own recompute at a limit-adjusted BHP, since every such call
        # reuses (overwrites) the same buffers. Safe to read here only
        # because nothing else touches this workspace after this point.
        workspace.connection_oil_rates[active_open] = perforation_workspace.connection_oil_rates
        workspace.connection_water_rates[active_open] = (
            perforation_workspace.connection_water_rates
        )
        workspace.connection_gas_rates[active_open] = perforation_workspace.connection_gas_rates

    if economic_shutin and limits.end_run_flags[active_limit_row]:
        raise StopSimulation(
            f"Well {compiled_system.names[well_row]!r} breached an economic limit "
            "flagged to end the run."
        )

    report_tubing_head_pressure(
        tubing=tubing,
        reference_depth=reference_depth,
        bhp=bhp,
        rates=rates,
        surface_rates=surface_rates,
        surface_sample=surface_sample,
        is_injector=is_injector,
        connection_rates=ConnectionRates(
            oil=np.zeros_like(perforation_workspace.connection_oil_rates),
            water=np.zeros_like(perforation_workspace.connection_water_rates),
            gas=np.zeros_like(perforation_workspace.connection_gas_rates),
        )
        if economic_shutin
        else get_connection_rates(workspace=perforation_workspace),
        well_row=well_row,
        workspace=workspace,
    )
    if not (is_stopped or economic_shutin) and active_limit_row == UNSET_INT:
        achieved_rate = get_rate_target_value(
            control_mode=control_mode,
            is_injector=is_injector,
            injected_phase=controls.injected_phases[well_row],
            rates=reported_rates,
            surface_rates=reported_surface_rates,
            surface_rate_weights=controls.surface_rate_weights[well_row],
        )
        if achieved_rate is not None:
            warn_if_rate_target_missed(
                well_name=compiled_system.names[well_row],
                target_rate=target_rate,
                achieved_rate=achieved_rate,
            )

    if (
        control_mode in (ProducerControlModeTag.THP, InjectorControlModeTag.THP)
        and not economic_shutin
        and active_limit_row == UNSET_INT
    ):
        warn_if_thp_target_missed(
            well_name=compiled_system.names[well_row],
            target_thp=controls.target_thps[well_row],
            achieved_thp=workspace.thps[well_row],
        )
    return None
