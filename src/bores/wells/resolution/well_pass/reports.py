"""What a pass tells the user about a well: its control, and the targets it did not reach."""

import logging
import math
import typing

import numpy as np

from bores.constants import c
from bores.errors import StopSimulation
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.resolution.controls import (
    INJECTOR_KIND,
)
from bores.wells.resolution.status import (
    DETAIL_VFP_TABLE,
    FIRST_FAILURE_CODE,
    MISSING_VFP_TABLE,
    NOTICE_RATE_TARGET_MISSED,
    NOTICE_TABLE_EXTRAPOLATED,
    NOTICE_THP_TARGET_MISSED,
    OUTSIDE_VFP_TABLE,
    RESOLVED,
    TOO_FEW_THPS,
    raise_well_failures,
)
from bores.wells.resolution.well_pass.plan import (
    WellPass,
)
from bores.wells.runtime.compile import (
    UNSET_INT,
    CompiledWellSystem,
    FluidPhaseTag,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.runtime.workspace import WellsWorkspace

__all__ = [
    "describe_well_control",
    "get_rate_target_value",
    "warn_if_rate_target_missed",
    "warn_if_thp_target_missed",
]

logger = logging.getLogger(__name__)

PRODUCER_RATE_MODE_PHASES: dict[Integer, PhaseValues] = {
    ProducerControlModeTag.OIL_RATE: PhaseValues(oil=1.0, water=0.0, gas=0.0),
    ProducerControlModeTag.WATER_RATE: PhaseValues(oil=0.0, water=1.0, gas=0.0),
    ProducerControlModeTag.GAS_RATE: PhaseValues(oil=0.0, water=0.0, gas=1.0),
    ProducerControlModeTag.LIQUID_RATE: PhaseValues(oil=1.0, water=1.0, gas=0.0),
    ProducerControlModeTag.RESERVOIR_VOLUME_RATE: PhaseValues(oil=1.0, water=1.0, gas=1.0),
    ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE: PhaseValues(oil=1.0, water=1.0, gas=1.0),
}
"""Which phases count toward a producer's rate target, by `ProducerControlModeTag`."""


def phase_mask(phase_tag: Integer) -> PhaseValues:
    """
    Builds a single-phase mask from a `FluidPhaseTag`.

    :param phase_tag: `FluidPhaseTag` value, e.g. an injector's `injected_phase`.
    :returns: `PhaseValues` with `1.0` for `phase_tag`'s phase, `0.0` for the other two.
    """
    return PhaseValues(
        oil=1.0 if phase_tag == FluidPhaseTag.OIL else 0.0,
        water=1.0 if phase_tag == FluidPhaseTag.WATER else 0.0,
        gas=1.0 if phase_tag == FluidPhaseTag.GAS else 0.0,
    )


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


def describe_well_failure(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
) -> typing.Callable[[Integer], str]:
    """
    Gives the function that starts the message of a well's failure: its name and the control it
    was resolved under.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace, whose group allocation is read.
    :returns: A function from a well's row to its text, ending in `": "`.
    """

    def describe(well_row: Integer) -> str:
        return (
            f"Well {compiled_system.names[well_row]!r}, "
            f"{describe_well_control(compiled_system=compiled_system, workspace=workspace, well_row=well_row)}: "
        )

    return describe


def raise_stop_simulation(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    rows: IntArray[OneDimension],
) -> None:
    """
    Raises if a well of a pass breached an economic limit that is flagged to end the run.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace the pass wrote.
    :param rows: The wells of the pass.
    :raises StopSimulation: Naming the first such well, in the order of `rows`.
    """
    shut = (workspace.statuses[rows] == RESOLVED) & (workspace.economic_shutins[rows] != 0)
    if not shut.any():
        return

    end_run_flags = compiled_system.controls.limits.end_run_flags
    for row in rows[shut]:
        if end_run_flags[workspace.active_limit_rows[row]]:
            raise StopSimulation(
                f"Well {compiled_system.names[row]!r} breached an economic limit "
                "flagged to end the run."
            )


def raise_failures(
    *,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: IntArray[OneDimension],
    describe: typing.Callable[[Integer], str],
) -> None:
    """
    Raises the first failure of a pass, naming the others, if any well failed.

    :param workspace: The wells workspace the pass wrote.
    :param wells_pass: The pass, whose VFP tables give the number a failure names.
    :param rows: The wells of the pass, in the order the first failure is chosen in.
    :param describe: Given a well's row, the text its message starts with.
    :raises BORESError: The exception of the first failure, of the class its code gives.
    """
    if not (workspace.statuses[rows] >= FIRST_FAILURE_CODE).any():
        return

    details = workspace.failure_details
    for row in rows:
        code = int(workspace.statuses[row])
        table = wells_pass.selection.vfp_tables[row]
        if code in (OUTSIDE_VFP_TABLE, TOO_FEW_THPS, MISSING_VFP_TABLE) and table is not None:
            details[row, DETAIL_VFP_TABLE] = table.table_number
    raise_well_failures(statuses=workspace.statuses, rows=rows, details=details, describe=describe)


def report_notices(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    rows: IntArray[OneDimension],
) -> None:
    """
    Tells the user what a pass found that is not a failure: a rate or tubing head pressure target a
    well did not reach, and a VFP table looked up outside its axes.

    :param compiled_system: The compiled well system.
    :param workspace: The wells workspace the pass wrote.
    :param wells_pass: The pass.
    :param rows: The wells of the pass.
    """
    controls = compiled_system.controls
    inputs = wells_pass.inputs
    names = compiled_system.names
    flagged = rows[workspace.notices[rows] != 0]
    for row in flagged:
        notices = int(workspace.notices[row])
        if notices & NOTICE_RATE_TARGET_MISSED:
            achieved_rate = get_rate_target_value(
                control_mode=inputs.control_modes[row],  # type: ignore[arg-type]
                is_injector=inputs.well_kinds[row] == INJECTOR_KIND,
                injected_phase=controls.injected_phases[row],  # type: ignore[arg-type]
                rates=PhaseValues(
                    oil=workspace.oil_rates[row],  # type: ignore[arg-type]
                    water=workspace.water_rates[row],  # type: ignore[arg-type]
                    gas=workspace.gas_rates[row],  # type: ignore[arg-type]
                ),
                surface_rates=PhaseValues(
                    oil=workspace.surface_oil_rates[row],  # type: ignore[arg-type]
                    water=workspace.surface_water_rates[row],  # type: ignore[arg-type]
                    gas=workspace.surface_gas_rates[row],  # type: ignore[arg-type]
                ),
                surface_rate_weights=controls.surface_rate_weights[row],  # type: ignore[arg-type]
            )
            if achieved_rate is not None:
                warn_if_rate_target_missed(
                    well_name=names[row],
                    target_rate=inputs.target_rates[row],  # type: ignore[arg-type]
                    achieved_rate=achieved_rate,
                )

        if notices & NOTICE_THP_TARGET_MISSED:
            warn_if_thp_target_missed(
                well_name=names[row],
                target_thp=inputs.target_thps[row],  # type: ignore[arg-type]
                achieved_thp=workspace.thps[row],  # type: ignore[arg-type]
            )

    in_pass = np.zeros(len(names), dtype=np.bool_)
    in_pass[rows] = True
    for row, table in wells_pass.selection.plan.warning_tables:
        if not in_pass[row] or workspace.statuses[row] != RESOLVED:
            continue

        thp = workspace.thps[row]
        if not math.isfinite(thp):
            continue

        lookup = table.get_lookup_variables(
            oil_rate=workspace.surface_oil_rates[row],
            water_rate=workspace.surface_water_rates[row],
            gas_rate=workspace.surface_gas_rates[row],
        )
        if table.warn_if_extrapolated(
            flow_rate=lookup.flow_rate,
            thp=thp,
            water_fraction=lookup.water_fraction,
            gas_fraction=lookup.gas_fraction,
            artificial_lift_quantity=controls.artificial_lift_quantities[row],
        ):
            workspace.notices[row] |= NOTICE_TABLE_EXTRAPOLATED
