"""What a pass tells the user about a well: its control, and the targets it did not reach."""

import logging
import math

from bores.constants import c
from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
)
from bores.wells.compile import (
    UNSET_INT,
    CompiledWellSystem,
    FluidPhaseTag,
    InjectorControlModeTag,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.workspace import WellsWorkspace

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
