"""
Reservoir changes a schedule makes: the `MULTREGT` multipliers between regions, from the date a
record of the `SCHEDULE` section is written at.
"""

import logging
import typing

import attrs

from bores.deck.file import DeckFile
from bores.reservoir.regions import Regions
from bores.reservoir.transmissibility.region_multipliers import (
    RegionMultipliers,
    build_region_multipliers,
)
from bores.schedule.base import Action, ScheduleContext, ScheduleItem
from bores.schedule.events import TimeEvent
from bores.types import UnitSystem
from bores.units import TIME_UNIT_PER_UNIT_SYSTEM, get_conversion_factors, get_darcy_flow_constant

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel

__all__ = ["SetRegionMultipliers", "load_region_multiplier_schedule"]

logger = logging.getLogger(__name__)


@attrs.frozen(kw_only=True, slots=True)
class SetRegionMultipliers(Action["CompiledBlackOilModel"]):
    """
    Puts a new set of `MULTREGT` multipliers in effect: the transmissibilities of the reservoir are
    worked out again with them, and the connections of the solver's workspace take the new values
    in place. A deck's `MULTREGT` record in the `SCHEDULE` section loads as one of these.

    A connection that has no transmissibility from the start of the run can only be opened by it
    if the run was built with this action in its schedule, which keeps the connections of zero
    transmissibility between active cells.
    """

    tables: tuple[RegionMultipliers, ...]
    """The multipliers in effect from the moment the action fires, one table per region array."""

    carried_by_checkpoint: typing.ClassVar[bool] = True
    """A restart applies the last such action dated up to the checkpoint: it holds no topology."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Changes the multipliers of the model's reservoir and of the run's connections.

        :param model: The model to change.
        :param context: The current moment's context, whose `extra["solver_workspace"]` is the
            solver workspace of the run, if it has one.
        :returns: `model`.
        """
        from bores.solvers.assembly.topology import update_connection_transmissibilities

        reservoir = model.reservoir
        if reservoir.regions is None:
            return model

        reservoir.regions = attrs.evolve(
            reservoir.regions, transmissibility_multipliers=self.tables
        )
        reservoir.invalidate_transmissibilities()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Set the region multipliers, %d table(s), at %g %s.",
                len(self.tables),
                context.time,
                TIME_UNIT_PER_UNIT_SYSTEM[context.unit_system],
            )
        workspace = context.extra.get("solver_workspace")
        if workspace is None:
            return model

        update_connection_transmissibilities(
            connections=workspace.topology.connections,  # type: ignore[attr-defined]
            grid=reservoir.grid,
            transmissibilities=reservoir.transmissibilities,
            darcy_constant=get_darcy_flow_constant(reservoir.unit_system),
        )
        # What the multigrid aggregates were made from
        if workspace.linear_cache is not None:  # type: ignore[attr-defined]
            workspace.linear_cache.pop("strengths", None)  # type: ignore[attr-defined]
        return model


def load_region_multiplier_schedule(
    deck_file: DeckFile, *, regions: Regions | None, unit_system: UnitSystem | None = None
) -> tuple[ScheduleItem["CompiledBlackOilModel"], ...]:
    """
    Builds the changes of the `MULTREGT` multipliers that the `SCHEDULE` section makes after the
    start of the run, one action for each time a record is written at.

    The records at or before the start are in the reservoir's own regions, so they are not here.

    :param deck_file: The deck.
    :param regions: The reservoir's regions, whose region arrays name the cells of each region.
    :param unit_system: The unit system the schedule runs in. The deck's own if not given.
    :returns: The items in time order, none if no record is written after the start.
    """
    records = deck_file.get_shared("MULTREGT")
    if not records or regions is None:
        return ()

    times = sorted({record["schedule_time"] for record in records if record["schedule_time"] > 0})
    if not times:
        return ()

    target = unit_system if unit_system is not None else deck_file.unit_system
    time_factor = get_conversion_factors(deck_file.unit_system, target)["time"]
    arrays = {name: getattr(regions, name) for name in ("multnum", "fluxnum", "opernum")}
    return tuple(
        ScheduleItem(
            event=TimeEvent(at=time * time_factor),
            action=SetRegionMultipliers(
                tables=build_region_multipliers(deck_file, regions=arrays, at=time, warn=False)
                or ()
            ),
            name=f"multregt@{time}",
        )
        for time in times
    )
