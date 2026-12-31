"""
Reservoir changes a schedule makes: the `MULTREGT` multipliers between regions, and the `SOURCE`
sources and sinks of the cells, from the date a record of the `SCHEDULE` section is written at.
"""

import logging
import typing

import attrs

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.reservoir.regions import Regions
from bores.reservoir.transmissibility.region_multipliers import (
    PAIR_SHIFT,
    RegionMultipliers,
    build_region_multipliers,
)
from bores.schedule.base import Action, ScheduleContext, ScheduleItem
from bores.schedule.changes import (
    MAX_NAMES_LISTED,
    is_logging_changes,
    log_change,
    time_label,
)
from bores.schedule.events import TimeEvent
from bores.types import Integer, Number, UnitSystem
from bores.units import get_conversion_factors, get_darcy_flow_constant

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel

__all__ = [
    "SOURCE_COMPONENTS",
    "SetCellSources",
    "SetRegionMultipliers",
    "load_region_multiplier_schedule",
    "load_source_schedule",
]

logger = logging.getLogger(__name__)

SOURCE_COMPONENTS: dict[str, Integer] = {"OIL": 0, "WATER": 1, "GAS": 2}
"""The column of each component a `SOURCE` record names, in the order of the phases of the model."""


def read_multipliers(tables: typing.Iterable[RegionMultipliers]) -> dict[str, Number]:
    """
    :param tables: The multipliers in effect.
    :returns: Each multiplier by what it applies to, such as `"MULTNUM regions 2-3"` or
        `"MULTNUM region 4"` for the connections within one.
    """
    values: dict[str, Number] = {}
    for table in tables:
        array = table.array.upper()
        for key, value in zip(table.pair_keys.tolist(), table.pair_values.tolist(), strict=True):
            low, high = key >> PAIR_SHIFT, key & ((1 << PAIR_SHIFT) - 1)
            values[f"{array} regions {low}-{high}"] = value
        for key, value in zip(table.same_keys.tolist(), table.same_values.tolist(), strict=True):
            values[f"{array} region {key}"] = value
    return values


def log_multiplier_changes(
    *,
    before: typing.Iterable[RegionMultipliers],
    after: typing.Iterable[RegionMultipliers],
    context: ScheduleContext,
) -> None:
    """
    Logs the transmissibility multipliers that are not what they were, a multiplier that was not
    set counting as 1.

    :param before: The multipliers in effect before.
    :param after: The multipliers in effect now.
    :param context: The moment the action fired, for the time.
    """
    old = read_multipliers(before)
    new = read_multipliers(after)
    changes = [
        f"{name} transmissibility x{old.get(name, 1.0):g} -> x{new.get(name, 1.0):g}"
        for name in {**old, **new}
        if old.get(name, 1.0) != new.get(name, 1.0)
    ]
    if not changes:
        return

    shown = "; ".join(changes[:MAX_NAMES_LISTED])
    more = f"; ... ({len(changes)} changed in all)" if len(changes) > MAX_NAMES_LISTED else ""
    log_change(
        subject="Region multipliers:",
        change=shown + more,
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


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

        before = (
            tuple(reservoir.regions.transmissibility_multipliers or ())
            if is_logging_changes()
            else None
        )
        reservoir.regions = attrs.evolve(
            reservoir.regions, transmissibility_multipliers=self.tables
        )
        reservoir.invalidate_transmissibilities()
        if before is not None:
            log_multiplier_changes(before=before, after=self.tables, context=context)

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


@attrs.frozen(kw_only=True, slots=True)
class SetCellSources(Action["CompiledBlackOilModel"]):
    """
    Puts a new set of sources and sinks of the cells in effect: what the solver's workspace holds is
    replaced by them, so a source the action does not name is off from the moment it fires. A
    deck's `SOURCE` records load as one of these for each date they are written at, holding every
    source in effect from that date.

    A source puts a component, at surface conditions, into a cell at the mass rate it is given: the
    equation of the cell's component gains it, and the Jacobian is unchanged, as it does not
    depend on the unknowns.
    """

    cells: tuple[int, ...]
    """The flat index of the cell of each source."""

    components: tuple[int, ...]
    """The column of the component of each source, as in `SOURCE_COMPONENTS`."""

    rates: tuple[float, ...]
    """The mass rate of each source in the model's units (pounds a day in FIELD units and
    kilograms a day in METRIC), positive into the cell and negative out of it."""

    carried_by_checkpoint: typing.ClassVar[bool] = True
    """A restart applies the last such action dated up to the checkpoint: it holds every source."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Writes the sources into the solver workspace of the run.

        :param model: The model, which is not changed.
        :param context: The current moment's context, whose `extra["solver_workspace"]` is the
            solver workspace of the run, if it has one.
        :returns: `model`.
        :raises ValidationError: If the run's workspace was built without room for sources.
        """
        workspace = context.extra.get("solver_workspace")
        if workspace is None:
            return model

        terms = workspace.source_terms  # type: ignore[attr-defined]
        if terms is None:
            raise ValidationError(
                "The solver workspace has no room for the sources of the deck. Build it from the "
                "case, whose schedule holds them."
            )

        terms[:] = 0.0
        cell_to_row = workspace.topology.active.cell_to_row  # type: ignore[attr-defined]
        component_row = workspace.phase_system.component_row  # type: ignore[attr-defined]
        scales = workspace.static.inverse_reference_densities  # type: ignore[attr-defined]
        for cell, component, rate in zip(self.cells, self.components, self.rates, strict=True):
            row = cell_to_row[cell]
            equation = component_row[component]
            if row < 0 or equation < 0:
                logger.warning(
                    "A source in cell %d is left out: its cell has no row, or the model has no "
                    "such component.",
                    cell,
                )
                continue

            terms[row, equation] += scales[equation] * rate

        if is_logging_changes():
            names = {column: name.lower() for name, column in SOURCE_COMPONENTS.items()}
            listed = "; ".join(
                f"{rate:g} of {names[component]} in cell {cell}"
                for cell, component, rate in list(
                    zip(self.cells, self.components, self.rates, strict=True)
                )[:MAX_NAMES_LISTED]
            )
            more = (
                f"; ... ({len(self.cells)} in all)" if len(self.cells) > MAX_NAMES_LISTED else ""
            )
            log_change(
                subject="Sources:",
                change=(listed + more) if self.cells else "none in effect",
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model


def load_source_schedule(
    deck_file: DeckFile, *, grid: Grid, unit_system: UnitSystem | None = None
) -> tuple[ScheduleItem["CompiledBlackOilModel"], ...]:
    """
    Builds the changes of the sources and sinks of the cells that the `SCHEDULE` section makes: one
    action for each date a `SOURCE` record is written at, holding every source in effect then.
    A record states the source of its cell and component again, so it replaces an earlier one.

    :param deck_file: The deck.
    :param grid: The grid, which gives the cell of each source.
    :param unit_system: The unit system the schedule runs in. The deck's own if not given.
    :returns: The items in time order, none if the deck has no `SOURCE`.
    :raises ValidationError: If a record names a component other than oil, water and gas, or a
        cell outside the grid.
    """
    records = deck_file.get_shared("SOURCE")
    if not records:
        return ()

    target = unit_system if unit_system is not None else deck_file.unit_system
    factor = get_conversion_factors(deck_file.unit_system, target)["mass"]
    time_factor = get_conversion_factors(deck_file.unit_system, target)["time"]
    dimensions = grid.dimensions
    assert dimensions is not None
    in_effect: dict[tuple[int, int], float] = {}
    items: list[ScheduleItem[CompiledBlackOilModel]] = []
    times = sorted({record["schedule_time"] for record in records})
    for time in times:
        for record in records:
            if record["schedule_time"] != time:
                continue

            component = SOURCE_COMPONENTS.get(record["component"])
            if component is None:
                raise ValidationError(
                    f"`SOURCE` names the component {record['component']!r}, but only oil, water "
                    "and gas are components of this model."
                )

            i, j, k = record["i"] - 1, record["j"] - 1, record["k"] - 1
            if not (0 <= i < dimensions.nx and 0 <= j < dimensions.ny and 0 <= k < dimensions.nz):
                raise ValidationError(
                    f"`SOURCE` names the cell ({record['i']}, {record['j']}, {record['k']}), "
                    "which is outside the grid."
                )

            in_effect[int(grid.flat_index(i, j, k)), int(component)] = (
                float(record["rate"]) * factor
            )  # type: ignore[arg-type]

        items.append(
            ScheduleItem(
                event=TimeEvent(at=time * time_factor),
                action=SetCellSources(
                    cells=tuple(cell for cell, _ in in_effect),
                    components=tuple(component for _, component in in_effect),
                    rates=tuple(in_effect.values()),
                ),
                name=f"source@{time}",
            )
        )
    return tuple(items)
