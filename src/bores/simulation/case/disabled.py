"""Leaving parts of a case out of a run: what `RunSpec.disabled` asks for, applied to the case."""

import typing

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.reservoir.boundary.compile import drop_boundaries
from bores.schedule.actions import RunSequence
from bores.schedule.base import Action, Schedule, ScheduleItem
from bores.types import Boolean, Integer
from bores.wells.base import CompletionStatus, WellStatus
from bores.wells.schedule import (
    ActivateWells,
    UpdateWellStatuses,
    get_matching_connection_rows,
)

if typing.TYPE_CHECKING:
    from bores.simulation.case.base import SimulationCase

__all__ = ["apply_disabled", "check_disabled", "describe_disabled"]


def check_disabled(*, case: "SimulationCase") -> list[str]:
    """
    Lists what `case.runspec.disabled` names that the case does not have.

    :param case: The case.
    :returns: One message per unknown name, each with the valid names. Empty if all are known.
    """
    wells = case.model.wells
    boundaries = case.model.boundary_conditions
    disabled = case.runspec.disabled
    problems = disabled.check_names(
        wells=wells.names if wells is not None else (),
        schedule=tuple(dict.fromkeys(item.name for item in case.schedule)),
        aquifers=boundaries.aquifer_names if boundaries is not None else (),
    )
    grid = case.model.reservoir.grid

    if (
        wells is not None
        and isinstance(disabled.connections, tuple)
        and grid.dimensions is not None
    ):
        plane = grid.dimensions.nx * grid.dimensions.ny
        for name, shut in disabled.connections:
            if not isinstance(shut, tuple) or name not in wells.names:
                continue
            rows = wells.perforations.connection_rows(well_row=wells.well_row(name=name))
            cells = wells.perforations.get_cell_index(row=np.arange(rows.start, rows.stop))
            valid = sorted({int(cell) // plane + 1 for cell in cells})
            problems.extend(
                f"Well {name!r} has no connection in layer {layer}. Its layers are {valid}."
                for layer in shut
                if layer not in valid
            )
    return problems


def describe_disabled(*, case: "SimulationCase") -> str:
    """
    Says in a line what the case's run leaves out.

    :param case: The case.
    :returns: The text, empty if nothing is disabled.
    """
    disabled = case.runspec.disabled
    parts = [
        f"{field.name}={getattr(disabled, field.name)!r}"
        for field in attrs.fields(type(disabled))
        if getattr(disabled, field.name) is not False
    ]
    return ", ".join(parts)


def rewrite_action(
    action: Action[typing.Any],
    rewrite: typing.Callable[[Action[typing.Any]], Action[typing.Any] | None],
) -> Action[typing.Any] | None:
    """
    Applies `rewrite` to an action, and to every action inside a `RunSequence`.

    :param action: The action.
    :param rewrite: Gives the action to put in its place, or `None` to drop it.
    :returns: The new action, or `None` if nothing is left of it.
    """
    if isinstance(action, RunSequence):
        inner = [rewritten for a in action.actions if (rewritten := rewrite_action(a, rewrite))]
        if len(inner) == len(action.actions) and all(
            new is old for new, old in zip(inner, action.actions, strict=True)
        ):
            return action
        return RunSequence(actions=inner) if inner else None
    return rewrite(action)


def keep_open_off(
    action: UpdateWellStatuses,
    *,
    layers: typing.Mapping[str, Boolean | tuple[int, ...]],
    nz: Integer,
) -> Action[typing.Any]:
    """
    Narrows a `WELOPEN`-style action so that it cannot open a disabled connection.

    :param action: The action.
    :param layers: For each well that has disabled connections, the layers or `True` for all.
    :param nz: The number of layers of the grid.
    :returns: The action, split so that it leaves the disabled layers shut.
    """
    targets_connections = bool(action.i or action.j or action.k1 or action.k2)
    if not targets_connections or not any(name in layers for name in action.well_names):
        return action

    statuses = (
        action.status
        if isinstance(action.status, tuple)
        else (action.status,) * len(action.well_names)
    )
    untouched: list[tuple[str, CompletionStatus]] = []
    pieces: list[Action[typing.Any]] = []
    for name, status in zip(action.well_names, statuses, strict=True):
        if name not in layers or status is not CompletionStatus.OPEN:
            untouched.append((name, status))
            continue

        shut = layers[name]
        first, last = (action.k1, action.k2) if action.k1 else (1, nz)
        if shut is True:
            continue

        segments: list[tuple[int, int]] = []
        start = None
        for layer in range(first, last + 1):
            if layer in shut:  # type: ignore[operator]
                if start is not None:
                    segments.append((start, layer - 1))
                    start = None
            elif start is None:
                start = layer

        if start is not None:
            segments.append((start, last))  # type: ignore[arg-type]
        pieces.extend(
            attrs.evolve(action, well_names=(name,), status=status, k1=a, k2=b)
            for a, b in segments
        )

    if untouched:
        pieces.insert(
            0,
            attrs.evolve(
                action,
                well_names=tuple(name for name, _ in untouched),
                status=tuple(status for _, status in untouched),
            ),
        )
    if not pieces:
        return RunSequence(actions=())
    return pieces[0] if len(pieces) == 1 else RunSequence(actions=pieces)


def apply_disabled(*, case: "SimulationCase") -> "SimulationCase":
    """
    Leaves out of the case what its run spec disables. The case's own arrays are not written: call
    it on a case whose wells are the run's own copy. Doing it twice changes nothing more.

    :param case: The case, with the run's own copy of the compiled wells.
    :returns: The case without the disabled parts, or `case` if nothing is disabled.
    :raises ValidationError: If the run spec names something the case does not have.
    """
    disabled = case.runspec.disabled
    if disabled.is_empty:
        return case

    problems = check_disabled(case=case)
    if problems:
        raise ValidationError("Cannot disable what the case does not have. " + " ".join(problems))

    model = case.model
    schedule = case.schedule
    wells = model.wells

    if wells is not None:
        if disabled.wells is True:
            off_names: tuple[str, ...] = tuple(wells.names)
        elif disabled.wells is False:
            off_names = ()
        else:
            off_names = typing.cast("tuple[str, ...]", disabled.wells)
        if off_names:
            rows = np.asarray(wells.well_row(name=list(off_names)), dtype=np.intp)
            wells.set_schedule_status(well_row=rows, status=WellStatus.PENDING)  # type: ignore[arg-type]

        layers: dict[str, Boolean | tuple[int, ...]] = {}
        if disabled.connections is True:
            layers = {name: True for name in wells.names}
        elif isinstance(disabled.connections, tuple):
            layers = dict(disabled.connections)

        grid = model.reservoir.grid
        for name, shut in layers.items():
            row = wells.well_row(name=name)
            if shut is True:
                rows_to_shut = list(wells.perforations.connection_rows(well_row=row))
            else:
                rows_to_shut = []
                for layer in shut:  # type: ignore[union-attr]
                    rows_to_shut.extend(
                        get_matching_connection_rows(
                            perforations=wells.perforations,
                            well_row=row,
                            i=0,
                            j=0,
                            k1=layer,
                            k2=layer,
                            grid=grid,
                            require_match=False,
                        ).tolist()
                    )

            if rows_to_shut:
                wells.perforations.set_completion_status(
                    row=rows_to_shut,  # type: ignore[arg-type]
                    status=CompletionStatus.SHUT,
                )

        nz = grid.dimensions.nz if grid.dimensions is not None else 1  # type: ignore[attr-defined]

        def keep_off(action: Action[typing.Any]) -> Action[typing.Any] | None:
            if isinstance(action, ActivateWells) and off_names:
                remaining = tuple(n for n in action.well_names if n not in off_names)
                if not remaining:
                    return None
                if len(remaining) == len(action.well_names):
                    return action
                return attrs.evolve(action, well_names=remaining)

            if isinstance(action, UpdateWellStatuses) and layers:
                narrowed = keep_open_off(action, layers=layers, nz=nz)
                return (
                    None
                    if isinstance(narrowed, RunSequence) and not narrowed.actions
                    else narrowed
                )
            return action

        if off_names or layers:
            schedule = _rewrite_schedule(schedule, keep_off)

    if disabled.schedule is True:
        schedule = type(schedule)(items=())
    elif isinstance(disabled.schedule, tuple):
        names = set(disabled.schedule)
        schedule = type(schedule)(items=[i for i in schedule if i.name not in names])

    boundaries = model.boundary_conditions
    if boundaries is not None and (
        disabled.aquifers is not False or disabled.boundaries is not False
    ):
        kinds = (
            ("aquifers", "constant_pressure", "constant_flux", "productivity_index")
            if disabled.boundaries is True
            else (disabled.boundaries or ())
        )
        if disabled.boundaries is True:
            boundaries = None
        else:
            boundaries = drop_boundaries(
                boundaries,
                aquifers=True if "aquifers" in kinds else disabled.aquifers,
                constant_pressure="constant_pressure" in kinds,
                constant_flux="constant_flux" in kinds,
                productivity_index="productivity_index" in kinds,
            )
        model = model._replace(boundary_conditions=boundaries)

    return attrs.evolve(case, model=model, schedule=schedule)


def _rewrite_schedule(
    schedule: Schedule[typing.Any],
    rewrite: typing.Callable[[Action[typing.Any]], Action[typing.Any] | None],
) -> Schedule[typing.Any]:
    """A schedule whose actions are rewritten, with the items left empty dropped."""
    items: list[ScheduleItem[typing.Any]] = []
    for item in schedule:
        action = rewrite_action(item.action, rewrite)
        if action is None:
            continue
        items.append(item if action is item.action else attrs.evolve(item, action=action))
    return type(schedule)(items=items)
