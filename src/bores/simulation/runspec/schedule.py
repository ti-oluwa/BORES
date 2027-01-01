"""Changing the solver settings part-way through a run, as a scheduled action."""

import typing

import attrs

from bores.deck.file import DeckFile
from bores.schedule.base import Action, ModelT, ScheduleContext, ScheduleItem
from bores.schedule.changes import is_logging_changes, log_change, time_label
from bores.schedule.events import TimeEvent
from bores.simulation.runspec.deck import get_default_step_limits, read_tuning_settings
from bores.simulation.runspec.options.newton import NewtonOptions, StepLimitOptions
from bores.simulation.runspec.options.wells import WellSolveOptions
from bores.timestep.deck import get_tuning_at_start, get_tuning_occurrences
from bores.types import Boolean

if typing.TYPE_CHECKING:
    from bores.solvers.assembly.wells import WellTerms

__all__ = [
    "SOLVER_CHANGES_KEY",
    "RetuneSolver",
    "apply_solver_changes",
    "apply_well_solve_changes",
    "load_solver_schedule",
]

SOLVER_CHANGES_KEY = "solver_changes"
"""
The key of `ScheduleContext.extra` that holds the run's pending solver changes for `RetuneSolver`
to add to: a dict with the pending `newton_options` and `step_limit_options` settings.
"""


@attrs.frozen(kw_only=True, slots=True)
class RetuneSolver(Action[ModelT]):
    """
    Changes some Newton and step limit settings from the step after it is applied, the schedule's
    form of a `TUNING` that appears after the start of the run.

    The options are frozen and held by the run, so this only queues the settings in
    `ScheduleContext.extra` under `SOLVER_CHANGES_KEY`; the run swaps them in at the next step
    boundary (see `apply_solver_changes`). The model is returned unchanged.
    """

    edits_model: typing.ClassVar[Boolean] = False
    """The options are not part of the model, which this returns unchanged."""

    newton_options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """New `NewtonOptions` settings by field name."""

    step_limit_options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """New `StepLimitOptions` settings by field name."""

    well_solve_options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """New `WellSolveOptions` settings by field name."""

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Queues the settings for the run.

        :param model: The model being scheduled against. Returned as it is.
        :param context: The current moment's context, holding the pending changes in `extra`.
        :returns: `model`, unchanged.
        """
        pending = context.extra.get(SOLVER_CHANGES_KEY)
        if not isinstance(pending, dict):
            return model
        pending.setdefault("newton_options", {}).update(self.newton_options)
        pending.setdefault("step_limit_options", {}).update(self.step_limit_options)
        if self.well_solve_options:
            pending.setdefault("well_solve_options", {}).update(self.well_solve_options)
        if is_logging_changes():
            settings = {
                **self.newton_options,
                **self.step_limit_options,
                **self.well_solve_options,
            }
            log_change(
                subject="Solver",
                change="; ".join(
                    f"{name.replace('_', ' ')} -> {value:g}" for name, value in settings.items()
                ),
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model


def apply_well_solve_changes(
    *, pending: dict[str, dict[str, typing.Any]], terms: "WellTerms | None"
) -> None:
    """
    Takes the queued well solve settings out of the queue and puts them in force for the wells.

    :param pending: The queue of `RetuneSolver`.
    :param terms: The well terms of the run, `None` without wells.
    """
    changes = pending.pop("well_solve_options", None)
    if changes and terms is not None:
        current = terms.plan_cache.get("retuned_options", terms.options)
        terms.plan_cache["retuned_options"] = attrs.evolve(current, **changes)


def apply_solver_changes(
    *,
    pending: dict[str, dict[str, typing.Any]],
    options: NewtonOptions,
    step_limits: StepLimitOptions,
) -> tuple[NewtonOptions, StepLimitOptions]:
    """
    Swaps the queued settings into the options and empties the queue.

    :param pending: The queue, with the `newton_options` and `step_limit_options` settings.
    :param options: The current `NewtonOptions`.
    :param step_limits: The current `StepLimitOptions`.
    :returns: The new options and the new step limits (the same objects for an empty queue).
    """
    if not pending:
        return options, step_limits
    if pending.get("newton_options"):
        options = attrs.evolve(options, **pending["newton_options"])
    if pending.get("step_limit_options"):
        step_limits = attrs.evolve(step_limits, **pending["step_limit_options"])
    pending.clear()
    return options, step_limits


def load_solver_schedule(deck_file: DeckFile) -> tuple[ScheduleItem[typing.Any], ...]:
    """
    Returns the solver changes of every `TUNING` that appears after the start of the run.

    Each becomes one item that applies `RetuneSolver` at the time the `TUNING` takes effect, with
    the settings that differ from those in force before it. An item the `TUNING` sets back to
    its default returns to the option's default, and an invalid value raises as it does at the
    start (see `read_tuning_settings`).

    :param deck_file: The deck to read.
    :returns: The items, in the order the `TUNING` records appear.
    :raises ValidationError: If a `TUNING` iteration limit is invalid.
    """
    from bores.wells.deck import read_well_iteration_limits

    unit_system = deck_file.unit_system
    newton_defaults = {field.name: field.default for field in attrs.fields(NewtonOptions)}
    limit_defaults = attrs.asdict(get_default_step_limits(unit_system))
    newton_now, limits_now = read_tuning_settings(
        get_tuning_at_start(deck_file), unit_system=unit_system
    )
    well_defaults = WellSolveOptions()
    wells_now = read_well_iteration_limits(get_tuning_at_start(deck_file))
    items: list[ScheduleItem[typing.Any]] = []
    for occurrence in get_tuning_occurrences(deck_file):
        time = occurrence.get("schedule_time", 0.0)
        if time == 0:
            continue
        groups = {
            group: dict(values) for group, values in occurrence.items() if isinstance(values, dict)
        }
        newton_next, limits_next = read_tuning_settings(groups, unit_system=unit_system)
        newton_changes = {
            name: newton_next.get(name, newton_defaults[name])
            for name in newton_now.keys() | newton_next.keys()
            if newton_next.get(name, newton_defaults[name])
            != newton_now.get(name, newton_defaults[name])
        }
        limit_changes = {
            name: limits_next.get(name, limit_defaults[name])
            for name in limits_now.keys() | limits_next.keys()
            if limits_next.get(name, limit_defaults[name])
            != limits_now.get(name, limit_defaults[name])
        }
        wells_next = read_well_iteration_limits(groups)
        well_changes = {
            name: wells_next.get(name, getattr(well_defaults, name))
            for name in wells_now.keys() | wells_next.keys()
            if wells_next.get(name, getattr(well_defaults, name))
            != wells_now.get(name, getattr(well_defaults, name))
        }
        newton_now, limits_now, wells_now = newton_next, limits_next, wells_next
        if not newton_changes and not limit_changes and not well_changes:
            continue
        items.append(
            ScheduleItem(
                event=TimeEvent(at=float(time)),
                action=RetuneSolver(
                    newton_options=newton_changes,
                    step_limit_options=limit_changes,
                    well_solve_options=well_changes,
                ),
                name=f"solver tuning at {float(time):g}",
            )
        )
    return tuple(items)
