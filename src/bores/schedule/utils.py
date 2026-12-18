"""Convenience factories for `ScheduleItem`s/`Schedule`s."""

from bores.schedule.base import Action, Event, ModelT, Schedule, ScheduleItem
from bores.schedule.events import AllOf, AnyOf, TimeEvent
from bores.types import Number

__all__ = ["all_of", "any_of", "at", "item", "schedule"]


def at(*, time: Number, action: Action[ModelT], name: str | None = None) -> ScheduleItem[ModelT]:
    """
    Builds a `ScheduleItem` that runs `action` once, at `time`.

    :param time: Elapsed time to fire at.
    :param action: The action to run.
    :param name: Optional label for the item.
    :returns: A `ScheduleItem` pairing a `TimeEvent` with `action`.
    """
    return ScheduleItem(
        event=TimeEvent(at=time), action=action, name=name or f"at({time!r}, {action!r})"
    )


def item(
    *,
    event: Event[ModelT],
    action: Action[ModelT],
    name: str | None = None,
    max_firings: Number | None = None,
    min_interval: Number = 0.0,
) -> ScheduleItem[ModelT]:
    """
    Builds a `ScheduleItem` from an event and an action.

    :param event: Fires (or not) to decide whether `action` runs.
    :param action: Runs when `event` fires.
    :param name: Optional label for the item.
    :param max_firings: The most times `action` may run. By default once if `event` holds
        across checks (a threshold, for example), otherwise unlimited. Use `math.inf` for
        no limit.
    :param min_interval: The least elapsed time allowed between two runs of `action`.
    :returns: The `ScheduleItem`.
    """
    return ScheduleItem(
        event=event,
        action=action,
        name=name or f"item({event!r}, {action!r})",
        max_firings=max_firings,
        min_interval=min_interval,
    )


def schedule(*rules: ScheduleItem[ModelT]) -> Schedule[ModelT]:
    """
    Builds a `Schedule` from a set of items.

    :param rules: Every item for the schedule, in firing-check order.
    :returns: The `Schedule`.
    """
    return Schedule(items=tuple(rules))


def all_of(*events: Event[ModelT]) -> AllOf[ModelT]:
    """
    Builds an `AllOf` from a set of events.

    :param events: Every event that must fire.
    :returns: The `AllOf`.
    """
    return AllOf(events=tuple(events))


def any_of(*events: Event[ModelT]) -> AnyOf[ModelT]:
    """
    Builds an `AnyOf` from a set of events.

    :param events: Every event checked; any one firing is enough.
    :returns: The `AnyOf`.
    """
    return AnyOf(events=tuple(events))
