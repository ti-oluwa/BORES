"""Event-driven scheduling: `Event`/`Action` protocols, `ScheduleItem`, `Schedule`."""

import collections
import datetime
import logging
import math
import typing
from uuid import uuid4

import attrs
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.errors import ActionError, EventError, StopSimulation, ValidationError
from bores.logs import log_event
from bores.schedule.changes import is_logging_changes, reset_trigger, set_trigger
from bores.serde.base import Serializable
from bores.timestep.targets import PeriodicTarget, SupportsTimeTargets, TimeTargets
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, UnitSystem
from bores.updates import update
from bores.validation import ValidationReport, validator

__all__ = [
    "PASSTHROUGH_EXCEPTIONS",
    "Action",
    "Event",
    "Firings",
    "ModelT",
    "Schedule",
    "ScheduleContext",
    "ScheduleItem",
    "is_carried_by_checkpoint",
]

ModelT = typing.TypeVar("ModelT")
ModelTcon = typing.TypeVar("ModelTcon", contravariant=True)

PASSTHROUGH_EXCEPTIONS: tuple[type[BaseException], ...] = (StopSimulation,)
"""Exceptions `Schedule.apply` re-raises as they are, never wrapping them in `EventError`/`ActionError`."""

logger = logging.getLogger(__name__)


@attrs.define(kw_only=True, slots=True)
class Firings(Serializable):
    """
    How often, and when last, each limited `ScheduleItem` has fired. Create one per run, pass it
    to every `Schedule.advance` call, and save it with the run so a restart picks up the counts.
    """

    counts: dict[str, int] = attrs.field(factory=dict)
    """How many times each limited item, by name, has fired."""

    last_times: dict[str, Number] = attrs.field(factory=dict)
    """The elapsed time each limited item, by name, last fired at."""

    applied: int = 0
    """
    How many times an item that may edit the model has fired, limited or not. A change of it
    says the model may have been edited.
    """

    uncarried: dict[str, str] = attrs.field(factory=dict)
    """
    The items, by name, that fired an action a checkpoint does not carry
    (`Action.carried_by_checkpoint`), with the type of the action.
    """

    def count(self, name: str, /) -> int:
        """
        Counts how many times an item has fired.

        :param name: The item's name.
        :returns: How many times the item has fired.
        """
        return self.counts.get(name, 0)

    def last_time(self, name: str, /) -> Number | None:
        """
        Returns the elapsed time an item last fired at.

        :param name: The item's name.
        :returns: The elapsed time the item last fired at, or `None` if it never has.
        """
        return self.last_times.get(name)

    def record(self, *, name: str, time: Number) -> None:
        """
        Notes that an item has fired.

        :param name: The item's name.
        :param time: The elapsed time it fired at.
        """
        self.counts[name] = self.count(name) + 1
        self.last_times[name] = time


@attrs.frozen(kw_only=True, slots=True)
class ScheduleContext:
    """Context passed to every `Event`/`Action` call alongside the model."""

    time: Number
    """Elapsed time the schedule is being advanced to, in `unit_system`."""

    previous_time: Number | None = None
    """
    Elapsed time the schedule was last advanced to. `None` on the first advance
    of a run, so an event at the very start (time zero) can still fire.
    """

    time_step: Integer | None = None
    """The current time-step index, if the caller is tracking one."""

    previous_time_step: Integer | None = None
    """The time-step index the schedule was last advanced at."""

    step_size: Number | None = None
    """The current time-step's size, in `unit_system`, if the caller is tracking one."""

    start_date: datetime.datetime | None = None
    """The simulation's start date, if the caller is tracking one."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system for `time`, `previous_time`, and any value an event reads."""

    extra: typing.Mapping[str, object] = attrs.field(factory=dict)
    """Additional domain-specific context."""

    firings: Firings | None = None
    """
    Counts how often limited items have fired. Required whenever the schedule has an item
    with a `max_firings` or `min_interval` limit.
    """


@typing.runtime_checkable
class Event(typing.Protocol[ModelTcon]):
    """A trigger. Any callable matching this signature satisfies it."""

    def __call__(self, model: ModelTcon, context: ScheduleContext) -> Boolean:
        """
        Evaluates whether the paired action should fire.

        :param model: The model being scheduled against.
        :param context: The current moment's context.
        :returns: Whether the paired action should fire.
        """
        ...


def is_carried_by_checkpoint(action: object) -> bool:
    """
    Whether what an action edits is in a `RunCheckpoint`.

    :param action: The action.
    :returns: `carried_by_checkpoint` of the action, which for one that does not say is `True` when
        it edits nothing (`edits_model` is `False`) and `False` otherwise.
    """
    default = not getattr(action, "edits_model", True)
    return bool(getattr(action, "carried_by_checkpoint", default))


@typing.runtime_checkable
class Action(typing.Protocol[ModelT]):
    """
    A model change. Any callable matching this signature satisfies it.

    An action that reads the model and never changes it can say so with an `edits_model`
    attribute of `False`, so that the run does not treat its firing as an edit. An action
    without the attribute is taken to edit the model.

    An action that edits something a `RunCheckpoint` does not hold (it carries the compiled
    wells and boundaries, the timer and the summary report) leaves `carried_by_checkpoint`
    unset. A run restarted from a checkpoint made after such an action fired warns, since the
    edit is not in the restarted model. Set it to `True` only for an action whose every edit is
    in what the checkpoint carries.
    """

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Applies this action to `model`.

        :param model: The model to change.
        :param context: The current moment's context.
        :returns: The changed model.
        """
        ...


@attrs.frozen(kw_only=True, slots=True, repr=False, hash=True, unsafe_hash=True)
class ScheduleItem(typing.Generic[ModelT]):
    """
    One `(Event, Action)` pairing: `action` runs whenever `event` occurs.

    An event that holds across many checks, such as a rate threshold, would run its action at
    every check while it holds. `max_firings` and `min_interval` keep that from repeating a
    change that should happen once, like multiplying a connection factor.

    For an event that holds across checks, these give the three behaviours a threshold
    usually needs:

    - Act once, the first time it holds: the default.
    - Act again at most every `min_interval` while it keeps holding: set `min_interval`
      together with `max_firings=math.inf`, or with a count.
    - Act at every check while it holds: `max_firings=math.inf`, `min_interval=0`.

    An item does not become eligible again when the condition stops holding and then holds
    again. The count and the spacing are what limit it, not the condition's history.
    """

    event: Event[ModelT] = attrs.field(hash=False)
    """Decides whether and when `action` runs."""

    action: Action[ModelT] = attrs.field(hash=False)
    """Changes the model when `event` fires."""

    name: str = attrs.field(factory=lambda: uuid4().hex, validator=attrs.validators.min_len(1))
    """Optional label. If not provided, a random UUID is generated."""

    max_firings: Number | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.ge(1))
    )
    """
    The most times `action` may run over a run. Leave it `None` for the default: once if
    `event` holds across checks (a threshold, for example), otherwise unlimited. Give
    `math.inf` to let such an event run its action at every check.
    """

    min_interval: Number = attrs.field(default=0.0, validator=attrs.validators.ge(0))
    """The least elapsed time allowed between two runs of `action`."""

    interval_tolerance: Number = attrs.field(
        factory=lambda: c.SCHEDULE_INTERVAL_TOLERANCE, validator=attrs.validators.ge(0)
    )
    """
    Relative slack, in units of the interval, when checking that `min_interval` has passed. Loaded
    from the constants when the item is made.
    """

    def __attrs_post_init__(self) -> None:
        if self.max_firings is None:
            held = getattr(self.event, "level_triggered", False)
            object.__setattr__(self, "max_firings", 1 if held else math.inf)

    @property
    def is_limited(self) -> Boolean:
        """Checks whether this item's runs are capped or spaced out, so `Firings` must track it."""
        return self.max_firings != math.inf or self.min_interval > 0

    def may_fire(self, *, firings: Firings, time: Number) -> Boolean:
        """
        Checks whether this item still has runs left and enough time has passed to fire.

        :param firings: The run's record of past firings.
        :param time: The elapsed time being advanced to.
        :returns: Whether this item still has runs left and enough time has passed since its last.
        """
        if firings.count(self.name) >= typing.cast(Number, self.max_firings):
            return False

        last_time = firings.last_time(self.name)
        if last_time is None:
            return True
        # Times that are meant to be a whole interval apart differ by that much only to within
        # rounding, and landing a hair short must not cost a whole step.
        tolerance = self.interval_tolerance * max(1.0, abs(self.min_interval))
        return (time - last_time) >= self.min_interval - tolerance

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, when={self.event!r}, do={self.action!r})"


@attrs.frozen(kw_only=True, slots=True)
class TimeEventIndex:
    """
    Finds the items whose `TimeEvent` is due, without asking each one.

    A `TimeEvent` fires once, when time crosses its `at`, so most checks of a long schedule
    find none due. The index holds the `at` of every unlimited item with a plain `TimeEvent`
    in sorted order, and finds those a step crosses with two bisections. Every other item has
    to be asked at every check.
    """

    times: NumberArray[OneDimension]
    """The `at` of each indexed item, ascending."""

    positions: NumberArray[OneDimension]
    """Where in `Schedule.items` each of `times` sits."""

    always_checked: tuple[Integer, ...]
    """Where in `Schedule.items` the items that have to be asked at every check sit."""

    @classmethod
    def build(cls, *, items: typing.Sequence[ScheduleItem[typing.Any]]) -> Self:
        """
        Indexes the items whose check can be answered from the time alone.

        :param items: Every item of a schedule, in order.
        :returns: The index over them.
        """
        from bores.schedule.events import TimeEvent

        indexed: list[tuple[Number, Integer]] = []
        always_checked: list[Integer] = []
        for position, item in enumerate(items):
            if type(item.event) is TimeEvent and not item.is_limited:
                indexed.append((item.event.at, position))
            else:
                always_checked.append(position)
        indexed.sort()
        return cls(
            times=np.array([at for at, _ in indexed], dtype=np.float64),  # type: ignore[arg-type]
            positions=np.array([position for _, position in indexed], dtype=np.int64),  # type: ignore[arg-type]
            always_checked=tuple(always_checked),
        )

    def candidates(self, *, time: Number, previous_time: Number | None) -> list[Integer]:
        """
        Lists, in order, the items that have to be asked at this check.

        :param time: Elapsed time being advanced to.
        :param previous_time: Elapsed time last advanced to, or `None` on the first advance.
        :returns: Positions in `Schedule.items` of every item that may fire: those not indexed
            and the indexed ones whose time was crossed.
        """
        if time != time:
            return list(self.always_checked)

        first = (
            0
            if previous_time is None
            else int(np.searchsorted(self.times, previous_time, side="right"))
        )
        last = int(np.searchsorted(self.times, time, side="right"))
        if last <= first:
            return list(self.always_checked)
        return sorted([*self.always_checked, *self.positions[first:last].tolist()])


@attrs.frozen(slots=True)
class Schedule(typing.Generic[ModelT]):
    """
    Every item for a run. Advances a model by applying whichever items fire.

    An item's name is how it is looked up, removed and replaced. Names need not be unique,
    since the same action may be scheduled twice on purpose. `get` and `[]` need a unique
    name, `-` removes every item with a matching name, and `|` replaces them. An item that
    limits how often it fires must have a name no other limited item shares.
    """

    items: tuple[ScheduleItem[ModelT], ...] = attrs.field(converter=tuple, factory=tuple)
    """The `(Event, Action)` pairings to apply, in order."""

    _items_by_name: dict[str, tuple[ScheduleItem[ModelT], ...]] = attrs.field(
        init=False, hash=False, repr=False
    )

    _time_index: TimeEventIndex = attrs.field(init=False, hash=False, repr=False, eq=False)
    """Tells `apply` which items to ask, so a check where nothing is due costs almost nothing."""

    def __attrs_post_init__(self) -> None:
        object.__setattr__(self, "_time_index", TimeEventIndex.build(items=self.items))
        by_name: dict[str, list[ScheduleItem[ModelT]]] = {}
        for item in self.items:
            by_name.setdefault(item.name, []).append(item)

        object.__setattr__(
            self, "_items_by_name", {name: tuple(items) for name, items in by_name.items()}
        )
        limited = [item.name for item in self.items if item.is_limited]
        repeated = sorted(
            name for name, count in collections.Counter(limited).items() if count > 1
        )
        if repeated:
            raise ValidationError(
                f"Items that limit how often they fire must have distinct names, but {repeated} "
                "each appear more than once. Give each its own `name`."
            )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the schedule. Every check it needs currently runs when it is built.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """

    def apply(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Applies every item whose event fires, in `items` order.

        Items whose events fire at the same time run one after another in `items` order, and
        each sees the changes the earlier ones made. That order is the only ordering rule, so
        put the item that must run first before the one that depends on it.

        :param model: The model to advance.
        :param context: The current moment's context.
        :returns: The model after every firing item's action has run.
        :raises EventError: If an item's event raises anything other than
            a `PASSTHROUGH_EXCEPTIONS` member.
        :raises ActionError: If an item's action raises anything other
            than a `PASSTHROUGH_EXCEPTIONS` member.
        :raises ValidationError: If an item limits how often it fires and the context
            has no `firings`.
        """
        firings = context.firings
        items = self.items
        fired = 0
        for position in self._time_index.candidates(
            time=context.time, previous_time=context.previous_time
        ):
            item = items[position]
            limited = item.is_limited
            if limited:
                if firings is None:
                    raise ValidationError(
                        f"Schedule item {item.name!r} limits how often it fires, so the context "
                        "must carry `firings` to count them. Create one `Firings()` per run and "
                        "pass it to every `advance` call."
                    )
                if not item.may_fire(firings=firings, time=context.time):
                    continue

            try:
                occurred = item.event(model, context)
            except PASSTHROUGH_EXCEPTIONS:
                raise
            except Exception as exc:
                raise EventError(f"Event failed for schedule item {item.name!r}.") from exc

            if not occurred:
                continue

            token = set_trigger(item.name) if is_logging_changes() else None
            try:
                model = item.action(model, context)
            except PASSTHROUGH_EXCEPTIONS:
                raise
            except Exception as exc:
                raise ActionError(f"Action failed for schedule item {item.name!r}.") from exc
            finally:
                if token is not None:
                    reset_trigger(token)

            fired += 1
            log_event(
                logger,
                logging.DEBUG,
                "schedule_fired",
                "Schedule item %r fired at %g.",
                item.name,
                context.time,
                item=item.name,
                time=context.time,
            )
            if firings is not None and getattr(item.action, "edits_model", True):
                firings.applied += 1
                if not is_carried_by_checkpoint(item.action):
                    firings.uncarried[item.name] = type(item.action).__qualname__

            if limited:
                firings.record(name=item.name, time=context.time)  # type: ignore[union-attr]

        if fired:
            log_event(
                logger,
                logging.INFO,
                "schedule_advanced",
                "Schedule fired %d item(s) at %g.",
                fired,
                context.time,
                fired=fired,
                time=context.time,
            )
        return model

    def advance(
        self,
        model: ModelT,
        *,
        time: Number,
        previous_time: Number | None = None,
        unit_system: UnitSystem = UnitSystem.FIELD,
        time_step: Integer | None = None,
        previous_time_step: Integer | None = None,
        step_size: Number | None = None,
        start_date: datetime.datetime | None = None,
        extra: typing.Mapping[str, object] | None = None,
        firings: Firings | None = None,
    ) -> ModelT:
        """
        Builds a `ScheduleContext` and calls `apply`.

        Call this once for each time step the run accepts, with the time the step reached. An
        action changes the model in place and `firings` keeps its count, and neither can be
        undone, so do not advance for a step that may still be rejected and retried. An action
        that fires at `time` changes the model for the steps after `time`, and a summary
        recorded at `time` reads the state the accepted step ended in, before that change has
        had any effect on the flow.

        An event with a fixed time, such as a `TimeEvent` or `DateEvent`, is landed on exactly
        when the time stepper uses `get_time_targets`. An event that depends on the model's
        state, such as a `ThresholdEvent`, is checked only at the times advanced to, so it is
        noticed at the end of the first step in which its condition holds, not at the moment
        the condition began to hold.

        :param model: The model to advance.
        :param time: Elapsed time to advance to.
        :param previous_time: Elapsed time last advanced to. `None` on the first advance of a run.
        :param unit_system: Unit system for `time`/`previous_time`.
        :param time_step: The current time-step index, if tracked.
        :param previous_time_step: The time-step index last advanced at, if tracked.
        :param step_size: The current time-step's size, if tracked.
        :param start_date: The simulation's start date, if tracked.
        :param extra: Additional domain-specific context.
        :param firings: The run's record of past firings. Required if any item limits how
            often it fires, which is the default for an item whose event holds across checks.
        :returns: The model after every firing item's action has run.
        """
        context = ScheduleContext(
            time=time,
            previous_time=previous_time,
            unit_system=unit_system,
            time_step=time_step,
            previous_time_step=previous_time_step,
            step_size=step_size,
            start_date=start_date,
            extra=extra or {},
            firings=firings,
        )
        return self.apply(model=model, context=context)

    def get_time_targets(
        self,
        *,
        start_date: datetime.datetime | None = None,
        unit_system: UnitSystem = UnitSystem.FIELD,
    ) -> TimeTargets:
        """
        Returns every time a time stepper must land on exactly for this schedule's events to fire at
        the moment they say. An event that has a `get_time_targets` method contributes its
        times. One that does not, such as a threshold or a time-step count, can only be checked
        after each step and contributes nothing. Items that limit how often they fire still
        contribute all their times, which only costs a few extra steps.

        :param start_date: The simulation's start date. Required if the schedule has a `DateEvent`.
        :param unit_system: Unit system the run's time is expressed in.
        :returns: The combined times of every event.
        :raises ValidationError: If an event needs `start_date` and none was given.
        """
        from bores.schedule.events import TimeEvent

        times: list[Number] = []
        periodic: list[PeriodicTarget] = []
        for item in self.items:
            event = item.event
            if type(event) is TimeEvent:
                # The plain event's targets are just its `at`, which skips the protocol check
                times.append(event.at)
                continue
            if not isinstance(event, SupportsTimeTargets):
                continue

            targets = event.get_time_targets(start_date=start_date, unit_system=unit_system)
            times.extend(targets.times)
            periodic.extend(targets.periodic)
        return TimeTargets(times=times, periodic=periodic)

    def get_all(self, name: str, /) -> tuple[ScheduleItem[ModelT], ...]:
        """
        Returns every `ScheduleItem` with the given name, in schedule order.

        :param name: The name of the items to retrieve.
        :returns: The items with that name, empty if there are none.
        """
        return self._items_by_name.get(name, ())

    def get(self, name: str, /) -> ScheduleItem[ModelT] | None:
        """
        Returns the `ScheduleItem` with the given name, if any.

        :param name: The name of the item to retrieve.
        :returns: The item with that name, or `None` if not found.
        :raises ValidationError: If more than one item has that name. Use `get_all` for those.
        """
        items = self.get_all(name)
        if len(items) > 1:
            raise ValidationError(
                f"{len(items)} schedule items are named {name!r}, so the name does not pick one. "
                "Use `get_all` to get them all."
            )
        return items[0] if items else None

    def __getitem__(self, name: str, /) -> ScheduleItem[ModelT]:
        """
        Returns the `ScheduleItem` with the given name, if any.

        :param name: The name of the item to retrieve.
        :returns: The item with that name.
        :raises KeyError: If no item with that name exists.
        :raises ValidationError: If more than one item has that name. Use `get_all` for those.
        """
        item = self.get(name)
        if item is None:
            raise KeyError(f"No schedule item named {name!r}.")
        return item

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> typing.Iterator[ScheduleItem[ModelT]]:
        return iter(self.items)

    def __contains__(self, o: typing.Any, /) -> bool:
        if isinstance(o, str):
            return o in self._items_by_name
        return o in self.items

    def __add__(self, other: Self | ScheduleItem[ModelT]) -> Self:
        """
        Concatenates two schedules' items, in order, keeping duplicates. Two items may share
        a name, and both run, so the same action can be scheduled twice on purpose.

        :param other: The schedule to append.
        :returns: A new `Schedule` with `self`'s items followed by `other`'s.
        """
        if isinstance(other, ScheduleItem):
            other_items = (other,)
        elif isinstance(other, Schedule):
            other_items = other.items
        else:
            return NotImplemented
        return self.__class__(items=self.items + other_items)

    def __sub__(self, other: Self | ScheduleItem[ModelT]) -> Self:
        """
        Removes every item from `self` that has the same name as an item in `other`.

        :param other: The schedule whose item names to remove.
        :returns: A new `Schedule` with only items whose names are not in `other`.
        """
        if isinstance(other, ScheduleItem):
            other_names = {other.name}
        elif isinstance(other, Schedule):
            other_names = other._items_by_name
        else:
            return NotImplemented
        kept = tuple(item for item in self.items if item.name not in other_names)
        return self.__class__(items=kept)

    def __or__(self, other: Self | ScheduleItem[ModelT]) -> Self:
        """
        Merges two schedules. Every item of `other` is kept, and every item of `self` that has
        the same name as one of them is dropped, so `other` overrides `self` by name.

        :param other: The schedule to merge in.
        :returns: A new, merged `Schedule`.
        """
        if isinstance(other, ScheduleItem):
            other_items = (other,)
            other_names = {other.name}
        elif isinstance(other, Schedule):
            other_items = other.items
            other_names = other._items_by_name
        else:
            return NotImplemented
        kept = tuple(item for item in self.items if item.name not in other_names)
        return self.__class__(items=kept + other_items)

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)
