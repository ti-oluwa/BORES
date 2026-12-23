"""Tests for `bores.schedule.base`."""

import logging
import math
from collections.abc import Callable
from typing import Any

import pytest

from bores.errors import ActionError, EventError, ValidationError
from bores.schedule.base import Firings, Schedule, ScheduleContext, ScheduleItem
from bores.schedule.events import IntervalEvent, TimeEvent, TimeWindowEvent
from bores.schedule.utils import at, item, schedule
from bores.timestep.targets import TimeTargets
from bores.types import Number

Model = list[str]


def append(label: str) -> Callable[[Model, ScheduleContext], Model]:
    """An action that appends `label` to a list model."""

    def action(model: Model, context: ScheduleContext) -> Model:
        return [*model, label]

    action.__name__ = f"append_{label}"
    return action


def always(model: Model, context: ScheduleContext) -> bool:
    return True


def never(model: Model, context: ScheduleContext) -> bool:
    return False


class Holds:
    """An event that holds across checks, like a threshold."""

    level_triggered = True

    def __call__(self, model: Model, context: ScheduleContext) -> bool:
        return True


class TestScheduleItem:
    """An item pairs an event with an action and decides how often it may run."""

    def test_a_plain_event_is_unlimited(self) -> None:
        pair = ScheduleItem(event=always, action=append("x"))
        assert pair.max_firings == math.inf
        assert not pair.is_limited

    def test_an_event_that_holds_fires_once_by_default(self) -> None:
        pair = ScheduleItem(event=Holds(), action=append("x"))
        assert pair.max_firings == 1
        assert pair.is_limited

    def test_a_minimum_interval_limits_the_item(self) -> None:
        assert ScheduleItem(event=always, action=append("x"), min_interval=5.0).is_limited

    @pytest.mark.parametrize("max_firings", [0, -1])
    def test_max_firings_below_one_is_rejected(self, max_firings: int) -> None:
        with pytest.raises(ValueError):
            ScheduleItem(event=always, action=append("x"), max_firings=max_firings)

    def test_a_negative_interval_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            ScheduleItem(event=always, action=append("x"), min_interval=-1.0)

    def test_an_unnamed_item_gets_a_unique_name(self) -> None:
        first = ScheduleItem(event=always, action=append("x"))
        second = ScheduleItem(event=always, action=append("x"))
        assert first.name != second.name

    def test_may_fire_respects_the_count_and_the_spacing(self) -> None:
        pair = ScheduleItem(
            event=always, action=append("x"), name="x", max_firings=2, min_interval=10.0
        )
        firings = Firings()
        assert pair.may_fire(firings=firings, time=0.0)
        firings.record(name="x", time=0.0)
        assert not pair.may_fire(firings=firings, time=5.0)
        assert pair.may_fire(firings=firings, time=10.0)
        firings.record(name="x", time=10.0)
        assert not pair.may_fire(firings=firings, time=100.0)


class TestFirings:
    """`Firings` counts how often each named item has run."""

    def test_an_unseen_name_has_no_firings(self) -> None:
        firings = Firings()
        assert firings.count("x") == 0
        assert firings.last_time("x") is None

    def test_record_counts_and_remembers_the_latest_time(self) -> None:
        firings = Firings()
        firings.record(name="x", time=3.0)
        firings.record(name="x", time=7.0)
        firings.record(name="y", time=1.0)
        assert firings.count("x") == 2
        assert firings.last_time("x") == 7.0
        assert firings.count("y") == 1

    def test_survives_a_dump_and_load(self) -> None:
        firings = Firings()
        firings.record(name="x", time=3.0)
        restored = Firings.load(firings.dump())
        assert restored.count("x") == 1
        assert restored.last_time("x") == 3.0


class TestSchedule:
    """A schedule applies every item whose event fires, in order."""

    def test_items_run_in_order_and_each_sees_the_previous_change(self) -> None:
        plan = schedule(
            item(event=always, action=append("a")), item(event=always, action=append("b"))
        )
        assert plan.advance([], time=1.0) == ["a", "b"]

    def test_an_item_whose_event_does_not_fire_is_skipped(self) -> None:
        plan = schedule(
            item(event=never, action=append("a")), item(event=always, action=append("b"))
        )
        assert plan.advance([], time=1.0) == ["b"]

    def test_firings_count_every_item_that_fires_limited_or_not(self) -> None:
        plan = schedule(
            item(event=always, action=append("a")),
            item(event=never, action=append("b")),
            item(event=always, action=append("c"), max_firings=1, name="once"),
        )
        firings = Firings()
        plan.advance([], time=1.0, firings=firings)
        assert firings.applied == 2
        plan.advance([], time=2.0, firings=firings)
        assert firings.applied == 3

    def test_an_action_that_says_it_does_not_edit_the_model_is_not_counted_as_an_edit(
        self,
    ) -> None:
        class Reads:
            edits_model = False

            def __call__(self, model: Model, context: ScheduleContext) -> Model:
                return model

        plan = schedule(item(event=always, action=Reads()), item(event=always, action=append("a")))
        firings = Firings()
        plan.advance([], time=1.0, firings=firings)
        assert firings.applied == 1

    def test_an_empty_schedule_returns_the_model_untouched(self) -> None:
        model: Model = ["kept"]
        assert schedule().advance(model, time=1.0) is model

    def test_a_time_event_fires_once_when_its_time_is_crossed(self) -> None:
        plan = schedule(at(time=10.0, action=append("t")))
        model: Model = []
        model = plan.advance(model, time=5.0, previous_time=0.0)
        assert model == []
        model = plan.advance(model, time=12.0, previous_time=5.0)
        assert model == ["t"]
        model = plan.advance(model, time=15.0, previous_time=12.0)
        assert model == ["t"]

    def test_a_failing_event_is_reported_with_the_item_name(self) -> None:
        def broken(model: Model, context: ScheduleContext) -> bool:
            raise RuntimeError("boom")

        plan = schedule(item(event=broken, action=append("a"), name="broken-event"))
        with pytest.raises(EventError, match="broken-event"):
            plan.advance([], time=1.0)

    def test_a_failing_action_is_reported_with_the_item_name(self) -> None:
        def broken(model: Model, context: ScheduleContext) -> Model:
            raise RuntimeError("boom")

        plan = schedule(item(event=always, action=broken, name="broken-action"))
        with pytest.raises(ActionError, match="broken-action"):
            plan.advance([], time=1.0)

    def test_a_held_event_acts_once_across_checks(self) -> None:
        plan = schedule(item(event=Holds(), action=append("a"), name="a"))
        firings = Firings()
        model: Model = []
        for time in (1.0, 2.0, 3.0):
            model = plan.advance(model, time=time, firings=firings)
        assert model == ["a"]

    def test_a_held_event_can_act_at_every_check(self) -> None:
        plan = schedule(item(event=Holds(), action=append("a"), name="a", max_firings=math.inf))
        firings = Firings()
        model: Model = []
        for time in (1.0, 2.0, 3.0):
            model = plan.advance(model, time=time, firings=firings)
        assert model == ["a", "a", "a"]

    def test_a_minimum_interval_spaces_the_runs(self) -> None:
        plan = schedule(
            item(
                event=always, action=append("a"), name="a", max_firings=math.inf, min_interval=10.0
            )
        )
        firings = Firings()
        model: Model = []
        for time in (0.0, 4.0, 10.0, 14.0, 20.0):
            model = plan.advance(model, time=time, firings=firings)
        assert model == ["a", "a", "a"]

    def test_a_limited_item_needs_firings_in_the_context(self) -> None:
        plan = schedule(item(event=Holds(), action=append("a"), name="a"))
        with pytest.raises(ValidationError, match="firings"):
            plan.advance([], time=1.0)

    def test_limited_items_must_have_distinct_names(self) -> None:
        with pytest.raises(ValidationError, match="distinct names"):
            schedule(
                item(event=Holds(), action=append("a"), name="same"),
                item(event=Holds(), action=append("b"), name="same"),
            )

    def test_the_time_targets_come_from_the_events_that_know_their_time(self) -> None:
        plan = schedule(at(time=10.0, action=append("a")), item(event=always, action=append("b")))
        assert list(plan.get_time_targets().times) == [10.0]


class TestScheduleByName:
    """Items are found, added, removed and replaced by name."""

    @pytest.fixture
    def plan(self) -> Schedule[Model]:
        return schedule(
            item(event=always, action=append("a"), name="a"),
            item(event=always, action=append("b"), name="b"),
        )

    def test_get_and_index_find_an_item_by_name(self, plan: Schedule[Model]) -> None:
        assert plan.get("a") is plan["a"]
        assert plan.get("missing") is None

    def test_indexing_a_missing_name_is_a_key_error(self, plan: Schedule[Model]) -> None:
        with pytest.raises(KeyError, match="missing"):
            plan["missing"]

    def test_contains_accepts_a_name_or_an_item(self, plan: Schedule[Model]) -> None:
        assert "a" in plan
        assert plan["b"] in plan
        assert "z" not in plan

    def test_adding_appends_items_in_order(self, plan: Schedule[Model]) -> None:
        extra = item(event=always, action=append("c"), name="c")
        assert [pair.name for pair in plan + extra] == ["a", "b", "c"]

    def test_subtracting_removes_by_name(self, plan: Schedule[Model]) -> None:
        assert [pair.name for pair in plan - plan["a"]] == ["b"]

    def test_or_replaces_items_that_share_a_name(self, plan: Schedule[Model]) -> None:
        replacement = item(event=always, action=append("A"), name="a")
        merged = plan | replacement
        assert [pair.name for pair in merged] == ["b", "a"]
        assert merged.advance([], time=1.0) == ["b", "A"]

    def test_the_original_schedule_is_not_changed(self, plan: Schedule[Model]) -> None:
        _ = plan - plan["a"]
        assert len(plan) == 2


class TestTimeEvent:
    """A `TimeEvent` fires when `at` is crossed since the previous advance."""

    @pytest.mark.parametrize(
        ("previous_time", "time", "fires"),
        [
            (None, 10.0, True),
            (None, 9.0, False),
            (0.0, 10.0, True),
            (10.0, 20.0, False),
            (5.0, 7.0, False),
        ],
    )
    def test_fires_when_at_lies_in_the_interval_just_advanced(
        self, previous_time: Number | None, time: Number, fires: bool
    ) -> None:
        context = ScheduleContext(time=time, previous_time=previous_time)
        assert TimeEvent(at=10.0)([], context) is fires


class TestMinimumIntervalToleratesFloatNoise:
    """Times meant to be a whole interval apart differ by it only to within rounding."""

    def test_an_interval_missed_by_a_rounding_error_has_still_passed(self) -> None:
        last_time = 7.687
        time = last_time + 30.0
        assert time - last_time < 30.0
        limited = ScheduleItem(
            event=TimeEvent(at=0.0), action=append("x"), name="a", max_firings=math.inf,
            min_interval=30.0,
        )  # fmt: skip
        firings = Firings()
        firings.record(name="a", time=last_time)
        assert limited.may_fire(firings=firings, time=time)

    def test_an_interval_not_yet_passed_still_holds_the_item_back(self) -> None:
        limited = ScheduleItem(
            event=TimeEvent(at=0.0), action=append("x"), name="a", max_firings=math.inf,
            min_interval=30.0,
        )  # fmt: skip
        firings = Firings()
        firings.record(name="a", time=1.0)
        assert not limited.may_fire(firings=firings, time=30.9)


class TestTimeEventsAreOnlyAskedWhenDue:
    """A long run of timed items fires the same ones, in the same order, as asking each."""

    def build(self, times: list[Number]) -> Schedule[Model]:
        return Schedule(
            [ScheduleItem(event=TimeEvent(at=time), action=append(f"t{time}")) for time in times]
            + [ScheduleItem(event=always, action=append("always"))]
        )

    @pytest.mark.parametrize(
        ("previous_time", "time", "expected"),
        [
            (None, 0.0, ["always"]),
            (None, 5.0, ["t1.0", "t5.0", "always"]),
            (1.0, 5.0, ["t5.0", "always"]),
            (5.0, 5.0, ["always"]),
            (0.5, 12.0, ["t1.0", "t5.0", "t9.0", "always"]),
            (9.0, 100.0, ["always"]),
        ],
    )
    def test_the_crossed_times_fire_in_item_order(
        self, previous_time: Number | None, time: Number, expected: list[str]
    ) -> None:
        pairs = self.build([9.0, 1.0, 5.0])
        model = pairs.advance([], time=time, previous_time=previous_time)
        # Item order is 9, 1, 5, so crossed times follow it rather than their size
        order = {"t9.0": 0, "t1.0": 1, "t5.0": 2, "always": 3}
        assert model == sorted(expected, key=order.__getitem__)

    def test_a_limited_item_with_a_timed_event_is_still_counted(self) -> None:
        pairs = Schedule([
            ScheduleItem(event=TimeEvent(at=1.0), action=append("a"), max_firings=1)
        ])
        firings = Firings()
        assert pairs.advance([], time=2.0, previous_time=0.0, firings=firings) == ["a"]
        assert firings.count(pairs.items[0].name) == 1
        assert pairs.advance(["a"], time=3.0, previous_time=2.0, firings=firings) == ["a"]


class TestTimeTargets:
    """The times a stepper must land on come from every event that knows its time."""

    def test_plain_time_events_give_their_time_and_other_events_give_their_own_targets(
        self,
    ) -> None:
        plan = Schedule([
            ScheduleItem(event=TimeEvent(at=30.0), action=append("a")),
            ScheduleItem(event=TimeWindowEvent(start=10.0, end=20.0), action=append("b")),
            ScheduleItem(event=IntervalEvent(every=7.0), action=append("c")),
            ScheduleItem(event=always, action=append("d")),
            ScheduleItem(event=TimeEvent(at=5.0), action=append("e"), max_firings=1),
        ])
        targets = plan.get_time_targets()
        assert list(targets.times) == [5.0, 10.0, 20.0, 30.0]
        assert [(p.every, p.start) for p in targets.periodic] == [(7.0, 0.0)]

    def test_a_subclass_of_time_event_gives_its_own_targets(self) -> None:
        class Shifted(TimeEvent):
            def get_time_targets(self, **kwargs: Any) -> TimeTargets:
                return TimeTargets(times=[self.at + 100.0])

        plan = Schedule([ScheduleItem(event=Shifted(at=1.0), action=append("a"))])
        assert list(plan.get_time_targets().times) == [101.0]


class TestRepeatedLimitedNames:
    """Items that limit how often they fire may not share a name, and every such name is listed."""

    def test_every_repeated_name_is_listed(self) -> None:
        items = [
            ScheduleItem(event=Holds(), action=append("x"), name=name)
            for name in ("one", "two", "one", "two", "three")
        ]
        with pytest.raises(ValidationError, match=r"\['one', 'two'\]"):
            Schedule(items)

    def test_unlimited_items_may_share_a_name(self) -> None:
        items = [ScheduleItem(event=always, action=append("x"), name="same") for _ in range(3)]
        assert len(Schedule(items).get_all("same")) == 3


class TestScheduleLogging:
    """One line at `INFO` says what fired at a time, and each item is at `DEBUG`."""

    def build(self) -> Schedule[Model]:
        return Schedule([
            ScheduleItem(event=always, action=append("a"), name="first"),
            ScheduleItem(event=always, action=append("b"), name="second"),
            ScheduleItem(event=never, action=append("c"), name="third"),
        ])

    def test_each_item_is_logged_at_debug_and_one_line_at_info(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger="bores.schedule.base"):
            self.build().advance([], time=1.0)
        levels = [(record.levelno, record.getMessage()) for record in caplog.records]
        assert levels == [
            (logging.DEBUG, "Schedule item 'first' fired at 1."),
            (logging.DEBUG, "Schedule item 'second' fired at 1."),
            (logging.INFO, "Schedule fired 2 item(s) at 1."),
        ]

    def test_at_info_only_the_summary_line_appears(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="bores.schedule.base"):
            self.build().advance([], time=1.0)
        assert [record.getMessage() for record in caplog.records] == [
            "Schedule fired 2 item(s) at 1."
        ]

    def test_nothing_is_logged_when_nothing_fires(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger="bores.schedule.base"):
            Schedule([ScheduleItem(event=never, action=append("a"))]).advance([], time=1.0)
        assert caplog.records == []
