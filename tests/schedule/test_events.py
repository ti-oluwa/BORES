"""Tests for `bores.schedule.events`."""

import datetime
import math

import pytest

from bores.errors import ValidationError
from bores.schedule.base import ScheduleContext
from bores.schedule.events import (
    AllOf,
    AnyOf,
    DateEvent,
    IntervalEvent,
    TimeEvent,
    TimeStepEvent,
    TimeWindowEvent,
)
from bores.types import UnitSystem


class TestEventsRejectTimesThatCannotOccur:
    """An event whose time can never come is refused when built, not left to never fire."""

    @pytest.mark.parametrize("at", [math.nan, math.inf, -math.inf])
    def test_a_time_event_needs_a_finite_time(self, at: float) -> None:
        with pytest.raises(ValidationError, match="finite"):
            TimeEvent(at=at)

    @pytest.mark.parametrize(
        ("start", "end"), [(10.0, 5.0), (10.0, 10.0), (math.nan, 5.0), (0.0, math.nan)]
    )
    def test_a_window_must_end_after_it_starts(self, start: float, end: float) -> None:
        with pytest.raises(ValidationError):
            TimeWindowEvent(start=start, end=end)

    @pytest.mark.parametrize("start", [-1.0, math.nan, math.inf])
    def test_an_interval_must_start_at_a_finite_time_from_zero(self, start: float) -> None:
        with pytest.raises((ValidationError, ValueError)):
            IntervalEvent(every=1.0, start=start)

    def test_a_time_step_event_cannot_name_a_negative_step(self) -> None:
        with pytest.raises(ValueError):
            TimeStepEvent(at=-1)


class TestCombinedEventsNeedEvents:
    @pytest.mark.parametrize("combine", [AllOf, AnyOf])
    def test_a_combination_of_no_events_is_rejected(self, combine: type) -> None:
        with pytest.raises(ValueError):
            combine(events=())


class TestDateEventTimeZones:
    START = datetime.datetime(2020, 1, 1)
    AWARE = datetime.datetime(2020, 1, 10, tzinfo=datetime.timezone.utc)

    def test_a_date_with_a_time_zone_needs_a_start_date_with_one_for_its_targets(self) -> None:
        with pytest.raises(ValidationError, match="time zone"):
            DateEvent(at=self.AWARE).get_time_targets(start_date=self.START)

    def test_a_date_with_a_time_zone_needs_a_start_date_with_one_when_checked(self) -> None:
        context = ScheduleContext(
            time=5.0, previous_time=4.0, start_date=self.START, unit_system=UnitSystem.FIELD
        )
        with pytest.raises(ValidationError, match="time zone"):
            DateEvent(at=self.AWARE)(None, context)

    def test_a_date_and_start_date_with_the_same_kind_of_zone_work(self) -> None:
        start = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
        targets = DateEvent(at=self.AWARE).get_time_targets(start_date=start)
        assert targets.times == (9.0,)
