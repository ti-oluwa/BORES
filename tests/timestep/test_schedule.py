"""Tests for `bores.timestep.schedule`."""

import pytest

from bores.errors import ActionError, ValidationError
from bores.schedule.base import Schedule, ScheduleContext, ScheduleItem
from bores.schedule.events import TimeEvent
from bores.timestep.control import Timer
from bores.timestep.schedule import TIMER_CONTEXT_KEY, RetuneTimer


def make_timer() -> Timer:
    return Timer(
        initial_step_size=1.0, maximum_step_size=30.0, minimum_step_size=0.1, simulation_time=100.0
    )


def context_with(timer: Timer | None, *, time: float = 10.0) -> ScheduleContext:
    extra = {} if timer is None else {TIMER_CONTEXT_KEY: timer}
    return ScheduleContext(time=time, previous_time=0.0, extra=extra)


class TestRetuneTimer:
    """The action changes the timer in the context and leaves the model alone."""

    def test_the_timer_is_changed_and_the_model_is_returned_as_it_was(self) -> None:
        timer = make_timer()
        model = object()
        assert (
            RetuneTimer(settings={"maximum_step_size": 5.0})(model, context_with(timer)) is model
        )
        assert timer.maximum_step_size == 5.0

    def test_every_setting_given_is_applied(self) -> None:
        timer = make_timer()
        RetuneTimer(settings={"maximum_step_size": 8.0, "backoff_factor": 0.6})(
            object(), context_with(timer)
        )
        assert (timer.maximum_step_size, timer.backoff_factor) == (8.0, 0.6)

    def test_the_planned_step_follows_the_new_limit(self) -> None:
        timer = make_timer()
        timer.next_step_size = 25.0
        RetuneTimer(settings={"maximum_step_size": 5.0})(object(), context_with(timer))
        assert timer.next_step_size == 5.0

    @pytest.mark.parametrize("extra", [{}, {TIMER_CONTEXT_KEY: "not a timer"}])
    def test_a_context_without_a_timer_is_an_error(self, extra: dict[str, object]) -> None:
        with pytest.raises(ActionError, match="needs the run's `Timer`"):
            RetuneTimer(settings={"maximum_step_size": 5.0})(
                object(), ScheduleContext(time=1.0, extra=extra)
            )

    def test_settings_that_cannot_be_applied_leave_the_timer_untouched(self) -> None:
        timer = make_timer()
        with pytest.raises(ValidationError):
            RetuneTimer(settings={"backoff_factor": 2.0})(object(), context_with(timer))
        assert timer.backoff_factor == 0.5

    def test_a_setting_that_cannot_change_in_a_run_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="simulation_time"):
            RetuneTimer(settings={"simulation_time": 5.0})(object(), context_with(make_timer()))

    def test_in_a_schedule_it_fires_with_its_event_and_not_before(self) -> None:
        timer = make_timer()
        schedule: Schedule[object] = Schedule(
            items=[
                ScheduleItem(
                    event=TimeEvent(at=10.0),
                    action=RetuneTimer(settings={"maximum_step_size": 5.0}),
                    name="retune",
                )
            ]
        )
        extra = {TIMER_CONTEXT_KEY: timer}
        schedule.advance(object(), time=5.0, previous_time=0.0, extra=extra)
        assert timer.maximum_step_size == 30.0
        schedule.advance(object(), time=12.0, previous_time=5.0, extra=extra)
        assert timer.maximum_step_size == 5.0
