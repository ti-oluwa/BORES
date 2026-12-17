"""Tests for `bores.timestep.summary`."""

import numpy as np
import pytest

from bores.errors import SummaryError
from bores.schedule.base import ScheduleContext
from bores.timestep import summary as timestep_summary
from bores.timestep.control import StepMetrics, Timer
from bores.types import Number


def make_timer(metrics: list[StepMetrics]) -> Timer:
    timer = Timer(
        initial_step_size=1.0, maximum_step_size=10.0, minimum_step_size=0.1, simulation_time=100.0
    )
    timer.recent_metrics.extend(metrics)
    return timer


def timer_context(metrics: list[StepMetrics]) -> ScheduleContext:
    return ScheduleContext(time=1.0, extra={"timer": make_timer(metrics)})


class TestGetTimer:
    """The timer comes out of the context, and anything else is an error."""

    @pytest.mark.parametrize("extra", [{}, {"timer": "no"}], ids=["missing", "wrong-type"])
    def test_a_missing_or_wrong_timer_is_an_error(self, extra: dict[str, object]) -> None:
        with pytest.raises(SummaryError, match="timer"):
            timestep_summary.get_timer(context=ScheduleContext(time=1.0, extra=extra))


class TestGetLastAcceptedStep:
    """Rejected attempts are skipped, so the report holds the last step that moved the run."""

    def test_is_the_latest_accepted_step(self) -> None:
        timer = make_timer([
            StepMetrics(step=1, step_size=2.0, newton_iterations=4, success=True),
            StepMetrics(step=2, step_size=3.0, newton_iterations=5, success=True),
            StepMetrics(step=3, step_size=8.0, newton_iterations=12, success=False),
        ])
        found = timestep_summary.get_last_accepted_step(timer=timer)
        assert found is not None
        assert found.step == 2

    def test_is_none_before_any_step_was_accepted(self) -> None:
        assert timestep_summary.get_last_accepted_step(timer=make_timer([])) is None
        rejected = make_timer([StepMetrics(step=1, step_size=2.0, success=False)])
        assert timestep_summary.get_last_accepted_step(timer=rejected) is None


class TestTimeStepVectors:
    """`TIMESTEP` and `NEWTON` read the latest accepted step of the timer."""

    @pytest.mark.parametrize(
        ("mnemonic", "expected"), [("TIMESTEP", 2.0), ("NEWTON", 4)], ids=["TIMESTEP", "NEWTON"]
    )
    def test_read_the_latest_accepted_step(self, mnemonic: str, expected: Number) -> None:
        context = timer_context([
            StepMetrics(step=1, step_size=2.0, newton_iterations=4, success=True),
            StepMetrics(step=2, step_size=8.0, newton_iterations=12, success=False),
        ])
        assert getattr(timestep_summary, mnemonic)()(None, context) == pytest.approx(expected)

    @pytest.mark.parametrize("mnemonic", ["TIMESTEP", "NEWTON"])
    def test_the_key_is_the_mnemonic(self, mnemonic: str) -> None:
        assert getattr(timestep_summary, mnemonic)().key == mnemonic

    def test_the_value_moves_on_when_a_later_step_is_accepted(self) -> None:
        timer = make_timer([StepMetrics(step=1, step_size=2.0, newton_iterations=4)])
        context = ScheduleContext(time=1.0, extra={"timer": timer})
        assert timestep_summary.NEWTON()(None, context) == 4
        timer.recent_metrics.append(StepMetrics(step=2, step_size=3.0, newton_iterations=6))
        assert timestep_summary.NEWTON()(None, context) == 6
        assert timestep_summary.TIMESTEP()(None, context) == pytest.approx(3.0)

    @pytest.mark.parametrize("mnemonic", ["TIMESTEP", "NEWTON"])
    def test_is_nan_before_a_step_is_accepted(self, mnemonic: str) -> None:
        assert np.isnan(getattr(timestep_summary, mnemonic)()(None, timer_context([])))

    def test_a_step_without_an_iteration_count_still_has_a_size(self) -> None:
        untracked = timer_context([StepMetrics(step=1, step_size=2.0, newton_iterations=None)])
        assert timestep_summary.TimeStepSize()(None, untracked) == pytest.approx(2.0)
        assert np.isnan(timestep_summary.NewtonIterations()(None, untracked))

    @pytest.mark.parametrize("mnemonic", ["TIMESTEP", "NEWTON"])
    def test_need_the_timer_in_the_context(self, mnemonic: str) -> None:
        with pytest.raises(SummaryError, match="timer"):
            getattr(timestep_summary, mnemonic)()(None, ScheduleContext(time=1.0))
