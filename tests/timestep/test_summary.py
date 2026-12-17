"""Tests for `bores.timestep.summary`."""

import numpy as np
import pytest

from bores.errors import SummaryError
from bores.schedule.base import ScheduleContext
from bores.timestep import summary as ts
from bores.timestep.control import StepMetrics


def timer_context(metrics: list[StepMetrics]) -> ScheduleContext:
    from bores.timestep.control import Timer

    timer = Timer(
        initial_step_size=1.0, maximum_step_size=10.0, minimum_step_size=0.1, simulation_time=100.0
    )
    timer.recent_metrics.extend(metrics)
    return ScheduleContext(time=1.0, extra={"timer": timer})


def test_timestep_vectors_read_the_latest_accepted_step() -> None:
    context = timer_context([
        StepMetrics(step=1, step_size=2.0, newton_iterations=4, success=True),
        StepMetrics(step=2, step_size=8.0, newton_iterations=12, success=False),
    ])
    assert ts.TimeStepSize()(None, context) == pytest.approx(2.0)
    assert ts.NewtonIterations()(None, context) == 4


def test_timestep_vectors_are_nan_before_a_step_or_without_a_count() -> None:
    assert np.isnan(ts.TimeStepSize()(None, timer_context([])))
    untracked = timer_context([StepMetrics(step=1, step_size=2.0, newton_iterations=None)])
    assert ts.TimeStepSize()(None, untracked) == pytest.approx(2.0)
    assert np.isnan(ts.NewtonIterations()(None, untracked))


def test_timestep_vectors_need_the_timer_in_the_context() -> None:
    with pytest.raises(SummaryError, match="timer"):
        ts.TimeStepSize()(None, ScheduleContext(time=1.0))
