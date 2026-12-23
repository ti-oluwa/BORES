"""Tests for `bores.simulation.monitoring.observers`: what observers of a run are told."""

import pytest

from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.observers import RunObserver, notify
from tests.simulation.monitoring.factories import run_with
from tests.solvers.factories import make_fresh_case


class Breaks(RunObserver):
    def on_step_accepted(self, report) -> None:
        raise RuntimeError("a broken display")


class Counts(RunObserver):
    def __init__(self) -> None:
        self.ended = 0
        self.error: BaseException | None = None

    def on_run_end(self, summary, error) -> None:
        self.ended += 1
        self.error = error


@pytest.mark.integration
class TestObservedRun:
    def test_an_observer_that_raises_does_not_stop_the_run_or_the_others(self) -> None:
        history = HistoryObserver()
        _, summary = run_with(Breaks(), history)
        assert len(history.steps) == summary.steps > 0

    def test_the_end_is_reported_once_when_the_run_is_closed_early(self) -> None:
        counts = Counts()
        case, _, _ = make_fresh_case(name="three_phase")
        generator = case.run(observers=[counts])
        next(generator)
        generator.close()
        assert counts.ended == 1


class TestNotify:
    def test_a_failing_observer_is_dropped_and_the_next_one_still_hears(self) -> None:
        counts = Counts()
        observers: list[RunObserver] = [Breaks(), counts]
        notify(observers, "on_step_accepted", None)
        assert len(observers) == 1
        notify(observers, "on_run_end", None, None)
        assert counts.ended == 1

    def test_raising_lets_the_error_through_for_testing_an_observer(self) -> None:
        with pytest.raises(RuntimeError, match="a broken display"):
            notify([Breaks()], "on_step_accepted", None, raising=True)
