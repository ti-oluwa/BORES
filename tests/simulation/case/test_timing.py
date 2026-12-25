"""Tests for the clocks of a run: they reconcile with each other."""

import time

import attrs
import pytest
from rich.console import Console

from bores.simulation.case.results import RunSummary
from bores.simulation.case.run import run_case
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.panel import LivePanelObserver
from tests.solvers.factories import make_fresh_case

pytestmark = pytest.mark.integration

DAYS = 20.0
HOLD = 0.05
"""Seconds the consumer keeps the run at every item."""


@pytest.fixture(scope="module")
def run() -> tuple[RunSummary, HistoryObserver, LivePanelObserver]:
    case, _, _ = make_fresh_case(name="three_phase")
    case = case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=DAYS)
        )
    )
    history = HistoryObserver()
    panel = LivePanelObserver(console=Console(width=110, force_terminal=False))
    summary = None
    for item in run_case(case, observers=[history, panel], profile=True):
        summary = item
        time.sleep(HOLD)
    assert summary is not None
    return summary, history, panel


class TestTheClocksOfARun:
    """One set of clocks: setup, the run's own time, the time the caller held it, and their total."""

    def test_the_profile_sections_and_what_is_in_none_make_the_run_time(
        self, run: tuple[RunSummary, HistoryObserver, LivePanelObserver]
    ) -> None:
        summary, _, _ = run
        profile = summary.profile
        assert profile is not None
        assert profile.timed_seconds() <= summary.wall_time + 1e-6
        total = profile.timed_seconds() + profile.untimed_seconds(wall_time=summary.wall_time)
        assert total == pytest.approx(summary.wall_time, abs=1e-6)
        assert profile.setup_seconds == summary.setup_seconds

    def test_the_steps_and_what_is_between_them_make_the_run_time(
        self, run: tuple[RunSummary, HistoryObserver, LivePanelObserver]
    ) -> None:
        summary, history, _ = run
        steps = sum(report.wall_time for report in history.steps)
        assert steps == pytest.approx(summary.step_seconds, abs=1e-9)
        assert steps + summary.between_steps_seconds == pytest.approx(summary.wall_time, abs=1e-3)
        assert 0.0 <= summary.between_steps_seconds < summary.wall_time

    def test_the_time_the_caller_holds_the_run_is_not_the_runs_own(
        self, run: tuple[RunSummary, HistoryObserver, LivePanelObserver]
    ) -> None:
        summary, _, _ = run
        # The caller slept at the first item and at every step, and its sleeps are all in `held`
        assert summary.held_seconds >= 0.9 * HOLD * (summary.steps + 1)
        assert summary.total_seconds - summary.wall_time >= 0.9 * HOLD * (summary.steps + 1)
        assert summary.total_seconds == pytest.approx(
            summary.setup_seconds + summary.wall_time + summary.held_seconds, abs=1e-9
        )

    def test_an_observer_sees_the_run_time_up_to_its_step(
        self, run: tuple[RunSummary, HistoryObserver, LivePanelObserver]
    ) -> None:
        summary, history, panel = run
        times = [report.run_time for report in history.steps]
        assert times == sorted(times) and times[0] > 0.0
        assert times[-1] <= summary.wall_time
        assert panel.get_elapsed() == times[-1]

    def test_the_history_names_both_totals(
        self, run: tuple[RunSummary, HistoryObserver, LivePanelObserver]
    ) -> None:
        _, history, _ = run
        assert "the steps took" in history.describe()
