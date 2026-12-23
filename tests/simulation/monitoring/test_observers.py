"""Tests for `bores.simulation.monitoring.observers`: what observers of a run are told."""

import attrs
import pytest

from bores.errors import ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.case.run import run_case
from bores.simulation.ensemble.observers import EnsembleObserver
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.observers import RUN_HOOKS, RunObserver, notify
from bores.simulation.monitoring.reports import StepReport
from bores.simulation.run import run
from tests.simulation.ensemble.factories import Recorder
from tests.simulation.factories import build_case
from tests.simulation.monitoring.factories import run_with
from tests.solvers.factories import make_fresh_case


class Breaks(RunObserver):
    def on_step_accepted(self, report) -> None:
        raise RuntimeError("a broken display")


class Counts(RunObserver):
    def __init__(self) -> None:
        self.ended = 0
        self.error: BaseException | None = None
        self.summary: RunSummary | None = None

    def on_run_end(self, summary, error) -> None:
        self.ended += 1
        self.error = error
        self.summary = summary


@attrs.define
class Equal(Counts):
    """Equal to any other of its kind, as two observers with the same settings are."""

    is_broken: bool = attrs.field(default=False, eq=False)
    ended: int = attrs.field(default=0, eq=False)
    error: BaseException | None = attrs.field(default=None, eq=False)
    summary: RunSummary | None = attrs.field(default=None, eq=False)

    def on_step_accepted(self, report) -> None:
        if self.is_broken:
            raise RuntimeError("a broken display")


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
        assert counts.error is None
        assert counts.summary is not None
        assert "closed" in (counts.summary.stop_reason or "")

    def test_a_class_with_one_hook_needs_no_inheritance(self) -> None:
        class Steps:
            def __init__(self) -> None:
                self.seen: list[int] = []

            def on_step_accepted(self, report: StepReport) -> None:
                self.seen.append(report.step)

        steps = Steps()
        _, summary = run_with(steps)
        assert steps.seen == list(range(1, summary.steps + 1))

    def test_one_observer_can_watch_a_case_and_an_ensemble(self) -> None:
        class Both(RunObserver, EnsembleObserver):
            def __init__(self) -> None:
                self.heard: list[str] = []

            def on_run_end(self, summary, error) -> None:
                self.heard.append("run")

            def on_ensemble_end(self, summary, error) -> None:
                self.heard.append("ensemble")

        both = Both()
        list(run(build_case(), observers=[both]))
        assert both.heard == ["run"]
        list(run([build_case], observers=[both]))
        assert both.heard == ["run", "ensemble"]


class TestWhatIsAnObserver:
    @pytest.mark.parametrize("observer", [object(), Recorder()], ids=["none", "ensemble"])
    def test_an_object_without_a_run_hook_is_refused_and_told_the_hooks(
        self, observer: object
    ) -> None:
        with pytest.raises(ValidationError, match="on_step_accepted"):
            run(build_case(), observers=[observer])
        with pytest.raises(ValidationError, match="on_step_accepted"):
            next(run_case(build_case(), observers=[observer]))

    def test_a_class_with_every_hook_is_one(self) -> None:
        def ignore(*arguments: object) -> None:
            pass

        whole = type("Whole", (), dict.fromkeys(RUN_HOOKS, ignore))
        part = type("Part", (), {"on_run_end": ignore})
        assert isinstance(whole(), RunObserver)
        assert not isinstance(part(), RunObserver)


class TestNotify:
    def test_a_failing_observer_is_dropped_and_the_next_one_still_hears(self) -> None:
        counts = Counts()
        observers: list[RunObserver] = [Breaks(), counts]
        notify(observers, "on_step_accepted", None)
        assert len(observers) == 1
        notify(observers, "on_run_end", None, None)
        assert counts.ended == 1

    def test_the_one_that_fails_goes_and_not_one_equal_to_it(self) -> None:
        healthy, broken = Equal(), Equal(is_broken=True)
        assert healthy == broken
        observers: list[RunObserver] = [healthy, broken]
        notify(observers, "on_step_accepted", None)
        assert len(observers) == 1 and observers[0] is healthy

    def test_a_dropped_observer_hears_the_end_once_with_what_it_raised(self) -> None:
        broken = Equal(is_broken=True)
        observers: list[RunObserver] = [broken]
        summary = RunSummary(steps=3)
        notify(observers, "on_step_accepted", None, summary=summary)
        notify(observers, "on_run_end", summary, None, summary=summary)
        assert (broken.ended, broken.summary) == (1, summary)
        assert isinstance(broken.error, RuntimeError)

    def test_an_observer_whose_end_fails_too_is_let_go(self) -> None:
        class Hopeless(Breaks):
            def on_run_end(self, summary, error) -> None:
                raise RuntimeError("broken for good")

        observers: list[RunObserver] = [Hopeless()]
        notify(observers, "on_step_accepted", None)
        assert observers == []

    def test_raising_lets_the_error_through_for_testing_an_observer(self) -> None:
        with pytest.raises(RuntimeError, match="a broken display"):
            notify([Breaks()], "on_step_accepted", None, raising=True)
