"""Tests for `bores.simulation.ensemble.run`."""

import contextlib
import types
import typing
import weakref
from pathlib import Path

import attrs
import numpy as np
import pytest

import bores
import bores.simulation.ensemble.results.states as state_writing
import bores.simulation.ensemble.run as ensemble_run
from bores.errors import EnsembleError, ValidationError
from bores.schedule.actions import EndRun
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import RunSummary
from bores.simulation.case.run import run_case
from bores.simulation.control import RunGroup, RunStatus
from bores.simulation.ensemble.base import MEMORY_TOLERANCE, Ensemble
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberStarted,
)
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.observers import ENSEMBLE_HOOKS, EnsembleObserver
from bores.simulation.ensemble.resources.planning import MEBIBYTE, estimate_member_memory
from bores.simulation.ensemble.results.base import (
    EnsembleEvent,
    EnsembleSummary,
    EnsembleUpdate,
    MemberFailure,
    MemberResult,
)
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.ensemble.results.states import StateOutput
from bores.simulation.ensemble.run import run_ensemble
from bores.simulation.ensemble.scheduler import FailureKind, MemberState, SchedulerOptions
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RunInfo
from bores.simulation.run import run
from bores.types import Boolean, Integer, Number
from tests.simulation.ensemble.factories import (
    Recorder,
    failure_of,
    make_ensemble,
    make_info,
    make_progress,
    summary_of,
)
from tests.simulation.factories import (
    build_case,
    build_failing_case,
    build_killed_case,
    build_single_precision_case,
    compute_step,
    drain,
    fail_to_build,
    is_step_four,
    keep_even_steps,
    refuse_step_three,
    with_action,
)


@pytest.mark.integration
class TestMembersRunLikeCases:
    """A member gives what the run of its case gives."""

    @pytest.fixture(scope="class")
    def days(self) -> dict[str, Number]:
        return {"short": 31.0, "middle": 40.0, "long": 62.0}

    @pytest.fixture(scope="class")
    def summary(self, days: dict[str, Number]) -> EnsembleSummary:
        members = [
            Member(id=name, case=build_case, parameters={"days": value})
            for name, value in days.items()
        ]
        return drain(Ensemble(members))[1]

    @pytest.mark.parametrize("name", ["short", "middle", "long"])
    def test_the_final_numbers_and_summary_vectors_are_equal(
        self, name: str, days: dict[str, Number], summary: EnsembleSummary
    ) -> None:
        *_, expected = run(build_case(days=days[name]))
        result = summary.results[name]
        assert result.status is MemberState.FINISHED
        assert result.summary is not None and result.summary.report is None
        for field in ("steps", "newton_iterations", "time", "ledger"):
            assert getattr(result.summary, field) == getattr(expected, field)
        assert expected.report is not None
        assert result.load_report().as_dataframe().equals(expected.report.as_dataframe())

    def test_each_member_summary_carries_the_profile_of_its_own_run(
        self, days: dict[str, Number], summary: EnsembleSummary
    ) -> None:
        from bores.profiling import ATTEMPTS, NEWTON_ITERATIONS

        profiles = []
        for name in days:
            member = summary.results[name].summary
            assert member is not None
            assert member.profile.accepted[ATTEMPTS] == member.steps
            assert member.profile.accepted[NEWTON_ITERATIONS] == member.newton_iterations
            profiles.append(member.profile)
        assert len({id(profile) for profile in profiles}) == len(profiles)
        assert profiles[0].accepted[ATTEMPTS] < profiles[-1].accepted[ATTEMPTS]

    def test_the_table_has_a_row_for_each_member_with_its_parameters(
        self, days: dict[str, Number], summary: EnsembleSummary
    ) -> None:
        table = summary.as_dataframe()
        assert list(table["member"]) == list(days)
        assert list(table["days"]) == list(days.values())
        assert list(table["time"]) == list(days.values())
        assert set(table["status"]) == {"finished"}

    def test_a_case_given_as_a_member_is_left_as_it_was(self) -> None:
        case = build_case()
        _, first = drain([case])
        _, second = drain([case])
        assert case.runspec.timer is not None and case.runspec.timer.elapsed_time == 0.0
        assert len(case.summary.records) == 0
        assert summary_of(first.results["0"]).ledger == summary_of(second.results["0"]).ledger

    def test_several_cases_run_as_an_ensemble_with_its_defaults(self) -> None:
        *_, last = run_ensemble([build_case, build_case])
        assert last.summary.finished == ("0", "1")

    def test_newton_options_reach_every_member(self) -> None:
        options = bores.NewtonOptions(maximum_newton_iterations=1)
        _, summary = drain([build_case, build_case], newton_options=options)
        assert summary.failed == ("0", "1")

    def test_a_member_ended_by_its_schedule_is_finished(self) -> None:
        case = with_action(case=build_case(), action=EndRun(reason="enough"))
        group = RunGroup(name="ended")
        _, summary = drain([case], group=group)
        assert summary.finished == ("0",)
        assert summary_of(summary.results["0"]).stop_reason == "enough"
        assert group.members()["0"].status is RunStatus.STOPPED


@pytest.mark.integration
class TestUpdates:
    """What iterating over an ensemble yields."""

    def test_each_member_starts_moves_on_and_ends_in_turn(self) -> None:
        updates, _ = drain(make_ensemble("a", "b"))
        for member in ("a", "b"):
            events = [update.event for update in updates if update.member == member]
            assert events[0] is EnsembleEvent.MEMBER_STARTED
            assert events[-1] is EnsembleEvent.MEMBER_ENDED
            assert set(events[1:-1]) == {EnsembleEvent.MEMBER_PROGRESS}
        assert updates[-1].event is EnsembleEvent.ENSEMBLE_ENDED
        order = [update.member or "" for update in updates[:-1]]
        assert order == sorted(order)

    def test_the_summary_is_one_live_object(self) -> None:
        updates, summary = drain(make_ensemble("a", "b"))
        assert all(update.summary is summary for update in updates)

    @pytest.mark.parametrize("interval", [0, 1e9])
    def test_the_last_step_is_always_reported_and_the_interval_thins_out_the_others(
        self, interval: Number
    ) -> None:
        updates, summary = drain(make_ensemble("a", progress_interval=interval))
        steps = [update.report.step for update in updates if update.report is not None]
        last = summary_of(summary.results["a"]).steps
        assert last > 2
        assert steps == (list(range(1, last + 1)) if interval == 0 else [1, last])


@pytest.mark.integration
class TestFailures:
    """A failed member is a result. It stops the others only if the ensemble says so."""

    @pytest.mark.parametrize(
        ("build", "kind", "message", "started"),
        [
            (fail_to_build, FailureKind.BUILD, "no such case", False),
            (build_failing_case, FailureKind.SIMULATION, "the schedule broke", True),
            (lambda: None, FailureKind.BUILD, "must return a `SimulationCase`", False),
        ],
        ids=["build raises", "schedule raises", "build returns no case"],
    )
    def test_the_others_run_and_the_failure_says_what_happened(
        self,
        build: typing.Callable[[], SimulationCase],
        kind: FailureKind,
        message: str,
        started: bool,
    ) -> None:
        group = RunGroup(name="failing")
        _, summary = drain([build_case, build, build_case], group=group)
        assert summary.finished == ("0", "2")
        assert summary.failed == ("1",)
        result = summary.results["1"]
        assert result.failure is not None and result.failure.kind is kind
        assert message in result.failure.message
        assert "Traceback" in (result.failure.traceback or "")
        assert (result.summary is not None) is started
        assert result.attempts == 1
        assert group.statuses()["1"] is RunStatus.FAILED
        with pytest.raises(EnsembleError, match=message):
            summary.raise_for_failures()

    @pytest.mark.parametrize("build", [fail_to_build, build_failing_case])
    def test_no_failure_allowed_skips_the_rest_and_raises_with_the_summary(
        self, build: typing.Callable[[], SimulationCase]
    ) -> None:
        members = [Member(id=id, case=case) for id, case in (("a", build), ("b", build_case))]
        updates = []
        with pytest.raises(EnsembleError) as caught:
            for update in run(Ensemble(members, maximum_failures=0)):
                updates.append(update)
        summary = caught.value.summary
        assert summary is not None and updates[-1].summary is summary
        assert (summary.failed, summary.skipped) == (("a",), ("b",))
        assert updates[-1].event is EnsembleEvent.ENSEMBLE_ENDED

    def test_as_many_failures_as_allowed_do_not_stop_the_rest(self) -> None:
        _, summary = drain(Ensemble([fail_to_build, build_case], maximum_failures=1))
        assert summary.finished == ("1",)

    def test_running_out_of_memory_is_tried_again_even_when_another_error_wraps_it(self) -> None:
        attempts = []

        def build() -> SimulationCase:
            attempts.append(1)
            if len(attempts) == 1:
                try:
                    raise MemoryError
                except MemoryError as error:
                    raise ValueError("cannot load") from error
            return build_case()

        options = SchedulerOptions(retries=1, backoff=0.0)
        _, summary = drain(Ensemble([build], scheduler_options=options))
        assert summary.finished == ("0",)
        assert summary.results["0"].attempts == 2

    def test_running_out_of_memory_in_the_middle_of_a_run_is_a_memory_failure(self) -> None:
        def exhaust(model: typing.Any, context: typing.Any) -> typing.Any:
            raise MemoryError

        member = Member(id="a", case=with_action(case=build_case(), action=exhaust))
        _, summary = drain(Ensemble([member]))
        failure = summary.results["a"].failure
        assert failure is not None and failure.kind is FailureKind.OUT_OF_MEMORY
        assert failure.error_type != "SimulationCaseError"

    def test_a_member_over_its_time_is_stopped_and_failed(self) -> None:
        _, summary = drain(make_ensemble("a", member_timeout=1e-9))
        failure = summary.results["a"].failure
        assert failure is not None and failure.kind is FailureKind.TIMEOUT


@pytest.mark.integration
class TestStop:
    """Members stop one by one through their handles, or all through the group."""

    @pytest.mark.parametrize("by", ["handle", "group", "id"])
    def test_one_running_member_stops_and_the_others_go_on(self, by: str) -> None:
        group = RunGroup(name="sweep")
        update: EnsembleUpdate | None = None
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.member == "a" and update.report is not None and update.report.step == 2:
                if by == "handle":
                    group.members()["a"].stop("enough")
                elif by == "group":
                    group.stop("enough", members=["a"])
                else:
                    bores.stop("enough", target="sweep/a")
        assert update is not None
        summary = update.summary
        assert (summary.stopped, summary.finished) == (("a",), ("b", "c"))
        result = summary.results["a"]
        assert result.reason == "enough"
        assert result.summary is not None and result.summary.steps == 2
        assert group.statuses()["a"] is RunStatus.STOPPED

    def test_a_member_stopped_before_its_turn_never_starts(self) -> None:
        group = RunGroup(name="sweep")
        update: EnsembleUpdate | None = None
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.event is EnsembleEvent.MEMBER_STARTED and update.member == "a":
                group.members()["b"].stop("not needed")
        assert update is not None
        assert update.summary.finished == ("a", "c")
        result = update.summary.results["b"]
        assert (result.status, result.reason) == (MemberState.STOPPED, "not needed")
        assert (result.attempts, result.summary) == (0, None)

    @pytest.mark.parametrize("by", ["target", "loop"])
    def test_stopping_the_group_stops_every_member(self, by: str) -> None:
        group = RunGroup(name="sweep")
        update: EnsembleUpdate | None = None
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.member == "b" and update.report is not None:
                # With no target it is the ensemble whose loop this is
                bores.stop("all", target=group if by == "target" else None)
        assert update is not None
        assert update.summary.finished == ("a",)
        assert update.summary.stopped == ("b", "c")
        assert summary_of(update.summary.results["b"]).steps == 1

    def test_a_group_stopped_beforehand_starts_nothing(self) -> None:
        group = RunGroup(name="sweep")
        group.stop("never mind")
        updates, summary = drain(make_ensemble("a", "b"), group=group)
        assert summary.stopped == ("a", "b")
        assert EnsembleEvent.MEMBER_STARTED not in {update.event for update in updates}

    def test_closing_the_generator_ends_the_running_member_and_tells_the_observers(self) -> None:
        recorder = Recorder()
        updates = run(make_ensemble("a", "b", name="closed"), observers=[recorder])
        next(update for update in updates if update.report is not None)
        assert bores.is_running(target="closed/a")
        updates.close()
        assert bores.active_runs() == ()
        ((summary, error),) = recorder.ends
        assert summary.stopped == ("a", "b")
        assert isinstance(error, GeneratorExit)

    def test_leaving_the_loop_early_inside_closing_stops_the_members_and_keeps_their_results(
        self,
    ) -> None:
        with contextlib.closing(run(make_ensemble("a", "b", name="left"))) as updates:
            for update in updates:
                if update.report is not None:
                    break
        assert bores.active_runs() == ()
        assert update.summary.stopped == ("a", "b")
        assert summary_of(update.summary.results["a"]).steps == 1


class TestSerialClose:
    """A serial member that is closed in the middle ends like one that a worker stopped."""

    def test_a_member_stopped_by_closing_has_its_time_and_its_report(self, tmp_path: Path) -> None:
        ensemble = make_ensemble("a", "b", output=EnsembleOutput(directory=tmp_path / "kv"))
        updates = run(ensemble)
        update = next(update for update in updates if update.report is not None)
        updates.close()
        result = update.summary.results["a"]
        assert result.status is MemberState.STOPPED
        assert result.summary is not None and result.summary.time > 0
        assert (tmp_path / "kv" / "members" / "a" / "report.json").stat().st_size > 0


class TestSerialRetry:
    """A serial member that fails in a way that is retried is announced as one in a worker is."""

    def test_the_retry_is_an_event_with_the_failure(self) -> None:
        options = SchedulerOptions(
            retries=1, backoff=0.0, retry_kinds=frozenset({FailureKind.BUILD})
        )
        ensemble = Ensemble([Member(id="a", case=fail_to_build)], scheduler_options=options)
        recorder = Recorder()
        updates, summary = drain(ensemble, observers=[recorder])
        (retried,) = [u for u in updates if u.event is EnsembleEvent.MEMBER_RETRIED]
        assert (retried.member, retried.attempt) == ("a", 2)
        assert (
            failure_of(retried).kind is FailureKind.BUILD
            and "no such case" in failure_of(retried).message
        )
        assert [(m, a) for m, a, _ in recorder.retries] == [("a", 2)]
        assert summary.results["a"].attempts == 2


class TestReservedNames:
    """Two ensembles of one name would give their members the same run ids."""

    def test_a_second_ensemble_of_a_name_is_refused_before_a_member_runs(self) -> None:
        first = run(make_ensemble("a", name="kv"))
        next(first)
        with pytest.raises(ValidationError, match="'kv"):
            next(run(make_ensemble("a", name="kv")))
        with pytest.raises(ValidationError, match="'kv' is already going"):
            next(run(make_ensemble("b", name="kv")))
        first.close()
        _, summary = drain(make_ensemble("a", name="kv"))
        assert summary.finished == ("a",)


@pytest.mark.integration
class TestMemory:
    def test_a_case_is_built_when_its_member_starts_and_dropped_when_it_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cases: list[weakref.ref[SimulationCase]] = []
        build = Member.build_case

        def build_and_watch(self: Member) -> SimulationCase:
            assert [case for case in cases if case() is not None] == []
            case = build(self)
            cases.append(weakref.ref(case))
            return case

        monkeypatch.setattr(Member, "build_case", build_and_watch)
        members = [build_case, build_failing_case, build_case]
        for update in run(members):
            if update.event is EnsembleEvent.MEMBER_STARTED:
                assert cases[-1]() is not None
            elif update.event is EnsembleEvent.MEMBER_ENDED:
                assert cases[-1]() is None
        assert len(cases) == len(members)


@pytest.mark.integration
class TestObservers:
    """Ensemble observers hear of every member, and members can have observers of their own."""

    def test_they_hear_start_progress_and_end_with_the_metrics(self) -> None:
        recorder = Recorder()
        metric = Metric(name="step", compute=compute_step)
        _, summary = drain(
            make_ensemble("a", "b", name="watched"), observers=[recorder], metrics=[metric]
        )
        for member in ("a", "b"):
            events = [event for id, event in recorder.events if id == member]
            steps = summary_of(summary.results[member]).steps
            assert events == ["start", *["progress"] * steps, "end"]
            reports = recorder.steps[member]
            assert [report.metrics["step"] for report in reports] == list(range(1, steps + 1))
            assert recorder.infos[member].metrics == (metric,)
            assert recorder.infos[member].run_id == f"watched/{member}"
        assert recorder.ends == [(summary, None)]

    def test_a_class_with_one_hook_needs_no_inheritance(self) -> None:
        class Ended:
            def __init__(self) -> None:
                self.members: list[str] = []

            def on_member_end(self, result: MemberResult) -> None:
                self.members.append(result.id)

        ended = Ended()
        drain(make_ensemble("a", "b"), observers=[ended])
        assert ended.members == ["a", "b"]

    def test_an_object_without_a_hook_is_refused_and_told_the_hooks(self) -> None:
        with pytest.raises(ValidationError, match="on_member_end"):
            run(make_ensemble("a"), observers=[typing.cast(typing.Any, HistoryObserver())])

    def test_a_class_with_every_hook_is_one(self) -> None:
        def ignore(*arguments: typing.Any) -> None:
            pass

        whole = type("Whole", (), dict.fromkeys(ENSEMBLE_HOOKS, ignore))
        part = type("Part", (), {"on_member_end": ignore})
        assert isinstance(whole(), EnsembleObserver)
        assert not isinstance(part(), EnsembleObserver)

    def test_one_that_raises_is_dropped_and_the_members_go_on(self) -> None:
        class Broken(Recorder):
            def on_member_start(self, member: str, info: RunInfo) -> None:
                raise RuntimeError("no screen")

        broken, recorder = Broken(), Recorder()
        _, summary = drain(make_ensemble("a", "b"), observers=[broken, recorder])
        assert summary.finished == ("a", "b")
        assert broken.events == []
        # It is told that it is over, once, so that it can let go of what it holds
        ((seen, error),) = broken.ends
        assert seen is summary and isinstance(error, RuntimeError)
        assert ("b", "end") in recorder.events

    def test_member_observers_are_made_for_each_member_and_see_every_step(self) -> None:
        histories: dict[str, HistoryObserver] = {}

        def make_observers(member: str) -> list[RunObserver]:
            histories[member] = HistoryObserver()
            return [histories[member]]

        _, summary = drain(
            make_ensemble("a", "b", progress_interval=1e9), member_observers=make_observers
        )
        assert {name: len(history.steps) for name, history in histories.items()} == {
            name: summary_of(result).steps for name, result in summary.results.items()
        }

    def test_the_progress_of_an_ensemble_leaves_out_the_wells_a_member_observer_has(self) -> None:
        histories: dict[str, HistoryObserver] = {}

        def make_observers(member: str) -> list[RunObserver]:
            histories[member] = HistoryObserver()
            return [histories[member]]

        recorder = Recorder()
        drain(make_ensemble("a"), observers=[recorder], member_observers=make_observers)
        assert any(step.wells for step in histories["a"].steps)
        assert recorder.steps["a"] and not any(step.wells for step in recorder.steps["a"])

    def test_a_member_observer_without_a_hook_fails_the_member_with_the_hooks(self) -> None:
        _, summary = drain(make_ensemble("a"), member_observers=lambda member: [object()])
        failure = summary.results["a"].failure
        assert failure is not None and "on_step_accepted" in failure.message

    @pytest.mark.parametrize("display", ["bar", "log", "panel"])
    def test_each_display_shows_how_the_members_ended(
        self,
        display: typing.Any,
        capfd: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("INFO", logger="bores.simulation.progress"):
            drain([build_case, fail_to_build], display=display)
        shown = capfd.readouterr().out + caplog.text
        assert "1 of 2 finished, 1 failed" in shown


class ScriptedExecutor:
    """Plays back the events of each attempt, as a pool of worker processes would send them."""

    worker_count: Integer = 2
    thread_count: Integer | None = 1
    memory_budget: Integer | None = None
    uses_pilot = False

    def __init__(self, script: dict[tuple[str, Integer], list[MemberEvent]]) -> None:
        self.script = script
        self.events: list[MemberEvent] = []
        self.launched: list[tuple[str, Integer]] = []
        self.launched_after: dict[str, Integer] = {}
        """How many events had been handed over when each member was launched."""
        self.event_count = 0
        self.is_closed = False

    def plan_for(self, *, members: typing.Sequence[Member]) -> None: ...

    def guard(self) -> typing.ContextManager[None]:
        return contextlib.nullcontext()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        self.jobs = jobs

    def launch(self, *, member_id: str, attempt: Integer, is_gated: Boolean = False) -> None:
        self.launched.append((member_id, attempt))
        self.launched_after[member_id] = self.event_count
        self.events.extend(self.script[member_id, attempt])

    def release(self, *, member_id: str) -> None: ...

    def request_stop(self, *, member_id: str, reason: str | None) -> None: ...

    def kill(self, *, member_id: str) -> None: ...

    def wait(self, *, timeout: Number | None) -> list[MemberEvent]:
        assert self.events or timeout is not None, "nothing would ever happen"
        self.event_count += bool(self.events)
        return [self.events.pop(0)] if self.events else []

    def wake(self) -> None: ...

    def close(self) -> list[MemberEvent]:
        self.is_closed = True
        return []


class BatchExecutor(ScriptedExecutor):
    """Hands over all it has at once, as a pool does when several workers spoke meanwhile."""

    def wait(self, *, timeout: Number | None) -> list[MemberEvent]:
        events, self.events = self.events, []
        assert events or timeout is not None, "nothing would ever happen"
        return events


class TestLeavingTheLoop:
    """A caller may leave the loop at any update, and what the members did by then counts."""

    def test_a_member_that_ended_in_the_same_batch_keeps_its_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        script: dict[tuple[str, Integer], list[MemberEvent]] = {
            ("a", 1): [
                MemberStarted(member_id="a", attempt=1, info=make_info()),
                make_progress(member="a", memory=1),
            ],
            ("b", 1): [
                MemberStarted(member_id="b", attempt=1, info=make_info()),
                MemberEnded(
                    member_id="b",
                    attempt=1,
                    status=MemberState.FINISHED,
                    summary=RunSummary(steps=7),
                ),
            ],
        }
        monkeypatch.setattr(
            ensemble_run, "build_executor", lambda **options: BatchExecutor(script)
        )
        ensemble = make_ensemble("a", "b", scheduler_options=SchedulerOptions(pilot=False))
        updates = run(ensemble)
        update = next(update for update in updates if update.report is not None)
        updates.close()
        summary = update.summary
        assert (summary.finished, summary.stopped) == (("b",), ("a",))
        result = summary.results["b"]
        assert result.summary is not None and result.summary.steps == 7


class TestExecutorEvents:
    """The loop follows whatever an executor reports, with several members at once."""

    @staticmethod
    def play(
        monkeypatch: pytest.MonkeyPatch,
        script: dict[tuple[str, Integer], list[MemberEvent]],
        pilot: bool = False,
        ensemble_options: typing.Mapping[str, typing.Any] | None = None,
        **options: typing.Any,
    ) -> tuple[ScriptedExecutor, list[EnsembleUpdate]]:
        executor = ScriptedExecutor(script)
        monkeypatch.setattr(ensemble_run, "build_executor", lambda **options: executor)
        ids = dict.fromkeys(member for member, _ in script)
        scheduler_options = SchedulerOptions(retries=1, backoff=0.0, pilot=pilot)
        updates = list(
            run(
                make_ensemble(
                    *ids, scheduler_options=scheduler_options, **(ensemble_options or {})
                ),
                **options,
            )
        )
        return executor, updates

    def test_a_crashed_worker_is_tried_again_under_the_same_handle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crash = MemberFailure(kind=FailureKind.CRASHED, message="exit code 3")
        summary = RunSummary(steps=7)
        group = RunGroup(name="crashing")
        executor, updates = self.play(
            monkeypatch,
            {
                ("a", 1): [
                    MemberStarted(member_id="a", attempt=1, info=make_info()),
                    MemberEnded(
                        member_id="a", attempt=1, status=MemberState.FAILED, failure=crash
                    ),
                ],
                ("a", 2): [
                    MemberStarted(member_id="a", attempt=2, info=make_info()),
                    MemberEnded(
                        member_id="a", attempt=2, status=MemberState.FINISHED, summary=summary
                    ),
                ],
            },
            group=group,
        )
        assert executor.launched == [("a", 1), ("a", 2)]
        assert executor.is_closed
        result = updates[-1].summary.results["a"]
        assert (result.status, result.attempts) == (MemberState.FINISHED, 2)
        assert result.failure is None
        handle = group.members()["a"]
        assert handle.status is RunStatus.COMPLETED
        assert handle.summary is not None and handle.summary.steps == 7

    def test_a_crashed_member_keeps_the_time_and_newton_iterations_it_had_reached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crash = MemberFailure(kind=FailureKind.CRASHED, message="exit code 3")
        script: dict[tuple[str, Integer], list[MemberEvent]] = {
            ("a", 1): [
                MemberStarted(member_id="a", attempt=1, info=make_info()),
                make_progress(member="a", memory=1, time=12.5, newton_iterations=9),
                MemberEnded(member_id="a", attempt=1, status=MemberState.FAILED, failure=crash),
            ]
        }
        executor = ScriptedExecutor(script)
        monkeypatch.setattr(ensemble_run, "build_executor", lambda **options: executor)
        options = SchedulerOptions(retries=0, pilot=False)
        updates = list(run(make_ensemble("a", scheduler_options=options)))
        summary = updates[-1].summary.results["a"].summary
        assert summary is not None
        assert (summary.steps, summary.time, summary.newton_iterations) == (1, 12.5, 9)

    def test_a_member_that_is_started_again_is_told_with_its_attempt_and_its_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crash = MemberFailure(kind=FailureKind.CRASHED, message="exit code 3")
        recorder = Recorder()
        _, updates = self.play(
            monkeypatch,
            {
                ("a", 1): [
                    MemberStarted(member_id="a", attempt=1, info=make_info()),
                    MemberEnded(
                        member_id="a", attempt=1, status=MemberState.FAILED, failure=crash
                    ),
                ],
                ("a", 2): [
                    MemberStarted(member_id="a", attempt=2, info=make_info()),
                    MemberEnded(member_id="a", attempt=2, status=MemberState.FINISHED),
                ],
            },
            observers=[recorder],
        )
        (retried,) = [u for u in updates if u.event is EnsembleEvent.MEMBER_RETRIED]
        assert (retried.member, retried.attempt, retried.result) == ("a", 2, None)
        assert retried.failure == crash
        assert recorder.retries == [("a", 2, crash)]
        order = [event for member, event in recorder.events if member == "a"]
        assert order == ["start", "retry", "start", "end"]

    def test_late_events_of_an_attempt_that_is_over_are_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ended = MemberEnded(member_id="a", attempt=1, status=MemberState.FINISHED)
        late = MemberStarted(member_id="a", attempt=1, info=make_info())
        other = MemberEnded(member_id="b", attempt=1, status=MemberState.FINISHED)
        _, updates = self.play(monkeypatch, {("a", 1): [ended, late, ended], ("b", 1): [other]})
        assert [(update.event, update.member) for update in updates] == [
            (EnsembleEvent.MEMBER_ENDED, "a"),
            (EnsembleEvent.MEMBER_ENDED, "b"),
            (EnsembleEvent.ENSEMBLE_ENDED, None),
        ]

    def test_an_unknown_size_is_learned_from_the_first_member_that_starts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Room for one large member at a time, or for several small ones
        monkeypatch.setattr(ScriptedExecutor, "memory_budget", 1000 * MEBIBYTE)
        info = attrs.evolve(make_info(), n_active_cells=50_000)
        end = {"status": MemberState.FINISHED, "attempt": 1}
        executor, _ = self.play(
            monkeypatch,
            {
                ("a", 1): [
                    MemberStarted(member_id="a", attempt=1, info=info),
                    make_progress(member="a", memory=700 * MEBIBYTE),
                    MemberEnded(member_id="a", **end),
                ],
                ("b", 1): [MemberEnded(member_id="b", **end)],
                ("c", 1): [MemberEnded(member_id="c", **end)],
            },
            pilot=True,
        )
        assert executor.launched_after == {"a": 0, "b": 3, "c": 4}


class TestMemoryTolerance:
    """How far a member goes over its memory before the measurement counts is a setting."""

    def test_it_defaults_to_the_constant(self) -> None:
        assert make_ensemble("a").memory_tolerance == MEMORY_TOLERANCE

    @pytest.mark.parametrize(
        ("tolerance", "is_counted"), [(1.1, True), (3.0, False)], ids=["tight", "loose"]
    )
    def test_it_decides_when_a_measurement_counts(
        self, tolerance: float, is_counted: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reported: list[Integer] = []
        monkeypatch.setattr(
            ensemble_run.Scheduler,
            "report_memory",
            lambda self, *, member_id, memory: reported.append(memory),
        )
        memory = int(2 * estimate_member_memory(cell_count=1))
        end = MemberEnded(member_id="a", attempt=1, status=MemberState.FINISHED)
        TestExecutorEvents.play(
            monkeypatch,
            {
                ("a", 1): [
                    MemberStarted(member_id="a", attempt=1, info=make_info()),
                    make_progress(member="a", memory=memory),
                    end,
                ]
            },
            ensemble_options={"memory_tolerance": tolerance},
        )
        assert reported == ([memory] if is_counted else [])

    @pytest.mark.parametrize("value", [0.99, 0, -1])
    def test_less_than_one_is_refused(self, value: float) -> None:
        with pytest.raises(ValidationError):
            make_ensemble("a", memory_tolerance=value)


def make_state_ensemble(*ids: str, directory: Path, **options: typing.Any) -> Ensemble:
    """An ensemble of like members that writes the states of each into `directory`."""
    states = options.pop("states", True)
    return make_ensemble(
        *ids, output=EnsembleOutput(directory=directory, states=states), **options
    )


def read_steps(result: MemberResult) -> tuple[int, ...]:
    """The steps of the states a member wrote."""
    return result.load_states().steps


@pytest.mark.integration
class TestStatesOfMembers:
    """A member writes the states a single run would yield into its own store."""

    @pytest.mark.parametrize("executor", ["serial", "process"])
    def test_every_member_has_its_states_and_the_loop_is_told_as_they_are_written(
        self, tmp_path: Path, executor: str
    ) -> None:
        ensemble = make_state_ensemble("a", "b", directory=tmp_path, executor=executor)
        updates, summary = drain(ensemble)
        expected = tuple(update.state.step for update in run_case(build_case(), yield_states=True))
        for result in summary.results.values():
            assert read_steps(result) == expected
            assert result.state_count == len(expected) and result.state_failures == 0
            assert result.states_file == "states.zarr"
        saved = [update for update in updates if update.event is EnsembleEvent.STATE_SAVED]
        assert {update.member for update in saved} == {"a", "b"}
        counts = [update.state_count for update in saved if update.member == "a"]
        assert counts == sorted(counts) and counts[-1] == len(expected)
        # What an update says is written can be read at once
        assert all(
            update.states is not None and update.states.count >= update.state_count
            for update in saved
        )

    def test_the_progress_of_a_member_counts_its_states(self, tmp_path: Path) -> None:
        recorder = Recorder()
        drain(make_state_ensemble("a", directory=tmp_path), observers=[recorder])
        assert recorder.progress_counts["a"][-1] > 0

    def test_nothing_is_written_unless_asked_for(self, tmp_path: Path) -> None:
        _, summary = drain(make_ensemble("a", output=EnsembleOutput(directory=tmp_path)))
        assert not list((tmp_path / "members" / "a").glob("states*"))
        with pytest.raises(ValidationError, match="wrote no states"):
            summary.results["a"].load_states()

    def test_states_need_a_results_directory(self) -> None:
        with pytest.raises(ValidationError, match="`directory`"):
            EnsembleOutput(states=True)

    @pytest.mark.parametrize(
        ("states", "expected"),
        [
            pytest.param(
                StateOutput(select=is_step_four), lambda steps: (4, steps[-1]), id="selected"
            ),
            pytest.param(
                StateOutput(save=keep_even_steps),
                lambda steps: tuple(step for step in steps if step % 2 == 0 or step == steps[-1]),
                id="saved",
            ),
            pytest.param({0, 3}, lambda steps: (0, 3, steps[-1]), id="steps"),
        ],
    )
    def test_the_states_asked_for_are_the_states_written(
        self,
        tmp_path: Path,
        states: typing.Any,
        expected: typing.Callable[[tuple[int, ...]], tuple[int, ...]],
    ) -> None:
        steps = tuple(update.state.step for update in run_case(build_case(), yield_states=True))
        _, summary = drain(make_state_ensemble("a", directory=tmp_path, states=states))
        assert read_steps(summary.results["a"]) == expected(steps)

    @pytest.mark.parametrize(
        ("builder", "output_dtype", "expected"),
        [
            (build_case, None, np.float64),
            (build_single_precision_case, None, np.float32),
            (build_case, "float32", np.float32),
        ],
        ids=["working-precision", "single-precision-member", "lowered"],
    )
    def test_the_states_have_the_precision_of_the_member_unless_a_dtype_lowers_it(
        self,
        tmp_path: Path,
        builder: typing.Callable[[], SimulationCase],
        output_dtype: str | None,
        expected: type,
    ) -> None:
        output = EnsembleOutput(
            directory=tmp_path, states=StateOutput(select={0}, dtype=output_dtype)
        )
        _, summary = drain(Ensemble([Member(id="a", case=builder)], output=output))
        state = summary.results["a"].load_states().load_latest()
        assert state.reservoir.pressure.dtype == expected

    def test_the_memory_planned_for_a_member_counts_the_states_it_holds(
        self, tmp_path: Path
    ) -> None:
        without = make_ensemble("a")
        with_states = make_state_ensemble("a", directory=tmp_path)
        assert with_states.planned_memory_per_cell > without.planned_memory_per_cell


@pytest.mark.integration
class TestStatesOfMembersThatEndEarly:
    """The states written before a member ended stay readable, whatever ended it."""

    def test_a_failed_member_keeps_its_states(self, tmp_path: Path) -> None:
        ensemble = Ensemble(
            [Member(id="a", case=build_failing_case)],
            output=EnsembleOutput(directory=tmp_path, states=True),
        )
        _, summary = drain(ensemble)
        result = summary.results["a"]
        assert result.status is MemberState.FAILED
        steps = read_steps(result)
        assert steps and steps[0] == 0
        assert result.state_count == len(steps)

    def test_a_stopped_member_keeps_its_states_and_the_last_is_where_it_stopped(
        self, tmp_path: Path
    ) -> None:
        group = RunGroup(name="sweep")
        update: EnsembleUpdate | None = None
        for update in run(make_state_ensemble("a", directory=tmp_path), group=group):
            if update.report is not None and update.report.step == 2:
                group.members()["a"].stop("enough")
        assert update is not None
        assert read_steps(update.summary.results["a"]) == (0, 1, 2)

    def test_a_member_that_ran_out_of_time_keeps_its_states(self, tmp_path: Path) -> None:
        _, summary = drain(make_state_ensemble("a", directory=tmp_path, member_timeout=1e-9))
        result = summary.results["a"]
        assert result.failure is not None and result.failure.kind is FailureKind.TIMEOUT
        assert read_steps(result)[0] == 0

    def test_a_member_whose_process_is_killed_keeps_what_it_wrote_and_resumes_from_nothing(
        self, tmp_path: Path
    ) -> None:
        def make(builder: typing.Callable[[], SimulationCase], *, resume: bool) -> Ensemble:
            return Ensemble(
                [Member(id="a", case=builder)],
                executor="process",
                scheduler_options=SchedulerOptions(retries=0),
                output=EnsembleOutput(directory=tmp_path, states=True, resume=resume),
            )

        _, killed = drain(make(build_killed_case, resume=False))
        result = killed.results["a"]
        assert result.failure is not None and result.failure.kind is FailureKind.CRASHED
        stored = result.load_states()
        steps = [state.step for state in stored]
        assert steps and steps == list(range(len(steps)))

        _, resumed = drain(make(build_case, resume=True))
        assert resumed.finished == ("a",)
        steps = read_steps(resumed.results["a"])
        assert steps == tuple(range(len(steps))) and len(steps) > 3


@pytest.mark.integration
class TestFailedWritesOfMembers:
    """`on_write_error` decides what the member does when a state cannot be written."""

    @staticmethod
    def make(directory: Path, **settings: typing.Any) -> Ensemble:
        output = StateOutput(validator=refuse_step_three, background_io=False, **settings)
        return make_state_ensemble("a", "b", directory=directory, states=output)

    def test_raise_fails_the_member_as_a_storage_failure_and_is_not_retried(
        self, tmp_path: Path
    ) -> None:
        _, summary = drain(self.make(tmp_path))
        result = summary.results["a"]
        failure = failure_of(result)
        assert (result.status, failure.kind) == (MemberState.FAILED, FailureKind.STORAGE)
        assert "step 3 is refused" in failure.message
        assert result.attempts == 1
        assert read_steps(result) == (0, 1, 2)

    def test_stop_ends_the_member_as_stopped_with_the_reason(self, tmp_path: Path) -> None:
        _, summary = drain(self.make(tmp_path, on_write_error="stop"))
        result = summary.results["a"]
        assert result.status is MemberState.STOPPED
        assert result.reason is not None and "step 3 is refused" in result.reason
        assert read_steps(result) == (0, 1, 2)

    def test_ignore_lets_the_member_finish_and_reports_the_failure_everywhere(
        self, tmp_path: Path
    ) -> None:
        recorder = Recorder()
        _, summary = drain(self.make(tmp_path, on_write_error="ignore"), observers=[recorder])
        result = summary.results["a"]
        assert result.status is MemberState.FINISHED
        assert result.state_failures == 1
        assert any("state writes failed" in warning for warning in result.warnings)
        assert 3 not in read_steps(result) and 4 in read_steps(result)
        assert recorder.progress_failures["a"][-1] == 1
        assert summary.as_dataframe().loc[0, "states"] == result.state_count

    def test_a_disk_that_fills_up_meanwhile_fails_the_member_with_a_storage_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The results directory had room when the ensemble started
        monkeypatch.setattr(
            state_writing,
            "shutil",
            types.SimpleNamespace(disk_usage=lambda path: types.SimpleNamespace(free=0)),
        )
        ensemble = Ensemble(
            [Member(id="a", case=build_case)],
            output=EnsembleOutput(directory=tmp_path, states=True),
        )
        _, summary = drain(ensemble)
        failure = failure_of(summary.results["a"])
        assert failure.kind is FailureKind.STORAGE and "must stay free" in failure.message
        assert summary.results["a"].state_count == 0

    def test_a_disk_that_cannot_hold_one_state_of_a_built_case_is_refused_before_launch(
        self, tmp_path: Path
    ) -> None:
        output = StateOutput(minimum_free_space=2**62)
        ensemble = Ensemble(
            [build_case()], output=EnsembleOutput(directory=tmp_path, states=output)
        )
        with pytest.raises(ValidationError, match="no state could be written"):
            drain(ensemble)
        assert not list(tmp_path.glob("members"))

    def test_a_failed_write_is_never_a_kind_of_failure_that_is_tried_again(self) -> None:
        assert FailureKind.STORAGE not in SchedulerOptions().retry_kinds
