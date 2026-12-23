"""Tests for `bores.simulation.ensemble.run`."""

import collections
import contextlib
import functools
import pickle
import typing
import weakref
from pathlib import Path

import attrs
import numpy as np
import pytest

import bores
import bores.simulation.ensemble.run as ensemble_run
from bores.deck import DeckFile
from bores.deck.keywords.base import ArrayKeyword
from bores.errors import EnsembleError, ValidationError
from bores.schedule.actions import EndRun
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import RunSummary
from bores.simulation.control import RunGroup, RunHandle, RunStatus
from bores.simulation.ensemble.displays import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.ensemble.resources.planning import (
    DEFAULT_MEMORY_FRACTION,
    MEBIBYTE,
    MEMORY_PER_CELL,
    SERIAL_ROW_LIMIT,
    WORKER_MEMORY_FLOOR,
    estimate_member_memory,
)
from bores.simulation.ensemble.run import (
    EXIT_TIMEOUT,
    GROWTH_LIMIT,
    HISTORY_FILE,
    LOW_MEMORY,
    MANIFEST_FILE,
    MEMORY_TOLERANCE,
    MESSAGE_CAUSES,
    REPORT_FILE,
    RESULT_FILE,
    DeckMember,
    Ensemble,
    EnsembleEvent,
    EnsembleOutput,
    EnsembleSummary,
    EnsembleUpdate,
    Member,
    MemberEnded,
    MemberEvent,
    MemberFailure,
    MemberJob,
    MemberProgressed,
    MemberResult,
    MemberStarted,
    count_active_cells,
    describe_error,
    estimate_memory,
)
from bores.simulation.ensemble.scheduler import FailureKind, MemberState, SchedulerOptions
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RunInfo, StepReport
from bores.simulation.run import run
from bores.types import Integer, Number, UnitSystem
from tests.factories import SPE1_DECK
from tests.simulation.factories import (
    DAYS,
    build_case,
    build_failing_case,
    compute_step,
    drain,
    fail_to_build,
    with_action,
)
from tests.solvers.factories import make_tiny_case


def make_ensemble(*ids: str, **options: typing.Any) -> Ensemble:
    """An ensemble of like members that reports every step."""
    options.setdefault("progress_interval", 0)
    return Ensemble([Member(id=id, case=build_case) for id in ids], **options)


def make_info() -> RunInfo:
    return RunInfo(
        simulation_time=DAYS, n_cells=1, n_active_cells=1, components=("oil",), precision="float64"
    )


def make_progress(*, member: str, memory: Integer) -> MemberProgressed:
    fields = {field.name: 0 for field in attrs.fields(StepReport)}
    report = StepReport(**{**fields, "step": 1, "wells": (), "metrics": {}})
    progress = MemberProgress(member=member, report=report)
    return MemberProgressed(member_id=member, attempt=1, progress=progress, memory=memory)


class Recorder(EnsembleObserver):
    """Keeps what it is told."""

    def __init__(self) -> None:
        self.info: EnsembleInfo | None = None
        self.events: list[tuple[str, str]] = []
        self.infos: dict[str, RunInfo] = {}
        self.steps: dict[str, list[StepReport]] = collections.defaultdict(list)
        self.ends: list[tuple[EnsembleSummary, BaseException | None]] = []

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        self.info = info

    def on_member_start(self, member: str, info: RunInfo) -> None:
        self.events.append((member, "start"))
        self.infos[member] = info

    def on_member_progress(self, progress: MemberProgress) -> None:
        self.events.append((progress.member, "progress"))
        self.steps[progress.member].append(progress.report)

    def on_member_end(self, result: MemberResult) -> None:
        self.events.append((result.id, "end"))

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        self.ends.append((summary, error))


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
        assert result.load_report().as_dataframe().equals(expected.report.as_dataframe())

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
        assert first.results["0"].summary.ledger == second.results["0"].summary.ledger

    def test_newton_options_reach_every_member(self) -> None:
        options = bores.NewtonOptions(maximum_newton_iterations=1)
        _, summary = drain([build_case, build_case], newton_options=options)
        assert summary.failed == ("0", "1")

    def test_a_member_ended_by_its_schedule_is_finished(self) -> None:
        case = with_action(case=build_case(), action=EndRun(reason="enough"))
        group = RunGroup(name="ended")
        _, summary = drain([case], group=group)
        assert summary.finished == ("0",)
        assert summary.results["0"].summary.stop_reason == "enough"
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
        order = [update.member for update in updates[:-1]]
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
        last = summary.results["a"].summary.steps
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
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.member == "a" and update.report is not None and update.report.step == 2:
                if by == "handle":
                    group.members()["a"].stop("enough")
                elif by == "group":
                    group.stop("enough", members=["a"])
                else:
                    bores.stop("enough", target="sweep/a")
        summary = update.summary
        assert (summary.stopped, summary.finished) == (("a",), ("b", "c"))
        result = summary.results["a"]
        assert result.reason == "enough"
        assert result.summary is not None and result.summary.steps == 2
        assert group.statuses()["a"] is RunStatus.STOPPED

    def test_a_member_stopped_before_its_turn_never_starts(self) -> None:
        group = RunGroup(name="sweep")
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.event is EnsembleEvent.MEMBER_STARTED and update.member == "a":
                group.members()["b"].stop("not needed")
        assert update.summary.finished == ("a", "c")
        result = update.summary.results["b"]
        assert (result.status, result.reason) == (MemberState.STOPPED, "not needed")
        assert (result.attempts, result.summary) == (0, None)

    @pytest.mark.parametrize("by", ["target", "loop"])
    def test_stopping_the_group_stops_every_member(self, by: str) -> None:
        group = RunGroup(name="sweep")
        for update in run(make_ensemble("a", "b", "c"), group=group):
            if update.member == "b" and update.report is not None:
                # With no target it is the ensemble whose loop this is
                bores.stop("all", target=group if by == "target" else None)
        assert update.summary.finished == ("a",)
        assert update.summary.stopped == ("b", "c")
        assert update.summary.results["b"].summary.steps == 1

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
class TestResults:
    """What an ensemble leaves on disk, and going on from it."""

    def test_a_second_run_takes_finished_members_from_the_directory(self, tmp_path: Path) -> None:
        built = []

        def build(*, name: str) -> SimulationCase:
            built.append(name)
            if name == "b" and len(built) < 4:
                raise RuntimeError("not the first time")
            return build_case()

        def make(*, resume: bool) -> Ensemble:
            return Ensemble(
                [Member(id=id, case=build, parameters={"name": id}) for id in ("a", "b", "c")],
                output=EnsembleOutput(directory=tmp_path / "results", resume=resume),
            )

        _, first = drain(make(resume=False))
        assert (first.finished, first.failed) == (("a", "c"), ("b",))
        recorder = Recorder()
        updates, second = drain(make(resume=True), observers=[recorder])
        assert built == ["a", "b", "c", "b"]
        assert second.finished == ("a", "b", "c")
        assert {update.member for update in updates} == {"b", None}
        assert recorder.info is not None and recorder.info.resumed_ids == ("a", "c")
        assert {id for id, result in second.results.items() if result.resumed} == {"a", "c"}
        assert second.results["a"].summary == first.results["a"].summary
        assert len(second.results["a"].load_report().records) > 0

    def test_a_finished_member_with_other_parameters_is_not_resumed(self, tmp_path: Path) -> None:
        def make(*, days: Number) -> Ensemble:
            return Ensemble(
                [Member(id="a", case=build_case, parameters={"days": days})],
                output=EnsembleOutput(directory=tmp_path, resume=True),
            )

        drain(make(days=5.0))
        with pytest.raises(ValidationError, match="other parameters"):
            drain(make(days=6.0))

    def test_a_directory_with_results_is_not_written_over(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path)
        drain(Ensemble([fail_to_build], output=output))
        with pytest.raises(ValidationError, match="resume=True"):
            drain(Ensemble([fail_to_build], output=output))

    def test_a_damaged_result_is_run_again(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        (tmp_path / "members" / "a" / "summary.json").write_text('{"format": 1, ')
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.finished == ("a",)
        assert not summary.results["a"].resumed

    def test_temporary_files_last_as_long_as_a_result(self) -> None:
        result = drain([build_case])[1].results["0"]
        assert len(result.load_report().records) > 0
        directory = result.directory
        del result
        assert not directory.exists()

    def test_the_history_is_that_of_an_observer_of_the_run(self) -> None:
        metric = Metric(name="twice", compute=compute_step, every=2)
        expected = HistoryObserver()
        list(run(build_case(), observers=[expected], metrics=[metric]))
        ensemble = Ensemble([build_case], output=EnsembleOutput(history=True))
        _, summary = drain(ensemble, metrics=[metric])
        history = summary.results["0"].load_history()
        for table in ("steps_table", "wells_table"):
            frame, other = getattr(history, table)(), getattr(expected, table)()
            columns = other.columns.difference(["wall_time"])
            assert frame[columns].equals(other[columns])
        assert "twice" in history.steps_table()
        assert history.info is not None and history.info.metrics == (metric,)
        assert history.summary_table().equals(expected.summary_table())

    def test_the_history_of_a_failed_member_has_its_steps_and_its_error(self) -> None:
        ensemble = Ensemble([build_failing_case], output=EnsembleOutput(history=True))
        _, summary = drain(ensemble)
        history = summary.results["0"].load_history()
        assert len(history.steps) == summary.results["0"].summary.steps > 0
        assert "the schedule broke" in str(history.error)

    def test_what_was_not_kept_is_an_error_that_says_so(self) -> None:
        _, summary = drain([build_case, fail_to_build])
        with pytest.raises(ValidationError, match="history=True"):
            summary.results["0"].load_history()
        with pytest.raises(ValidationError, match="no summary vectors"):
            summary.results["1"].load_report()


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
            steps = summary.results[member].summary.steps
            assert events == ["start", *["progress"] * steps, "end"]
            reports = recorder.steps[member]
            assert [report.metrics["step"] for report in reports] == list(range(1, steps + 1))
            assert recorder.infos[member].metrics == (metric,)
            assert recorder.infos[member].run_id == f"watched/{member}"
        assert recorder.ends == [(summary, None)]

    def test_one_that_raises_is_dropped_and_the_members_go_on(self) -> None:
        class Broken(Recorder):
            def on_member_start(self, member: str, info: RunInfo) -> None:
                raise RuntimeError("no screen")

        broken, recorder = Broken(), Recorder()
        _, summary = drain(make_ensemble("a", "b"), observers=[broken, recorder])
        assert summary.finished == ("a", "b")
        assert broken.events == [] and broken.ends == []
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
            name: result.summary.steps for name, result in summary.results.items()
        }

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

    def guard(self) -> typing.ContextManager[None]:
        return contextlib.nullcontext()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        self.jobs = jobs

    def launch(self, *, member_id: str, attempt: Integer) -> None:
        self.launched.append((member_id, attempt))
        self.launched_after[member_id] = self.event_count
        self.events.extend(self.script[member_id, attempt])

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
        monkeypatch.setattr(ensemble_run, "build_executor", lambda ensemble: executor)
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


class TestWorkerSettings:
    """The limits of worker processes are settings of the ensemble."""

    def test_they_default_to_the_constants(self) -> None:
        ensemble = make_ensemble("a")
        assert (ensemble.growth_limit, ensemble.low_memory, ensemble.exit_timeout) == (
            GROWTH_LIMIT,
            LOW_MEMORY,
            EXIT_TIMEOUT,
        )

    def test_the_memory_settings_default_to_the_constants(self) -> None:
        ensemble = make_ensemble("a")
        assert (
            ensemble.worker_memory_floor,
            ensemble.memory_per_cell,
            ensemble.serial_row_limit,
            ensemble.memory_fraction,
        ) == (WORKER_MEMORY_FLOOR, MEMORY_PER_CELL, SERIAL_ROW_LIMIT, DEFAULT_MEMORY_FRACTION)

    def test_the_estimate_of_a_member_follows_the_settings(self) -> None:
        member = Member(id="a", case=build_case())
        cells = count_active_cells(member.case)
        assert estimate_memory(member) == WORKER_MEMORY_FLOOR + MEMORY_PER_CELL * cells
        assert estimate_memory(member, worker_floor=10, memory_per_cell=2) == 10 + 2 * cells

    def test_the_scheduler_gets_the_estimates_of_the_ensembles_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[Integer] = []
        monkeypatch.setattr(
            ensemble_run.Scheduler,
            "set_default_memory",
            lambda self, *, memory: seen.append(memory),
        )
        drain(make_ensemble("a", worker_memory_floor=12345, memory_per_cell=0))
        assert seen[0] == 12345

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            ("worker_memory_floor", 0),
            ("memory_per_cell", -1),
            ("serial_row_limit", -1),
            ("memory_fraction", 0),
            ("memory_fraction", 1.1),
            ("growth_limit", 0.9),
            ("low_memory", -1),
            ("exit_timeout", 0),
            ("exit_timeout", -1.0),
        ],
    )
    def test_a_value_out_of_range_is_refused(self, setting: str, value: Number) -> None:
        with pytest.raises(ValidationError, match=setting):
            make_ensemble("a", **{setting: value})


class TestMessageCauses:
    """How many causes a failure message takes in is a setting."""

    @staticmethod
    def chain(*, length: int) -> Exception:
        error: Exception | None = None
        for index in range(length):
            try:
                raise ValueError(f"error {index}") from error
            except ValueError as raised:
                error = raised
        assert error is not None
        return error

    def test_it_defaults_to_the_constant(self) -> None:
        assert make_ensemble("a").message_causes == MESSAGE_CAUSES

    @pytest.mark.parametrize("causes", [1, 2, MESSAGE_CAUSES, 8])
    def test_it_limits_the_errors_in_the_message(self, causes: int) -> None:
        error = self.chain(length=10)
        failure = describe_error(error=error, kind=FailureKind.SIMULATION, message_causes=causes)
        assert failure.message.count("Caused by") == causes - 1

    def test_the_default_is_the_constant(self) -> None:
        failure = describe_error(error=self.chain(length=10), kind=FailureKind.SIMULATION)
        assert failure.message.count("Caused by") == MESSAGE_CAUSES - 1

    def test_a_member_fails_with_the_ensembles_limit(self) -> None:
        ensemble = make_ensemble("a", message_causes=1)
        ensemble = attrs.evolve(ensemble, members=(Member(id="a", case=fail_to_build),))
        _, summary = drain(ensemble)
        failure = summary.results["a"].failure
        assert failure is not None and "Caused by" not in failure.message

    def test_zero_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            make_ensemble("a", message_causes=0)


@pytest.mark.integration
class TestResultFileNames:
    """The names of the files of a results directory are settings, kept in the manifest."""

    NAMES: typing.ClassVar[dict[str, str]] = {
        "manifest_file": "index.json",
        "result_file": "ended.json",
        "report_file": "vectors.json",
        "history_file": "steps.jsonl",
    }

    def test_they_default_to_the_constants(self) -> None:
        output = EnsembleOutput()
        assert (
            output.manifest_file,
            output.result_file,
            output.report_file,
            output.history_file,
        ) == (MANIFEST_FILE, RESULT_FILE, REPORT_FILE, HISTORY_FILE)

    def test_the_files_have_the_names_and_are_read_back(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        _, summary = drain(make_ensemble("a", output=output))
        member = tmp_path / "members" / "a"
        assert (tmp_path / "index.json").exists()
        assert {path.name for path in member.iterdir()} == {
            "ended.json",
            "vectors.json",
            "steps.jsonl",
        }
        result = summary.results["a"]
        assert len(result.load_report().records) > 0
        assert len(result.load_history().steps_table()) > 0

    def test_a_directory_written_with_other_names_resumes(self, tmp_path: Path) -> None:
        written = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        drain(make_ensemble("a", output=written))
        # The resume names the manifest only: the rest is in it
        resumed = EnsembleOutput(
            directory=tmp_path, resume=True, history=True, manifest_file="index.json"
        )
        _, summary = drain(make_ensemble("a", "b", output=resumed))
        assert summary.results["a"].resumed
        assert not summary.results["b"].resumed
        assert len(summary.results["a"].load_report().records) > 0
        assert len(summary.results["a"].load_history().steps_table()) > 0
        assert (tmp_path / "members" / "b" / "ended.json").exists()
        assert not (tmp_path / "members" / "b" / RESULT_FILE).exists()

    @pytest.mark.parametrize(
        ("setting", "name"),
        [
            ("manifest_file", ""),
            ("result_file", ""),
            ("report_file", "sub/report.json"),
            ("history_file", "sub\\history.jsonl"),
            ("result_file", ".."),
            ("report_file", MANIFEST_FILE),
            ("history_file", RESULT_FILE),
        ],
    )
    def test_a_name_that_is_not_a_file_name_or_is_taken_is_refused(
        self, setting: str, name: str
    ) -> None:
        with pytest.raises(ValidationError):
            EnsembleOutput(**{setting: name})

    @pytest.mark.parametrize(
        "executor", ["serial", pytest.param("process", marks=pytest.mark.slow)]
    )
    def test_both_executors_write_the_names(self, executor: str, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        _, summary = drain(make_ensemble("a", output=output, executor=executor, worker_count=1))
        assert summary.finished == ("a",)
        assert (tmp_path / "members" / "a" / "steps.jsonl").exists()
        assert len(summary.results["a"].load_report().records) > 0


class TestErrorChain:
    """What an error comes down to is found however it is linked."""

    @pytest.mark.parametrize("is_named", [True, False], ids=["cause", "context"])
    def test_a_lack_of_memory_two_errors_deep_decides_the_kind(self, is_named: bool) -> None:
        try:
            try:
                try:
                    raise MemoryError
                except MemoryError:
                    raise ValueError("while cleaning up") from (KeyError() if is_named else None)
            except ValueError as error:
                raise RuntimeError("cannot load") from (error if is_named else None)
        except RuntimeError as error:
            failure = describe_error(error=error, kind=FailureKind.BUILD)
        assert failure.kind is FailureKind.OUT_OF_MEMORY
        assert failure.error_type == "RuntimeError"


@pytest.mark.integration
class TestDeckMember:
    """A member as a deck and changes to it."""

    @pytest.fixture(scope="class")
    def deck_file(self) -> DeckFile:
        return DeckFile(SPE1_DECK, encoding="utf-8", unit_system=UnitSystem.FIELD)

    @pytest.mark.parametrize("source", ["path", "text", "deck file"])
    def test_it_builds_the_case_of_the_deck_with_the_changes(
        self, source: str, deck_file: DeckFile
    ) -> None:
        sources = {"path": SPE1_DECK, "text": SPE1_DECK.read_text(), "deck file": deck_file}
        member = DeckMember(
            deck=sources[source],
            encoding="utf-8" if source == "path" else None,
            title="from the deck",
            temperature=200.0,
            options={"load_summary": False},
            changes={"output_dtype": np.float32},
        )
        case = member.build()
        assert case.title == "from the deck"
        assert case.output_dtype == np.float32
        expected = SimulationCase.from_deck(deck_file, temperature=200.0)
        np.testing.assert_array_equal(case.initial_state.pressure, expected.initial_state.pressure)

    def test_a_pickle_of_a_parsed_deck_names_its_file(self, deck_file: DeckFile) -> None:
        member = DeckMember(deck=deck_file, temperature=200.0, changes={"title": "changed"})
        copy = pickle.loads(pickle.dumps(member))
        assert copy.deck == SPE1_DECK.resolve()
        assert (copy.encoding, copy.unit_system) == ("utf-8", UnitSystem.FIELD)
        assert (copy.temperature, copy.changes) == (200.0, {"title": "changed"})

    def test_a_parsed_deck_that_could_not_be_read_again_is_not_pickled(self) -> None:
        text = DeckFile(SPE1_DECK.read_text(), unit_system=UnitSystem.FIELD)
        with pytest.raises(ValidationError, match="parsed from text"):
            pickle.dumps(DeckMember(deck=text))
        custom = DeckFile(SPE1_DECK, encoding="utf-8")
        custom.add_keywords(ArrayKeyword("MYARRAY"))
        with pytest.raises(ValidationError, match="MYARRAY"):
            pickle.dumps(DeckMember(deck=custom))

    def test_settings_of_the_parser_are_refused_for_a_parsed_deck(
        self, deck_file: DeckFile
    ) -> None:
        with pytest.raises(ValidationError, match="encoding, strict"):
            DeckMember(deck=deck_file, encoding="utf-8", strict=True)


class TestMemberJobPickles:
    """A job can be sent to a worker process."""

    def test_a_job_with_a_function_and_metrics_comes_back(self, tmp_path: Path) -> None:
        job = MemberJob(
            member_id="a",
            run_id="sweep/a",
            member=Member(id="a", case=build_case, parameters={"days": 3.0}),
            directory=tmp_path,
            metrics=(bores.process_rss, Metric(name="step", compute=compute_step)),
        )
        copy = pickle.loads(pickle.dumps(job))
        assert copy.metrics == job.metrics
        assert (copy.member.case, copy.member.parameters) == (build_case, {"days": 3.0})
        assert (copy.run_id, copy.directory) == (job.run_id, job.directory)


class TestEnsembleChecks:
    """What makes no sense is refused before anything runs."""

    def test_members_without_an_id_are_numbered(self) -> None:
        ensemble = Ensemble([build_case, Member(id="named", case=build_case), "deck.DATA"])
        assert ensemble.member_ids == ("0", "named", "2")

    @pytest.mark.parametrize(
        ("members", "message"),
        [
            ([], "at least one"),
            ("deck.DATA", "Put it in a list"),
            (4, "Put it in a list"),
            ([4], "must be a `SimulationCase`"),
            ([Member(id="a", case=build_case), Member(id="A", case=build_case)], "unique"),
            ([Member(id="1", case=build_case), build_case], "unique"),
        ],
    )
    def test_wrong_members_are_refused(self, members: typing.Any, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            Ensemble(members)

    @pytest.mark.parametrize("id", ["", "a/b", "..", ".hidden", "-x", "a b", "end."])
    def test_an_id_that_cannot_name_a_directory_is_refused(self, id: str) -> None:
        with pytest.raises(ValidationError, match="not valid"):
            Member(id=id, case=build_case)

    def test_resuming_needs_a_directory(self) -> None:
        with pytest.raises(ValidationError, match="directory"):
            EnsembleOutput(resume=True)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"yield_states": True}, "yields no states"),
            ({"handle": RunHandle()}, "group"),
            ({"observers": [HistoryObserver()]}, "member_observers"),
            ({"display": "chart"}, "display"),
            (
                {"metrics": [Metric(name="same", compute=compute_step)] * 2},
                "Metric names must be unique",
            ),
        ],
    )
    def test_arguments_an_ensemble_cannot_use_are_refused(
        self, options: dict[str, typing.Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            run([build_case], **options)

    @pytest.mark.parametrize(
        "options",
        [
            {"group": RunGroup()},
            {"member_observers": functools.partial(list)},
            {"observers": [EnsembleObserver()]},
        ],
    )
    def test_arguments_for_an_ensemble_are_refused_for_one_case(
        self, options: dict[str, typing.Any]
    ) -> None:
        case, _, _ = make_tiny_case(name="three_phase")
        with pytest.raises(ValidationError):
            run(case, **options)


class TestEnsembleSummary:
    def test_a_parameter_named_like_a_column_is_prefixed(self, tmp_path: Path) -> None:
        result = MemberResult(
            id="a",
            status=MemberState.FINISHED,
            parameters={"time": 3, "rate": 4},
            directory=tmp_path,
        )
        summary = EnsembleSummary(name="e", member_ids=("a",), results_by_id={"a": result})
        (row,) = summary.as_dataframe().to_dict(orient="records")
        assert (row["parameter_time"], row["rate"], row["time"]) == (3, 4, 0.0)

    def test_results_are_in_the_order_of_the_members_whatever_ended_first(
        self, tmp_path: Path
    ) -> None:
        results = {
            id: MemberResult(id=id, status=MemberState.FINISHED, directory=tmp_path)
            for id in ("b", "a")
        }
        summary = EnsembleSummary(name="e", member_ids=("a", "b"), results_by_id=results)
        assert list(summary.results) == ["a", "b"]
        assert summary.finished == ("a", "b")
