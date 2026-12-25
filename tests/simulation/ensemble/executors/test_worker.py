"""Tests for `bores.simulation.ensemble.executors.worker`."""

import gc
import multiprocessing
import pickle
import signal
import threading
import types
import typing
import weakref
from pathlib import Path

import attrs
import pytest

import bores.simulation.ensemble.executors.worker as worker_module
from bores.simulation.case.results import RunSummary
from bores.simulation.control import DEFAULT_STOP_REASON
from bores.simulation.ensemble.base import LOW_MEMORY
from bores.simulation.ensemble.executors.attempts import AttemptHandle
from bores.simulation.ensemble.executors.base import MemberEnded, MemberProgressed, MemberStarted
from bores.simulation.ensemble.executors.worker import (
    AssignmentReceiver,
    EventSender,
    MemberReport,
    OutputForwarder,
    ReleaseRequest,
    RunAssignment,
    StopRequest,
    WorkerMessage,
    WorkerOutput,
    WorkerProcess,
    WorkerReady,
    classify_exit,
    exceeds_baseline,
    ignore_interrupts,
    leave_on_sigterm,
    load_job,
    name_worker,
    run_assignment,
)
from bores.simulation.ensemble.observers import MemberProgress
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.reports import RunInfo, StepReport
from bores.types import Integer
from tests.simulation.ensemble.executors.factories import PLENTY, posix_only

LONG = 1e6
"""A grace period no test lives to see the end of. A receiver ends its process after it."""


class SlowConnection:
    """A pipe whose other end takes nothing until it is released."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()
        self.received: list[WorkerMessage] = []

    def send_bytes(self, content: typing.Any) -> None:
        self.entered.set()
        assert self.released.wait(timeout=60.0)
        self.received.append(pickle.loads(content))


class ClosedConnection:
    """A pipe whose other end is gone."""

    def send_bytes(self, content: typing.Any) -> None:
        raise BrokenPipeError


def make_started() -> MemberStarted:
    info = RunInfo(
        simulation_time=1.0, n_cells=1, n_active_cells=1, components=("oil",), precision="float64"
    )
    return MemberStarted(member_id="a", attempt=1, info=info)


def make_progress(*, step: Integer) -> MemberProgressed:
    fields = {field.name: 0 for field in attrs.fields(StepReport)}
    report = StepReport(**{**fields, "step": step, "wells": (), "metrics": {}})
    return MemberProgressed(
        member_id="a", attempt=1, progress=MemberProgress(member="a", report=report)
    )


def make_report() -> MemberReport:
    ended = MemberEnded(member_id="a", attempt=1, status=MemberState.FINISHED)
    return MemberReport(ended=ended, memory=1)


class TestEventSender:
    """Posting never waits, and only progress is ever left out."""

    def test_a_slow_parent_gets_the_latest_progress_and_every_other_event(self) -> None:
        connection = SlowConnection()
        sender = EventSender(connection=typing.cast("typing.Any", connection))
        sender.post(make_started())
        assert connection.entered.wait(timeout=60.0)
        for step in range(1, 1001):
            sender.post(make_progress(step=step))
        sender.post(make_report())
        sender.post(make_started())
        sender.post(make_progress(step=1))
        connection.released.set()
        sender.close()

        steps = [
            message.progress.report.step
            for message in connection.received
            if isinstance(message, MemberProgressed)
        ]
        assert steps == [1000, 1]
        assert [type(message) for message in connection.received] == [
            MemberStarted,
            MemberProgressed,
            MemberReport,
            MemberStarted,
            MemberProgressed,
        ]

    def test_a_parent_that_is_gone_does_not_hold_up_the_end(self) -> None:
        sender = EventSender(connection=typing.cast("typing.Any", ClosedConnection()))
        sender.post(make_started())
        sender.post(make_report())
        sender.close()


class RecordingSender:
    """Keeps what is posted."""

    def __init__(self) -> None:
        self.messages: list[WorkerMessage] = []

    def post(self, message: WorkerMessage) -> None:
        self.messages.append(message)


class TestOutputForwarder:
    def make(self, stream: str = "stderr") -> tuple[OutputForwarder, RecordingSender]:
        sender = RecordingSender()
        return OutputForwarder(sender=typing.cast("typing.Any", sender), stream=stream), sender

    def test_whole_lines_are_sent_and_the_rest_waits_for_its_line_feed(self) -> None:
        forwarder, sender = self.make()
        forwarder.write("warning one\nwarning ")
        assert sender.messages == [WorkerOutput(stream="stderr", text="warning one\n")]
        forwarder.write("two\n")
        assert sender.messages[-1] == WorkerOutput(stream="stderr", text="warning two\n")

    def test_a_line_that_is_not_ended_is_sent_when_it_is_flushed(self) -> None:
        forwarder, sender = self.make(stream="stdout")
        forwarder.write("no line feed")
        assert sender.messages == []
        forwarder.flush()
        assert sender.messages == [WorkerOutput(stream="stdout", text="no line feed\n")]

    def test_it_is_no_terminal(self) -> None:
        forwarder, _ = self.make()
        assert not forwarder.isatty()

    def test_a_sender_that_fails_does_not_fail_the_writer(self) -> None:
        forwarder = OutputForwarder(
            sender=typing.cast("typing.Any", types.SimpleNamespace(post=lambda message: 1 / 0)),
            stream="stderr",
        )
        assert forwarder.write("text\n") == 5


class TestAssignmentReceiver:
    """A stop finds its member, whatever the worker is doing."""

    @staticmethod
    def receive(
        *messages: RunAssignment | StopRequest,
    ) -> list[tuple[RunAssignment, AttemptHandle]]:
        """What a receiver makes of these messages and the end of the pipe."""
        reader, writer = multiprocessing.Pipe(duplex=False)
        for message in messages:
            writer.send(message)
        writer.close()
        receiver = AssignmentReceiver(connection=reader, grace=LONG)
        return list(iter(receiver.take, None))

    @staticmethod
    def assign(member_id: str) -> RunAssignment:
        return RunAssignment(
            member_id=member_id, run_id=f"e/{member_id}", attempt=1, path=Path("unused")
        )

    def test_a_stop_right_after_the_assignment_reaches_the_run_before_it_starts(self) -> None:
        ((assignment, handle),) = self.receive(
            self.assign("a"), StopRequest(member_id="a", reason="enough")
        )
        assert (assignment.member_id, handle.id) == ("a", "e/a")
        assert (handle.stop_requested, handle.reason) == (True, "enough")

    def test_a_late_stop_for_an_earlier_member_is_ignored(self) -> None:
        *_, (_, handle) = self.receive(
            self.assign("a"), self.assign("b"), StopRequest(member_id="a", reason="late")
        )
        assert handle.reason != "late"

    def test_a_member_that_has_ended_is_let_go_and_a_late_stop_finds_nothing(self) -> None:
        reader, writer = multiprocessing.Pipe(duplex=False)
        receiver = AssignmentReceiver(connection=reader, grace=LONG)
        writer.send(self.assign("a"))
        taken = receiver.take()
        assert taken is not None
        handle = taken[1]
        summary = RunSummary()
        handle.start(summary=summary)
        reference = weakref.ref(summary)
        receiver.finish()
        writer.send(StopRequest(member_id="a", reason="late"))
        writer.send(self.assign("b"))
        taken = receiver.take()
        assert taken is not None and taken[0].member_id == "b"
        assert not handle.stop_requested
        del summary, handle, taken
        gc.collect()
        assert reference() is None

    def test_a_gated_member_is_held_until_it_is_released(self) -> None:
        gated = attrs.evolve(self.assign("a"), is_gated=True)
        ((_, held),) = self.receive(gated)
        assert not held.gate.is_set()
        reader, writer = multiprocessing.Pipe(duplex=False)
        receiver = AssignmentReceiver(connection=reader, grace=LONG)
        writer.send(gated)
        taken = receiver.take()
        assert taken is not None and not taken[1].gate.is_set()
        writer.send(ReleaseRequest(member_id="b"))
        writer.send(ReleaseRequest(member_id="a"))
        assert taken[1].gate.wait(timeout=30.0)
        assert not taken[1].stop_requested

    def test_a_member_that_is_not_gated_is_not_held(self) -> None:
        ((_, handle),) = self.receive(self.assign("a"))
        assert handle.gate.is_set()

    def test_the_end_of_the_pipe_stops_the_run(self) -> None:
        ((_, handle),) = self.receive(self.assign("a"))
        # The end of the work is told before the run is stopped
        stopped = threading.Event()
        handle.set_stop_callback(lambda reason: stopped.set())
        assert stopped.wait(timeout=60.0)
        assert handle.reason not in (None, DEFAULT_STOP_REASON)


class TestLeavingEarly:
    """A SIGTERM ends a worker's member after its step, and then the worker."""

    def test_the_member_stops_and_no_other_is_taken(self) -> None:
        reader, writer = multiprocessing.Pipe(duplex=False)
        receiver = AssignmentReceiver(connection=reader, grace=LONG)
        writer.send(TestAssignmentReceiver.assign("a"))
        taken = receiver.take()
        assert taken is not None
        assert not receiver.is_leaving
        receiver.leave("time to go")
        writer.send(TestAssignmentReceiver.assign("b"))
        assert (taken[1].stop_requested, taken[1].reason) == (True, "time to go")
        assert receiver.is_leaving
        assert receiver.take() is None

    @posix_only
    def test_sigterm_is_what_makes_it_leave(self) -> None:
        reader, writer = multiprocessing.Pipe(duplex=False)
        receiver = AssignmentReceiver(connection=reader, grace=LONG)
        before = signal.getsignal(signal.SIGTERM)
        try:
            leave_on_sigterm(receiver)
            signal.raise_signal(signal.SIGTERM)
        finally:
            signal.signal(signal.SIGTERM, before)
        assert receiver.is_leaving
        writer.close()


class InterruptedConnection:
    """A pipe with one message whose reading a Ctrl-C ends the first time, as on Windows."""

    def __init__(self) -> None:
        self.answers: list[bool | Exception] = [InterruptedError(), True, False]

    def poll(self) -> bool:
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def recv(self) -> WorkerMessage:
        return WorkerReady()


class TestWorkerProcess:
    def test_a_ctrl_c_while_its_messages_are_read_does_not_end_it(self) -> None:
        worker = WorkerProcess.__new__(WorkerProcess)
        worker.has_ended = False
        worker.outbox = typing.cast("typing.Any", InterruptedConnection())
        assert worker.read() == [WorkerReady()]
        assert not worker.has_ended

    def test_a_process_that_outlives_its_kill_is_left_and_told_of(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        waits: list[float | None] = []
        pipe = types.SimpleNamespace(close=lambda: None)
        worker = WorkerProcess.__new__(WorkerProcess)
        worker.inbox = worker.outbox = typing.cast("typing.Any", pipe)
        worker.process = typing.cast(
            "typing.Any",
            types.SimpleNamespace(
                name="kv-worker-1",
                pid=7,
                exitcode=None,
                is_alive=lambda: True,
                kill=lambda: None,
                join=lambda timeout=None: waits.append(timeout),
            ),
        )
        assert worker.end(timeout=0) is None
        assert None not in waits
        assert "kv-worker-1" in caplog.text


@posix_only
class TestIgnoreInterrupts:
    def test_a_worker_leaves_ctrl_c_and_ctrl_break_to_its_parent(
        self, ctrl_break: signal.Signals
    ) -> None:
        before = {number: signal.getsignal(number) for number in (signal.SIGINT, ctrl_break)}
        try:
            ignore_interrupts()
            assert {signal.getsignal(number) for number in before} == {signal.SIG_IGN}
        finally:
            for number, handler in before.items():
                signal.signal(number, handler)


class TestLoadJob:
    def test_a_file_that_cannot_be_removed_does_not_matter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "1.pickle"
        path.write_bytes(pickle.dumps("job"))

        def refuse(self: Path, missing_ok: bool = False) -> None:
            raise PermissionError("in use")

        monkeypatch.setattr(Path, "unlink", refuse)
        assert load_job(path) == "job"


class TestRunAssignment:
    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (
                b"cbores.simulation.ensemble.executors.worker\nno_such_function\n.",
                "top level of a module",
            ),
            (b"cno_such_module\nfunction\n.", "top level of a module"),
            (b"not a pickle", ""),
        ],
        ids=["no function", "no module", "damaged"],
    )
    def test_a_job_that_cannot_be_read_is_a_build_failure(
        self, content: bytes, message: str, tmp_path: Path
    ) -> None:
        path = tmp_path / "1.pickle"
        path.write_bytes(content)
        connection = SlowConnection()
        ended = run_assignment(
            assignment=RunAssignment(member_id="a", run_id="e/a", attempt=2, path=path),
            handle=AttemptHandle(id="e/a"),
            sender=EventSender(connection=typing.cast("typing.Any", connection)),
        )
        assert (ended.member_id, ended.attempt) == ("a", 2)
        assert ended.status is MemberState.FAILED
        assert ended.failure is not None and ended.failure.kind is FailureKind.BUILD
        assert message in ended.failure.message
        assert not path.exists()

    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (SystemExit("bye"), FailureKind.BUILD),
            (RuntimeError("no"), FailureKind.BUILD),
            (MemoryError(), FailureKind.OUT_OF_MEMORY),
        ],
    )
    def test_whatever_a_member_raises_is_its_failure_and_not_the_workers_end(
        self, error: BaseException, kind: FailureKind, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def execute(**options: typing.Any) -> typing.Iterator[tuple]:
            raise error
            yield ()

        monkeypatch.setattr(worker_module, "load_job", lambda path: None)
        monkeypatch.setattr(worker_module, "execute_member", execute)
        ended = run_assignment(
            assignment=TestAssignmentReceiver.assign("a"),
            handle=AttemptHandle(id="e/a"),
            sender=typing.cast("typing.Any", None),
        )
        assert ended.status is MemberState.FAILED
        assert ended.failure is not None and ended.failure.kind is kind
        assert ended.failure.error_type == type(error).__name__


class TestClassifyExit:
    """A death that a lack of memory can cause counts as one only when there was little."""

    @pytest.mark.parametrize("exit_code", [-9, -6, -11])
    @pytest.mark.parametrize(
        ("memory", "kind"),
        [
            (100 * MEBIBYTE, FailureKind.OUT_OF_MEMORY),
            (-5, FailureKind.OUT_OF_MEMORY),
            (PLENTY, FailureKind.CRASHED),
        ],
    )
    def test_a_kill_an_abort_and_a_segfault_depend_on_the_memory(
        self, exit_code: Integer, memory: Integer, kind: FailureKind
    ) -> None:
        found, message = classify_exit(
            exit_code=exit_code, memory_available=memory, platform="linux"
        )
        assert found is kind
        assert signal.Signals(-exit_code).name in message

    @pytest.mark.parametrize("exit_code", [0, 3, -15, -120, None])
    def test_other_exits_are_crashes_whatever_the_memory(self, exit_code: Integer | None) -> None:
        kind, message = classify_exit(exit_code=exit_code, memory_available=0, platform="linux")
        assert kind is FailureKind.CRASHED
        assert str(exit_code) in message

    @pytest.mark.parametrize(
        ("exit_code", "memory", "kind"),
        [
            (0xC0000017, PLENTY, FailureKind.OUT_OF_MEMORY),
            (0xC000012D, PLENTY, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, 0, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, PLENTY, FailureKind.CRASHED),
            (0xC00000FD, 0, FailureKind.OUT_OF_MEMORY),
            (0xC0000409, 0, FailureKind.OUT_OF_MEMORY),
            (3, 0, FailureKind.OUT_OF_MEMORY),
            (3, PLENTY, FailureKind.CRASHED),
            # Ended by the task manager, by `taskkill` and by `Process.kill`
            (1, 0, FailureKind.CRASHED),
            (-15, 0, FailureKind.CRASHED),
            (0xC000013A, 0, FailureKind.CRASHED),
            (None, 0, FailureKind.CRASHED),
        ],
    )
    def test_windows_has_codes_of_its_own(
        self, exit_code: Integer | None, memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(exit_code=exit_code, memory_available=memory, platform="win32")
        assert found is kind

    def test_a_windows_code_is_named_and_shown_as_it_is_looked_up(self) -> None:
        _, message = classify_exit(exit_code=0xC0000005, memory_available=PLENTY, platform="win32")
        assert "3221225477 (0xC0000005, access violation)" in message


class TestLowMemory:
    @pytest.mark.parametrize(
        ("low_memory", "kind"),
        [(1000, FailureKind.OUT_OF_MEMORY), (10, FailureKind.CRASHED)],
    )
    def test_the_level_decides_when_a_kill_is_put_down_to_memory(
        self, low_memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(
            exit_code=-9, memory_available=100, platform="linux", low_memory=low_memory
        )
        assert found is kind

    def test_it_defaults_to_the_constant(self) -> None:
        below, above = LOW_MEMORY - 1, LOW_MEMORY
        assert classify_exit(exit_code=-9, memory_available=below, platform="linux")[0] is (
            FailureKind.OUT_OF_MEMORY
        )
        assert classify_exit(exit_code=-9, memory_available=above, platform="linux")[0] is (
            FailureKind.CRASHED
        )


class TestNameWorker:
    @pytest.mark.parametrize(
        ("ensemble_name", "expected"),
        [
            ("kv", "kv-worker-3"),
            (None, "bores-worker-3"),
            ("", "bores-worker-3"),
            ("x" * 200, "x" * 40 + "-worker-3"),
        ],
    )
    def test_it_has_the_ensemble_and_the_number(
        self, ensemble_name: str | None, expected: str
    ) -> None:
        assert name_worker(ensemble_name=ensemble_name, number=3) == expected


class TestExceedsBaseline:
    @pytest.mark.parametrize(
        ("growth_limit", "expected"), [(2.0, False), (1.1, True)], ids=["loose", "tight"]
    )
    def test_the_limit_is_a_setting(self, growth_limit: float, expected: bool) -> None:
        found = exceeds_baseline(memory=150, baseline=100, growth_limit=growth_limit)
        assert found is expected

    @pytest.mark.parametrize(
        ("memory", "baseline", "expected"),
        [(900, None, False), (125, 100, False), (126, 100, True), (50, 100, False)],
    )
    def test_a_quarter_above_the_level_after_the_first_member_is_too_much(
        self, memory: Integer, baseline: Integer | None, expected: bool
    ) -> None:
        assert exceeds_baseline(memory=memory, baseline=baseline) is expected
