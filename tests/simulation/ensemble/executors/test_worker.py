"""Tests for `bores.simulation.ensemble.executors.worker`."""

import multiprocessing
import pickle
import threading
import typing
from pathlib import Path

import attrs
import pytest

from bores.simulation.control import DEFAULT_STOP_REASON
from bores.simulation.ensemble.executors.attempts import AttemptHandle
from bores.simulation.ensemble.executors.base import MemberEnded, MemberProgressed, MemberStarted
from bores.simulation.ensemble.executors.worker import (
    AssignmentReceiver,
    EventSender,
    MemberReport,
    RunAssignment,
    StopRequest,
    WorkerMessage,
    run_assignment,
)
from bores.simulation.ensemble.observers import MemberProgress
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.reports import RunInfo, StepReport
from bores.types import Integer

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

    def test_the_end_of_the_pipe_stops_the_run(self) -> None:
        ((_, handle),) = self.receive(self.assign("a"))
        # The end of the work is told before the run is stopped
        stopped = threading.Event()
        handle.set_stop_callback(lambda reason: stopped.set())
        assert stopped.wait(timeout=60.0)
        assert handle.reason not in (None, DEFAULT_STOP_REASON)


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
