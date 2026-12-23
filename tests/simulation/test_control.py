"""Tests for `bores.simulation.control`."""

import collections.abc
import logging

import pytest

import bores
from bores.errors import ValidationError
from bores.simulation.control import RunGroup, RunHandle, RunStatus
from bores.simulation.run import RunSummary


@pytest.fixture
def started() -> collections.abc.Iterator[list[RunHandle]]:
    """Starts the handles it is given, and ends them after the test so the registry is left clean."""
    handles: list[RunHandle] = []
    yield handles
    for handle in handles:
        handle.finish(status=RunStatus.STOPPED)


def start(handles: list[RunHandle], *, id: str | None = None) -> RunHandle:
    """Makes a handle, starts it and keeps it for the fixture to end."""
    handle = RunHandle(id=id)
    handle.start(summary=RunSummary())
    handles.append(handle)
    return handle


class TestRunHandleStop:
    def test_the_first_reason_wins(self, started: list[RunHandle]) -> None:
        handle = start(started)
        handle.stop("first")
        handle.stop("second")
        assert (handle.reason, handle.stop_requested) == ("first", True)

    def test_a_stop_without_a_reason_says_it_was_the_user(self, started: list[RunHandle]) -> None:
        handle = start(started)
        handle.stop()
        assert handle.reason == "Stopped by user."

    def test_a_stop_before_the_run_starts_is_kept(self) -> None:
        handle = RunHandle()
        assert handle.stop("early") is True
        assert (handle.status, handle.stop_requested, handle.reason) == (
            RunStatus.PENDING,
            True,
            "early",
        )

    @pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.FAILED])
    def test_a_stop_after_the_run_ended_returns_false_and_changes_nothing(
        self, status: RunStatus
    ) -> None:
        handle = RunHandle()
        handle.start(summary=RunSummary())
        handle.finish(status=status)
        assert handle.stop("too late") is False
        assert (handle.stop_requested, handle.reason, handle.status) == (False, None, status)


class TestRunHandleStart:
    def test_a_handle_serves_one_run(self) -> None:
        handle = RunHandle()
        handle.start(summary=RunSummary())
        handle.finish(status=RunStatus.COMPLETED)
        with pytest.raises(ValidationError, match="already been used"):
            handle.start(summary=RunSummary())

    def test_an_id_that_is_going_cannot_be_used_again(self, started: list[RunHandle]) -> None:
        start(started, id="same")
        with pytest.raises(ValidationError, match="'same' is already going"):
            RunHandle(id="same").start(summary=RunSummary())

    def test_an_id_can_be_used_again_once_its_run_ended(self) -> None:
        first = RunHandle(id="again")
        first.start(summary=RunSummary())
        first.finish(status=RunStatus.COMPLETED)
        second = RunHandle(id="again")
        second.start(summary=RunSummary())
        second.finish(status=RunStatus.COMPLETED)
        assert bores.active_runs() == ()


class TestStopByTarget:
    def test_it_stops_the_runs_named_and_counts_them(self, started: list[RunHandle]) -> None:
        a, b, c = (start(started, id=name) for name in ("a", "b", "c"))
        assert bores.stop("why", target=["a", b]) == 2
        assert (a.stop_requested, b.stop_requested, c.stop_requested) == (True, True, False)

    def test_an_unknown_id_returns_zero_and_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            assert bores.stop(target="nobody") == 0
        assert "nobody" in caplog.text

    def test_active_runs_as_the_target_stops_every_run(self, started: list[RunHandle]) -> None:
        handles = [start(started, id=name) for name in ("x", "y")]
        assert bores.stop(target=bores.active_runs()) == 2
        assert all(handle.stop_requested for handle in handles)

    def test_a_run_that_ended_is_not_counted(self, started: list[RunHandle]) -> None:
        handle = start(started, id="gone")
        handle.finish(status=RunStatus.COMPLETED)
        assert bores.stop(target=handle) == 0

    def test_with_no_run_going_a_stop_without_target_does_nothing(self) -> None:
        assert bores.stop("nobody listens") == 0


class TestIsRunning:
    def test_it_is_true_for_a_run_going_and_false_after_it_ends(
        self, started: list[RunHandle]
    ) -> None:
        handle = start(started, id="live")
        before = (bores.is_running(target="live"), bores.is_running(target=handle))
        handle.finish(status=RunStatus.COMPLETED)
        assert before == (True, True)
        assert not bores.is_running(target="live") and not bores.is_running(target=handle)

    def test_it_is_true_when_any_of_several_runs_is_going(self, started: list[RunHandle]) -> None:
        start(started, id="one")
        assert bores.is_running(target=["missing", "one"])
        assert not bores.is_running(target=["missing"])

    def test_it_is_false_with_no_run_in_this_context(self) -> None:
        assert not bores.is_running()


class TestRunGroup:
    def test_stopping_the_group_stops_every_member(self) -> None:
        group = RunGroup(name="g")
        handles = [group.add(id=name) for name in ("a", "b")]
        assert group.stop("all") == 2
        assert [handle.reason for handle in handles] == ["all", "all"]

    def test_stopping_some_members_leaves_the_others(self) -> None:
        group = RunGroup(name="g")
        a, b = group.add(id="a"), group.add(id="b")
        assert group.stop("some", members=["b"]) == 1
        assert (a.stop_requested, b.stop_requested) == (False, True)
        assert not group.stopped

    def test_a_member_added_after_a_full_stop_starts_out_stopped(self) -> None:
        group = RunGroup(name="g")
        group.stop("done")
        late = group.add(id="late")
        assert (late.stop_requested, late.reason) == (True, "done")

    def test_a_member_added_after_a_partial_stop_is_not_stopped(self) -> None:
        group = RunGroup(name="g")
        group.add(id="a")
        group.stop(members=["a"])
        assert not group.add(id="b").stop_requested

    def test_member_ids_carry_the_group_name(self) -> None:
        assert RunGroup(name="ensemble").add(id="m1").id == "ensemble/m1"

    def test_an_unknown_member_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no member 'z'"):
            RunGroup(name="g").stop(members=["z"])

    def test_a_member_cannot_be_added_twice(self) -> None:
        group = RunGroup(name="g")
        group.add(id="a")
        with pytest.raises(ValidationError, match="already has a member"):
            group.add(id="a")
