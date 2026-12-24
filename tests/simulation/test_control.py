"""Tests for `bores.simulation.control`."""

import collections.abc
import gc
import logging
import threading
import typing
import weakref

import pytest

import bores
import bores.simulation.control as control_module
from bores.errors import ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.control import RunGroup, RunHandle, RunStatus, leave_current, make_current
from bores.types import Boolean, Integer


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


THREADS = 16


def run_threads(
    targets: collections.abc.Sequence[collections.abc.Callable[[], typing.Any]],
) -> None:
    """Runs the callables together, released at once by a barrier, and waits for all of them."""
    barrier = threading.Barrier(len(targets))

    def wrapped(target: collections.abc.Callable[[], None]) -> None:
        barrier.wait()
        target()

    threads = [threading.Thread(target=wrapped, args=(target,)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


class TestStopCallback:
    def test_it_hears_the_reason_once(self, started: list[RunHandle]) -> None:
        handle = start(started)
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        handle.stop("first")
        handle.stop("second")
        assert heard == ["first"]

    def test_a_stop_that_already_happened_calls_a_callback_set_later_at_once(self) -> None:
        handle = RunHandle()
        handle.stop("early")
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        assert heard == ["early"]

    def test_a_stop_that_comes_after_the_run_ended_is_not_heard(self) -> None:
        handle = RunHandle()
        handle.start(summary=RunSummary())
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        handle.finish(status=RunStatus.COMPLETED)
        handle.stop("late")
        handle.set_stop_callback(heard.append)
        assert heard == []

    def test_it_can_be_removed(self, started: list[RunHandle]) -> None:
        handle = start(started)
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        handle.set_stop_callback(None)
        handle.stop()
        assert heard == []

    def test_an_exception_in_it_is_logged_and_the_stop_still_counts(
        self, started: list[RunHandle], caplog: pytest.LogCaptureFixture
    ) -> None:
        handle = start(started)

        def boom(reason: str) -> None:
            raise RuntimeError(reason)

        handle.set_stop_callback(boom)
        with caplog.at_level(logging.ERROR):
            assert handle.stop("why") is True
        assert (handle.stop_requested, "stop callback raised" in caplog.text) == (True, True)

    def test_it_runs_outside_the_handles_lock(self, started: list[RunHandle]) -> None:
        handle = start(started)
        seen: list[tuple[Boolean, str | None]] = []
        handle.set_stop_callback(lambda reason: seen.append((handle.stop("again"), handle.reason)))
        handle.stop("once")
        assert seen == [(True, "once")]

    def test_a_callback_may_call_back_into_the_group(self) -> None:
        group = RunGroup(name="cb")
        a, b = group.add(id="a"), group.add(id="b")

        def cascade(reason: str) -> None:
            group.stop("cascade", members=["b"])

        a.set_stop_callback(cascade)
        a.stop("go")
        assert (b.stop_requested, b.reason) == (True, "cascade")


class TestStopFromASignalHandler:
    """A signal handler runs in the thread that a lock may be held by, and can call `bores.stop`."""

    def test_the_registry_can_be_used_by_the_thread_that_holds_its_lock(
        self, started: list[RunHandle]
    ) -> None:
        handle = start(started)
        stopped: list[Integer] = []

        def interrupted() -> None:
            with control_module._registry_lock:
                stopped.append(bores.stop(target=handle))

        thread = threading.Thread(target=interrupted, daemon=True)
        thread.start()
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert stopped == [1]


class TestConcurrentStop:
    def test_many_threads_stopping_one_handle_call_the_callback_exactly_once(
        self, started: list[RunHandle]
    ) -> None:
        handle = start(started)
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        run_threads([lambda i=i: handle.stop(f"r{i}") and None for i in range(THREADS)])
        assert len(heard) == 1 and heard[0] == handle.reason

    @pytest.mark.parametrize("repeat", range(50))
    def test_a_stop_racing_with_registration_is_heard_exactly_once(self, repeat: int) -> None:
        handle = RunHandle()
        heard: list[str] = []
        run_threads([
            lambda: handle.stop("race") and None,
            lambda: handle.set_stop_callback(heard.append),
        ])
        assert heard == ["race"]

    @pytest.mark.parametrize("repeat", range(50))
    def test_a_stop_racing_with_the_end_leaves_a_consistent_handle(self, repeat: int) -> None:
        handle = RunHandle()
        handle.start(summary=RunSummary())
        heard: list[str] = []
        handle.set_stop_callback(heard.append)
        results: list[Boolean] = []
        run_threads([
            lambda: results.append(handle.stop("race")),
            lambda: handle.finish(status=RunStatus.COMPLETED),
        ])
        assert handle.status is RunStatus.COMPLETED
        assert heard == (["race"] if results == [True] else [])
        assert bores.active_runs() == ()

    @pytest.mark.parametrize("repeat", range(50))
    def test_a_stop_racing_with_start_is_kept(self, repeat: int) -> None:
        handle = RunHandle()
        run_threads([
            lambda: handle.stop("race") and None,
            lambda: handle.start(summary=RunSummary()),
        ])
        assert (handle.status, handle.stop_requested) == (RunStatus.RUNNING, True)
        handle.finish(status=RunStatus.STOPPED)

    def test_finishing_twice_changes_nothing(self) -> None:
        handle = RunHandle()
        handle.start(summary=RunSummary())
        run_threads([lambda: handle.finish(status=RunStatus.COMPLETED) for _ in range(THREADS)])
        handle.finish(status=RunStatus.FAILED, reason="ignored")
        assert (handle.status, handle.reason, bores.active_runs()) == (
            RunStatus.COMPLETED,
            None,
            (),
        )

    def test_starting_runs_with_one_id_lets_exactly_one_in(self) -> None:
        handles = [RunHandle(id="contested") for _ in range(THREADS)]
        errors: list[ValidationError] = []

        def attempt(handle: RunHandle) -> None:
            try:
                handle.start(summary=RunSummary())
            except ValidationError as error:
                errors.append(error)

        run_threads([lambda handle=handle: attempt(handle) for handle in handles])
        assert len(errors) == THREADS - 1
        for handle in handles:
            handle.finish(status=RunStatus.STOPPED)
        assert bores.active_runs() == ()


class TestRunGroupView:
    def test_it_is_running_while_any_member_is(self, started: list[RunHandle]) -> None:
        group = RunGroup(name="view")
        a, b = group.add(id="a"), group.add(id="b")
        before = group.is_running
        a.start(summary=RunSummary())
        started.append(a)
        during = group.is_running
        a.finish(status=RunStatus.COMPLETED)
        assert (before, during, group.is_running) == (False, True, False)
        assert b.status is RunStatus.PENDING

    def test_members_and_statuses_are_snapshots_that_cannot_be_written(self) -> None:
        group = RunGroup(name="view")
        a = group.add(id="a")
        members, statuses = group.members(), group.statuses()
        group.add(id="b")
        assert (dict(members), dict(statuses)) == ({"a": a}, {"a": RunStatus.PENDING})
        with pytest.raises(TypeError):
            members["x"] = a  # type: ignore[index]

    def test_pruning_drops_only_the_ended_members(self) -> None:
        group = RunGroup(name="view")
        done, going = group.add(id="done"), group.add(id="going")
        done.start(summary=RunSummary())
        done.finish(status=RunStatus.COMPLETED)
        assert (group.prune(), list(group.members())) == (1, ["going"])
        assert going.status is RunStatus.PENDING

    def test_a_default_member_name_is_not_reused_after_pruning(self) -> None:
        group = RunGroup(name="view")
        first = group.add()
        first.start(summary=RunSummary())
        first.finish(status=RunStatus.COMPLETED)
        group.prune()
        assert group.add().id == "view/1"


class TestRunGroupAsTarget:
    def test_stopping_a_group_by_target_stops_members_and_those_added_later(self) -> None:
        group = RunGroup(name="tg")
        a = group.add(id="a")
        assert bores.stop("all", target=group) == 1
        late = group.add(id="late")
        assert (a.reason, late.reason, group.stopped) == ("all", "all", True)

    def test_a_handle_named_with_its_group_is_counted_once(self) -> None:
        group = RunGroup(name="tg")
        a = group.add(id="a")
        assert bores.stop(target=[a, group]) == 1

    def test_is_running_resolves_the_group_at_call_time(self, started: list[RunHandle]) -> None:
        group = RunGroup(name="tg")
        before = bores.is_running(target=group)
        member = group.add(id="m")
        member.start(summary=RunSummary())
        started.append(member)
        assert (before, bores.is_running(target=group)) == (False, True)


class TestRunGroupAsCurrentRun:
    def test_stop_with_no_target_stops_the_group_whose_loop_this_is(self) -> None:
        group = RunGroup(name="cur")
        a, b = group.add(id="a"), group.add(id="b")
        make_current(group)
        try:
            assert bores.stop("loop") == 2
            assert (a.reason, b.reason) == ("loop", "loop")
        finally:
            leave_current(group)

    def test_a_closed_group_is_no_longer_current(self) -> None:
        group = RunGroup(name="cur")
        make_current(group)
        try:
            running = bores.is_running()
            group.close()
            assert (running, bores.is_running(), bores.stop()) == (True, False, 0)
        finally:
            leave_current(group)


class TestRunGroupLetsGo:
    def test_a_closed_group_holds_no_handle_and_refuses_members(self) -> None:
        group = RunGroup(name="gone")
        reference = weakref.ref(group.add(id="a"))
        group.close()
        gc.collect()
        assert reference() is None
        with pytest.raises(ValidationError, match="is closed"):
            group.add(id="b")

    def test_a_run_that_ends_leaves_nothing_in_the_registry(self) -> None:
        handle = RunHandle(id="leak")
        handle.start(summary=RunSummary())
        reference = weakref.ref(handle)
        handle.finish(status=RunStatus.COMPLETED)
        del handle
        gc.collect()
        assert (reference(), bores.active_runs()) == (None, ())

    def test_a_run_dropped_without_ending_leaves_no_registry_entry(self) -> None:
        handle = RunHandle(id="dropped")
        handle.start(summary=RunSummary())
        del handle
        gc.collect()
        assert bores.active_runs() == ()

    def test_closing_twice_is_fine(self) -> None:
        group = RunGroup(name="twice")
        with group:
            group.add(id="a")
        group.close()
        assert group.closed


class TestRunGroupConcurrency:
    @pytest.mark.parametrize("repeat", range(30))
    def test_a_stop_while_members_are_being_added_leaves_none_running_free(
        self, repeat: int
    ) -> None:
        group = RunGroup(name="race")
        added: list[RunHandle] = []
        lock = threading.Lock()

        def add(i: int) -> None:
            handle = group.add(id=f"m{i}")
            with lock:
                added.append(handle)

        run_threads(
            [lambda i=i: add(i) for i in range(THREADS)] + [lambda: group.stop("all") and None]
        )
        assert len(added) == THREADS
        assert all(handle.stop_requested and handle.reason == "all" for handle in added)

    def test_member_stop_callbacks_run_once_when_a_group_and_a_member_stop_together(self) -> None:
        group = RunGroup(name="race")
        handles = [group.add(id=f"m{i}") for i in range(THREADS)]
        heard: list[str] = []
        lock = threading.Lock()

        def record(reason: str) -> None:
            with lock:
                heard.append(reason)

        for handle in handles:
            handle.set_stop_callback(record)
        run_threads(
            [lambda: group.stop("group") and None]
            + [lambda handle=handle: handle.stop("own") and None for handle in handles]
        )
        assert len(heard) == THREADS

    def test_members_are_added_and_read_by_many_threads_without_loss(self) -> None:
        group = RunGroup(name="many")
        run_threads(
            [lambda: group.add() and None for _ in range(THREADS)]
            + [lambda: group.statuses() and None for _ in range(THREADS)]
        )
        assert len(group.members()) == THREADS
