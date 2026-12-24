"""Tests for `bores.simulation.ensemble.scheduler`."""

import typing

import attrs
import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble.scheduler import (
    FailureKind,
    MemberState,
    Scheduler,
    SchedulerMember,
    SchedulerOptions,
)
from bores.types import Boolean, Integer, Number


class FakeClock:
    def __init__(self) -> None:
        self.now: Number = 0.0

    def __call__(self) -> Number:
        return self.now


@attrs.define
class FakePool:
    """Records the commands the scheduler gives."""

    launched: list[tuple[str, Integer]] = attrs.field(factory=list)
    stops: list[tuple[str, str | None]] = attrs.field(factory=list)
    kills: list[str] = attrs.field(factory=list)
    refuse_launch: set[str] = attrs.field(factory=set)
    gated: list[str] = attrs.field(factory=list)
    released: list[str] = attrs.field(factory=list)

    def launch(self, *, member_id: str, attempt: Integer, is_gated: Boolean = False) -> None:
        if member_id in self.refuse_launch:
            raise OSError("no worker")
        self.launched.append((member_id, attempt))
        if is_gated:
            self.gated.append(member_id)

    def release(self, *, member_id: str) -> None:
        self.released.append(member_id)

    def request_stop(self, *, member_id: str, reason: str | None) -> None:
        self.stops.append((member_id, reason))

    def kill(self, *, member_id: str) -> None:
        self.kills.append(member_id)

    @property
    def launched_ids(self) -> list[str]:
        return [member_id for member_id, _ in self.launched]


def build(
    ids: list[str] | None = None,
    *,
    memory: int = 0,
    finished_ids: tuple[str, ...] = (),
    members: list[SchedulerMember] | None = None,
    **options: typing.Any,
) -> tuple[Scheduler, FakePool, FakeClock]:
    pool, clock = FakePool(), FakeClock()
    if members is None:
        members = [SchedulerMember(id=name, memory=memory) for name in ids or ["a", "b", "c"]]
    scheduler = Scheduler(
        members=members,
        pool=pool,
        clock=clock,
        options=SchedulerOptions(**options),
        finished_ids=finished_ids,
    )
    return scheduler, pool, clock


def states(scheduler: Scheduler) -> dict[str, MemberState]:
    return {record.id: record.state for record in scheduler.records()}


class TestWorkerLimit:
    """No more members run than there are workers."""

    def test_members_start_in_order_up_to_the_worker_count(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c", "d"], worker_count=2)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]

    def test_a_freed_slot_starts_the_next_member_on_advance(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=1)
        scheduler.advance()
        scheduler.report_completed(member_id="a")
        assert pool.launched_ids == ["a"]
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]

    def test_the_schedule_is_done_when_every_member_has_ended(self) -> None:
        scheduler, _, _ = build(["a", "b"], worker_count=2)
        scheduler.advance()
        assert not scheduler.is_done
        scheduler.report_completed(member_id="a")
        scheduler.report_completed(member_id="b")
        assert scheduler.is_done
        assert scheduler.counts()[MemberState.FINISHED] == 2

    def test_a_late_report_for_an_ended_member_is_ignored(self) -> None:
        scheduler, _, _ = build(["a"])
        scheduler.advance()
        scheduler.report_completed(member_id="a")
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED, message="late")
        assert scheduler.record("a").state is MemberState.FINISHED

    def test_an_unknown_member_is_an_error(self) -> None:
        scheduler, _, _ = build(["a"])
        with pytest.raises(KeyError):
            scheduler.report_completed(member_id="zzz")

    def test_repeated_ids_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="more than once"):
            build(["a", "a"])


class TestPriorityOrder:
    """Higher priority starts first; ties keep the given order."""

    def test_priority_then_given_order(self) -> None:
        members = [
            SchedulerMember(id="a"),
            SchedulerMember(id="b", priority=5),
            SchedulerMember(id="c"),
            SchedulerMember(id="d", priority=5),
        ]
        scheduler, pool, _ = build(members=members, worker_count=4)
        scheduler.advance()
        assert pool.launched_ids == ["b", "d", "a", "c"]


class TestMemoryBudget:
    """Concurrent members are capped by the memory budget."""

    def test_launches_stop_when_the_next_member_does_not_fit(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], memory=40, worker_count=3, memory_budget=100)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]
        assert scheduler.memory_in_use() == 80

    def test_a_member_larger_than_the_budget_still_runs_alone(self) -> None:
        scheduler, pool, _ = build(["a", "b"], memory=500, worker_count=2, memory_budget=100)
        scheduler.advance()
        assert pool.launched_ids == ["a"]
        scheduler.report_completed(member_id="a")
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]

    def test_a_large_member_holds_the_queue_so_smaller_ones_do_not_overtake(self) -> None:
        members = [
            SchedulerMember(id="a", memory=60),
            SchedulerMember(id="big", memory=80),
            SchedulerMember(id="small", memory=10),
        ]
        scheduler, pool, _ = build(members=members, worker_count=3, memory_budget=100)
        scheduler.advance()
        assert pool.launched_ids == ["a"]

    def test_a_measured_memory_replaces_the_estimate(self) -> None:
        scheduler, pool, _ = build(["a", "b"], memory=10, worker_count=2, memory_budget=100)
        scheduler.advance()
        scheduler.report_memory(member_id="a", memory=95)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]
        scheduler2, pool2, _ = build(["a", "b"], memory=10, worker_count=1, memory_budget=100)
        scheduler2.advance()
        scheduler2.report_memory(member_id="a", memory=95)
        assert scheduler2.memory_in_use() == 95
        assert pool2.launched_ids == ["a"]

    def test_a_default_stands_in_for_members_that_give_no_memory(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=3, memory_budget=100)
        scheduler.set_default_memory(memory=40)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]


class TestPilot:
    """With a pilot, the others are set up meanwhile and take their first step after its first."""

    def test_the_others_start_at_once_and_are_held_until_the_pilots_first_progress(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=3, pilot=True)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b", "c"]
        assert pool.gated == ["b", "c"]
        assert pool.released == []
        scheduler.report_progress(member_id="a")
        assert pool.released == ["b", "c"]

    def test_a_member_started_after_the_first_progress_is_not_held(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=2, pilot=True)
        scheduler.advance()
        scheduler.report_progress(member_id="a")
        scheduler.report_completed(member_id="a")
        scheduler.advance()
        assert pool.launched_ids == ["a", "b", "c"]
        assert pool.gated == ["b"]

    def test_the_limit_of_workers_still_holds(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=2, pilot=True)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]

    def test_a_pilot_that_ends_without_progress_hands_over_to_a_member_that_waits(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=2, pilot=True)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION, message="x")
        assert pool.released == ["b"]
        scheduler.advance()
        assert pool.launched_ids == ["a", "b", "c"]
        assert pool.gated == ["b", "c"]
        scheduler.report_progress(member_id="b")
        assert pool.released == ["b", "c"]

    def test_a_pilot_that_ends_without_progress_and_with_nobody_waiting_makes_the_next_the_pilot(
        self,
    ) -> None:
        scheduler, pool, _ = build(["a", "b"], worker_count=1, pilot=True)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION, message="x")
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]
        assert pool.gated == []

    def test_the_time_to_the_first_step_of_a_held_member_starts_when_it_is_let_go(self) -> None:
        scheduler, pool, clock = build(
            ["a", "b"], worker_count=2, pilot=True, build_timeout=60.0, timeout=1000.0
        )
        scheduler.advance()
        clock.now = 50.0
        scheduler.report_progress(member_id="a")
        clock.now = 100.0
        scheduler.advance()
        assert pool.stops == []
        clock.now = 111.0
        scheduler.advance()
        assert [member_id for member_id, _ in pool.stops] == ["b"]

    def test_it_counts_as_compiling_in_the_memory_until_its_first_progress(self) -> None:
        scheduler, _, _ = build(["a", "b"], memory=40, pilot=True, pilot_memory=100)
        scheduler.advance()
        assert scheduler.memory_in_use() == 100
        scheduler.report_progress(member_id="a")
        assert scheduler.memory_in_use() == 40


class TestTimeout:
    """A member that runs too long is asked to stop, then killed."""

    def test_an_overdue_member_is_asked_to_stop_at_its_deadline(self) -> None:
        scheduler, pool, clock = build(
            ["a"], timeout=100.0, timeout_from_first_step=False, grace=10.0, retries=0
        )
        scheduler.advance()
        clock.now = 99.0
        scheduler.advance()
        assert pool.stops == []
        clock.now = 100.0
        scheduler.advance()
        assert pool.stops == [("a", "Timed out.")]

    def test_a_member_that_stops_within_grace_is_a_timeout_failure(self) -> None:
        scheduler, pool, clock = build(
            ["a"], timeout=100.0, timeout_from_first_step=False, grace=10.0, retries=0
        )
        scheduler.advance()
        clock.now = 101.0
        scheduler.advance()
        scheduler.report_stopped(member_id="a")
        record = scheduler.record("a")
        assert (record.state, record.failure_kind) == (MemberState.FAILED, FailureKind.TIMEOUT)
        assert pool.kills == []

    def test_a_timeout_is_not_retried_unless_asked_for(self) -> None:
        scheduler, _, clock = build(
            ["a"], timeout=100.0, timeout_from_first_step=False, grace=10.0, retries=2
        )
        scheduler.advance()
        clock.now = 100.0
        scheduler.advance()
        scheduler.report_stopped(member_id="a")
        assert scheduler.record("a").state is MemberState.FAILED
        assert scheduler.record("a").attempts == 1

    def test_a_member_that_ignores_the_stop_is_killed_after_grace(self) -> None:
        scheduler, pool, clock = build(
            ["a"], timeout=100.0, timeout_from_first_step=False, grace=10.0, retries=0
        )
        scheduler.advance()
        clock.now = 100.0
        scheduler.advance()
        clock.now = 109.0
        scheduler.advance()
        assert pool.kills == []
        clock.now = 110.0
        scheduler.advance()
        assert pool.kills == ["a"]
        assert scheduler.record("a").failure_kind is FailureKind.TIMEOUT
        assert scheduler.is_done

    def test_a_member_that_finishes_before_its_deadline_is_not_touched(self) -> None:
        scheduler, pool, clock = build(["a"], timeout=100.0, timeout_from_first_step=False)
        scheduler.advance()
        scheduler.report_completed(member_id="a")
        clock.now = 500.0
        scheduler.advance()
        assert pool.stops == []

    def test_next_wakeup_names_the_nearest_timed_event(self) -> None:
        scheduler, _, clock = build(
            ["a", "b"], timeout=100.0, timeout_from_first_step=False, grace=10.0, worker_count=1
        )
        assert scheduler.next_wakeup() is None
        scheduler.advance()
        assert scheduler.next_wakeup() == 100.0
        clock.now = 100.0
        scheduler.advance()
        assert scheduler.next_wakeup() == 110.0


class TestBuildTimeout:
    """A member that takes no step in time is stopped, though its own timeout starts at its step."""

    def test_a_member_without_a_step_is_stopped_and_fails_with_a_timeout(self) -> None:
        scheduler, pool, clock = build(["a"], build_timeout=30.0, timeout=1000.0)
        scheduler.advance()
        clock.now = 29.0
        scheduler.advance()
        assert pool.stops == []
        assert scheduler.next_wakeup() == 30.0
        clock.now = 31.0
        scheduler.advance()
        assert [member_id for member_id, _ in pool.stops] == ["a"]
        scheduler.report_stopped(member_id="a")
        record = scheduler.record("a")
        assert (record.state, record.failure_kind) == (MemberState.FAILED, FailureKind.TIMEOUT)
        assert "no step" in (record.message or "")

    def test_a_step_ends_the_wait(self) -> None:
        scheduler, pool, clock = build(["a"], build_timeout=30.0)
        scheduler.advance()
        scheduler.report_progress(member_id="a")
        assert scheduler.next_wakeup() is None
        clock.now = 100.0
        scheduler.advance()
        assert pool.stops == []

    def test_without_it_a_member_has_no_limit_before_its_step(self) -> None:
        scheduler, pool, clock = build(["a"], timeout=10.0)
        scheduler.advance()
        clock.now = 1e6
        scheduler.advance()
        assert pool.stops == []

    def test_zero_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="build_timeout"):
            SchedulerOptions(build_timeout=0.0)


class TestTimeoutFromTheFirstStep:
    """A member that has not taken a step may be compiling, so its time does not count yet."""

    def test_the_time_counts_from_the_first_progress_of_the_attempt(self) -> None:
        scheduler, pool, clock = build(["a"], timeout=100.0)
        scheduler.advance()
        clock.now = 1000.0
        assert scheduler.next_wakeup() is None
        scheduler.report_progress(member_id="a")
        clock.now = 1050.0
        scheduler.report_progress(member_id="a")
        assert scheduler.next_wakeup() == 1100.0
        clock.now = 1100.0
        scheduler.advance()
        assert pool.stops == [("a", "Timed out.")]

    def test_a_retry_gets_its_own_time(self) -> None:
        scheduler, pool, clock = build(["a"], timeout=100.0, backoff=0.0)
        scheduler.advance()
        scheduler.report_progress(member_id="a")
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        clock.now = 500.0
        scheduler.advance()
        assert pool.launched == [("a", 1), ("a", 2)]
        assert pool.stops == []


class TestRetries:
    """Infrastructure failures are retried with backoff; deterministic ones never."""

    @pytest.mark.parametrize("kind", [FailureKind.SIMULATION, FailureKind.BUILD])
    def test_a_deterministic_failure_is_final(self, kind: FailureKind) -> None:
        scheduler, pool, _ = build(["a"], retries=3)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=kind, message="boom")
        assert scheduler.record("a").state is MemberState.FAILED
        assert pool.launched == [("a", 1)]

    @pytest.mark.parametrize("kind", [FailureKind.CRASHED, FailureKind.OUT_OF_MEMORY])
    def test_an_infrastructure_failure_is_retried_after_its_delay(self, kind: FailureKind) -> None:
        scheduler, pool, clock = build(["a"], retries=1, backoff=5.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=kind, message="died")
        assert scheduler.record("a").state is MemberState.PENDING
        scheduler.advance()
        assert pool.launched == [("a", 1)]
        assert scheduler.next_wakeup() == 5.0
        clock.now = 5.0
        scheduler.advance()
        assert pool.launched == [("a", 1), ("a", 2)]

    def test_the_delay_grows_and_is_capped(self) -> None:
        scheduler, _, clock = build(
            ["a"], retries=3, backoff=2.0, backoff_factor=3.0, backoff_maximum=10.0
        )
        delays = []
        for _ in range(3):
            scheduler.advance()
            start = clock.now
            scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
            wakeup = scheduler.next_wakeup()
            assert wakeup is not None
            delays.append(wakeup - start)
            clock.now = wakeup
        assert delays == [2.0, 6.0, 10.0]

    def test_a_due_retry_with_every_worker_taken_waits_for_a_worker_and_not_for_the_clock(
        self,
    ) -> None:
        scheduler, pool, clock = build(["a", "b"], worker_count=1, retries=1, backoff=5.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]
        assert scheduler.next_wakeup() == 5.0
        clock.now = 6.0
        scheduler.advance()
        assert scheduler.next_wakeup() is None
        scheduler.report_completed(member_id="b")
        scheduler.advance()
        assert pool.launched_ids == ["a", "b", "a"]

    def test_a_delay_that_ends_between_the_two_calls_of_the_loop_is_not_missed(self) -> None:
        scheduler, _, clock = build(["a"], retries=1, backoff=5.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        clock.now = 4.0
        scheduler.advance()
        clock.now = 6.0
        assert scheduler.next_wakeup() == 5.0

    def test_a_member_fails_for_good_when_retries_run_out(self) -> None:
        scheduler, pool, _ = build(["a"], retries=1, backoff=0.0)
        for _ in range(2):
            scheduler.advance()
            scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED, message="died")
        record = scheduler.record("a")
        assert (record.state, record.attempts) == (MemberState.FAILED, 2)
        assert scheduler.failure_count == 1
        assert len(pool.launched) == 2

    def test_a_timeout_is_retried_when_it_is_a_retry_kind(self) -> None:
        scheduler, pool, clock = build(
            ["a"],
            timeout=10.0,
            timeout_from_first_step=False,
            retries=1,
            backoff=0.0,
            retry_kinds=frozenset({FailureKind.CRASHED, FailureKind.TIMEOUT}),
        )
        scheduler.advance()
        clock.now = 10.0
        scheduler.advance()
        scheduler.report_stopped(member_id="a")
        scheduler.advance()
        assert pool.launched == [("a", 1), ("a", 2)]

    def test_a_timeout_is_final_if_it_is_not_a_retry_kind(self) -> None:
        scheduler, _, clock = build(
            ["a"],
            timeout=10.0,
            timeout_from_first_step=False,
            retries=1,
            retry_kinds=frozenset({FailureKind.CRASHED}),
        )
        scheduler.advance()
        clock.now = 10.0
        scheduler.advance()
        scheduler.report_stopped(member_id="a")
        assert scheduler.record("a").state is MemberState.FAILED

    def test_a_retry_does_not_wait_for_a_pending_member_behind_it(self) -> None:
        scheduler, pool, _ = build(["a", "b"], worker_count=1, retries=1, backoff=100.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b"]

    def test_a_launch_that_raises_is_a_crash_and_is_retried(self) -> None:
        scheduler, pool, clock = build(["a"], retries=1, backoff=1.0)
        pool.refuse_launch.add("a")
        scheduler.advance()
        record = scheduler.record("a")
        assert (record.state, record.failure_kind) == (MemberState.PENDING, FailureKind.CRASHED)
        pool.refuse_launch.clear()
        clock.now = 1.0
        scheduler.advance()
        assert scheduler.record("a").state is MemberState.RUNNING

    def test_an_out_of_memory_failure_lowers_the_worker_limit(self) -> None:
        scheduler, _, _ = build(["a", "b", "c", "d"], worker_count=3, retries=1, backoff=0.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.OUT_OF_MEMORY)
        assert scheduler.worker_limit == 2
        scheduler.advance()
        assert len(scheduler.running_ids) == 2

    def test_the_worker_limit_never_falls_below_one(self) -> None:
        scheduler, _, _ = build(["a"], worker_count=1, retries=2, backoff=0.0)
        for _ in range(3):
            scheduler.advance()
            scheduler.report_failure(member_id="a", kind=FailureKind.OUT_OF_MEMORY)
        assert scheduler.worker_limit == 1

    def test_a_long_message_is_cut_in_the_record(self) -> None:
        scheduler, _, _ = build(["a"])
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION, message="x" * 10_000)
        message = scheduler.record("a").message
        assert message is not None
        assert len(message) <= 500


class TestFailurePolicy:
    """`maximum_failures` decides when the rest of the ensemble is given up on."""

    def test_failed_members_do_not_stop_the_rest_by_default(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=1)
        for member_id in ["a", "b"]:
            scheduler.advance()
            scheduler.report_failure(member_id=member_id, kind=FailureKind.SIMULATION)
        scheduler.advance()
        assert pool.launched_ids == ["a", "b", "c"]
        assert scheduler.halt_reason is None

    def test_zero_is_fail_fast_skipping_pending_and_stopping_running(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c", "d"], worker_count=2, maximum_failures=0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION, message="boom")
        assert states(scheduler) == {
            "a": MemberState.FAILED,
            "b": MemberState.RUNNING,
            "c": MemberState.SKIPPED,
            "d": MemberState.SKIPPED,
        }
        assert [member_id for member_id, _ in pool.stops] == ["b"]
        scheduler.report_stopped(member_id="b")
        scheduler.advance()
        assert scheduler.is_done
        assert pool.launched_ids == ["a", "b"]
        assert "1 failed" in (scheduler.halt_reason or "")

    def test_the_limit_is_exceeded_not_reached(self) -> None:
        scheduler, _, _ = build(["a", "b", "c", "d"], worker_count=1, maximum_failures=1)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION)
        scheduler.advance()
        assert scheduler.halt_reason is None
        scheduler.report_failure(member_id="b", kind=FailureKind.SIMULATION)
        assert states(scheduler)["c"] is MemberState.SKIPPED
        assert scheduler.failure_count == 2

    def test_a_retried_failure_does_not_count_until_it_is_final(self) -> None:
        scheduler, _, _ = build(["a", "b"], retries=1, backoff=0.0, maximum_failures=0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        assert scheduler.failure_count == 0
        assert scheduler.halt_reason is None

    def test_a_running_member_that_dies_after_a_halt_is_not_retried(self) -> None:
        scheduler, _, _ = build(
            ["a", "b"], worker_count=2, maximum_failures=0, retries=3, backoff=0.0
        )
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.SIMULATION)
        scheduler.report_failure(member_id="b", kind=FailureKind.CRASHED)
        assert scheduler.record("b").state is MemberState.STOPPED
        assert scheduler.is_done


class TestFailuresAtTheEnd:
    """A failure that comes with another event keeps what it was."""

    def test_a_member_that_timed_out_and_then_died_is_a_timeout_and_not_retried(self) -> None:
        scheduler, pool, clock = build(["a"], timeout=10.0, timeout_from_first_step=False)
        scheduler.advance()
        clock.now = 11.0
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED, message="killed")
        record = scheduler.record("a")
        assert (record.state, record.failure_kind) == (MemberState.FAILED, FailureKind.TIMEOUT)
        assert pool.launched_ids == ["a"]

    def test_a_crashed_member_waiting_for_a_retry_ends_failed_when_the_limit_is_reached(
        self,
    ) -> None:
        scheduler, _, _ = build(
            ["a", "b", "c"], worker_count=2, retries=1, backoff=60.0, maximum_failures=0
        )
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED, message="killed")
        scheduler.report_failure(member_id="b", kind=FailureKind.SIMULATION)
        record = scheduler.record("a")
        assert (record.state, record.failure_kind) == (MemberState.FAILED, FailureKind.CRASHED)
        assert record.message == "killed"
        assert scheduler.record("c").state is MemberState.SKIPPED


class TestStopping:
    """Members can be stopped one at a time, in groups, or all at once."""

    def test_a_pending_member_is_stopped_without_starting(self) -> None:
        scheduler, pool, _ = build(["a", "b"], worker_count=1)
        scheduler.stop_member(member_id="b", reason="not needed")
        scheduler.advance()
        record = scheduler.record("b")
        assert (record.state, record.reason) == (MemberState.STOPPED, "not needed")
        assert pool.launched_ids == ["a"]

    def test_a_running_member_is_asked_to_stop_and_ends_as_stopped(self) -> None:
        scheduler, pool, _ = build(["a", "b"], worker_count=2)
        scheduler.advance()
        scheduler.stop_members(member_ids=["a"], reason="enough")
        assert pool.stops == [("a", "enough")]
        scheduler.report_stopped(member_id="a")
        assert scheduler.record("a").state is MemberState.STOPPED
        assert scheduler.record("a").reason == "enough"
        assert scheduler.record("b").state is MemberState.RUNNING

    def test_stop_all_stops_the_running_and_the_pending_and_starts_nothing(self) -> None:
        scheduler, pool, _ = build(["a", "b", "c"], worker_count=1)
        scheduler.advance()
        scheduler.stop_all(reason="user")
        scheduler.report_stopped(member_id="a")
        scheduler.advance()
        assert set(states(scheduler).values()) == {MemberState.STOPPED}
        assert pool.launched_ids == ["a"]
        assert scheduler.is_done

    def test_a_stopped_member_that_ignores_the_request_is_killed_after_grace(self) -> None:
        scheduler, pool, clock = build(["a"], grace=5.0)
        scheduler.advance()
        scheduler.stop_member(member_id="a", reason="enough")
        clock.now = 5.0
        scheduler.advance()
        assert pool.kills == ["a"]
        assert scheduler.record("a").state is MemberState.STOPPED

    def test_a_member_stopped_by_request_that_crashes_is_not_retried(self) -> None:
        scheduler, pool, _ = build(["a"], retries=3, backoff=0.0)
        scheduler.advance()
        scheduler.stop_member(member_id="a")
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        scheduler.advance()
        assert scheduler.record("a").state is MemberState.STOPPED
        assert len(pool.launched) == 1

    def test_a_member_that_completes_despite_a_stop_request_is_finished(self) -> None:
        scheduler, _, _ = build(["a"])
        scheduler.advance()
        scheduler.stop_member(member_id="a")
        scheduler.report_completed(member_id="a")
        assert scheduler.record("a").state is MemberState.FINISHED

    def test_a_member_waiting_out_a_retry_can_be_stopped(self) -> None:
        scheduler, pool, clock = build(["a"], retries=1, backoff=50.0)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        scheduler.stop_member(member_id="a")
        clock.now = 100.0
        scheduler.advance()
        assert scheduler.record("a").state is MemberState.STOPPED
        assert len(pool.launched) == 1


class TestResume:
    """Members finished in an earlier run are not run again."""

    def test_finished_ids_are_recorded_and_not_launched(self) -> None:
        scheduler, pool, _ = build(
            ["a", "b", "c"], finished_ids=("a", "c", "unknown"), worker_count=3
        )
        scheduler.advance()
        assert pool.launched_ids == ["b"]
        records = {record.id: record for record in scheduler.records()}
        assert records["a"].state is MemberState.FINISHED and records["a"].resumed
        assert not records["b"].resumed

    def test_a_schedule_of_only_finished_members_is_done_at_once(self) -> None:
        scheduler, pool, _ = build(["a"], finished_ids=("a",))
        assert scheduler.is_done
        scheduler.advance()
        assert pool.launched == []

    def test_resumed_members_do_not_count_as_failures_or_use_workers(self) -> None:
        scheduler, _, _ = build(["a", "b"], finished_ids=("a",), worker_count=1)
        scheduler.advance()
        assert scheduler.running_ids == ["b"]
        assert scheduler.failure_count == 0


class TestBoundedMemory:
    """Finished members keep only a small record."""

    def test_records_hold_no_run_data_and_cut_messages(self) -> None:
        scheduler, _, _ = build([f"m{index}" for index in range(200)], worker_count=50)
        scheduler.advance()
        for member_id in scheduler.running_ids:
            scheduler.report_failure(
                member_id=member_id, kind=FailureKind.SIMULATION, message="e" * 100_000
            )
        for record in scheduler.records():
            assert record.message is None or len(record.message) <= 500


class TestOptionChecks:
    """Nonsense limits are refused."""

    @pytest.mark.parametrize(
        "options",
        [
            {"worker_count": 0},
            {"retries": -1},
            {"timeout": 0},
            {"maximum_failures": -1},
            {"backoff_factor": 0.5},
        ],
    )
    def test_bad_options_are_refused(self, options: dict) -> None:
        with pytest.raises(ValidationError):
            SchedulerOptions(**options)


class Unlisted(dict):
    """A mapping that can be asked for one entry and not for all."""

    def refuse(self) -> typing.NoReturn:
        raise AssertionError("every member was looked at")

    __iter__ = keys = values = items = refuse  # type: ignore[assignment]


class TestCostOfAPass:
    def test_a_pass_does_not_look_at_every_member(self) -> None:
        scheduler, pool, _ = build([str(index) for index in range(50)], worker_count=2)
        scheduler._entries = Unlisted(scheduler._entries)
        while not scheduler.is_done:
            scheduler.advance()
            scheduler.next_wakeup()
            scheduler.memory_in_use()
            for member_id in scheduler.running_ids:
                scheduler.report_completed(member_id=member_id)
        assert len(pool.launched) == 50


class TestTakeEnded:
    def test_each_member_is_given_out_once_in_the_order_they_ended(self) -> None:
        scheduler, _, _ = build(
            ["a", "b", "c", "d"], worker_count=2, finished_ids=("d",), retries=0
        )
        scheduler.advance()
        assert scheduler.take_ended() is None
        scheduler.report_failure(member_id="b", kind=FailureKind.CRASHED)
        scheduler.report_completed(member_id="a")
        scheduler.stop_member(member_id="c")
        taken = list(iter(scheduler.take_ended, None))
        assert [(record.id, record.state) for record in taken] == [
            ("b", MemberState.FAILED),
            ("a", MemberState.FINISHED),
            ("c", MemberState.STOPPED),
        ]
        assert scheduler.take_ended() is None

    def test_a_member_that_is_tried_again_has_not_ended(self) -> None:
        scheduler, _, _ = build(["a"], retries=1)
        scheduler.advance()
        scheduler.report_failure(member_id="a", kind=FailureKind.CRASHED)
        assert scheduler.take_ended() is None

    def test_a_failed_launch_with_no_delay_is_tried_at_once(self) -> None:
        scheduler, pool, clock = build(["a"], retries=1, backoff=0.0)
        pool.refuse_launch.add("a")
        scheduler.advance()
        assert scheduler.next_wakeup() == clock()
