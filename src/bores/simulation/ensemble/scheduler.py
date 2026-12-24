"""
The scheduling logic of an ensemble, with no processes and no clock of its own.

A `Scheduler` is a state machine over a queue of members. It decides which member starts when,
enforces the worker and memory limits, the per-member timeout, retries and the failure policy,
and keeps one small `MemberRecord` per member. It never starts a process, sleeps or reads the
time itself: it calls an injected `WorkerPool` to act, reads an injected clock, and is told what
happened through the `report_*` methods. A driver (a thread over real worker processes, or a test
with fake workers and a fake clock) loops:

1. feed events with `report_progress`, `report_completed`, `report_stopped`, `report_failure`;
2. call `advance()`, which handles timeouts and stop deadlines and launches what fits;
3. wait for an event or until `next_wakeup()`, and repeat until `is_done`.

Order: members start by descending `priority`, then in the order given. A member whose memory
does not fit holds the queue instead of letting smaller later ones jump ahead, so large members
are not starved. A member waiting out a retry delay is passed over.

Failures: a simulation or build error is final. A worker death, an out-of-memory kill or a timeout
is an infrastructure failure and is retried with backoff, up to `retries` times. Only a final
failure counts against `maximum_failures`; once the count is above it, pending members are
skipped and running ones are asked to stop.

Cost: a pass of the loop looks at the running members, those waiting out a delay and those it
launches, and never at all of them, so it takes no longer for ten thousand members than for ten.
"""

import collections
import enum
import heapq
import logging
import typing

import attrs

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.planning import MEBIBYTE, memory_allows_launch
from bores.types import Boolean, Integer, Number

__all__ = [
    "FailureKind",
    "MemberRecord",
    "MemberState",
    "Scheduler",
    "SchedulerMember",
    "SchedulerOptions",
    "WorkerPool",
]

logger = logging.getLogger(__name__)

MESSAGE_LIMIT = 500
"""Characters of a failure message a record keeps. The full text belongs in the member's log."""

PILOT_MEMORY = 1536 * MEBIBYTE
"""Bytes a worker can reach while it compiles the kernels, with nothing in the cache (measured)."""


class MemberState(enum.Enum):
    """Where a member is in the schedule."""

    PENDING = "pending"
    """Waiting to start, or waiting out a retry delay."""

    RUNNING = "running"
    """Handed to a worker and not yet ended."""

    FINISHED = "finished"
    """The run reached the end of its timer (or was resumed as already finished)."""

    FAILED = "failed"
    """Ended in a failure that was not retried, or ran out of retries."""

    STOPPED = "stopped"
    """Stopped by request before or during its run."""

    SKIPPED = "skipped"
    """Never started because the failure limit was reached."""


class FailureKind(enum.Enum):
    """Why a member failed."""

    SIMULATION = "simulation"
    """The run raised. Deterministic, so never retried."""

    BUILD = "build"
    """The case could not be built in the worker. Deterministic, so never retried."""

    CRASHED = "crashed"
    """The worker died or could not be started."""

    OUT_OF_MEMORY = "out_of_memory"
    """The worker was killed by the system or raised `MemoryError`."""

    TIMEOUT = "timeout"
    """The member ran longer than its time limit."""

    STORAGE = "storage"
    """A file of the member could not be written, such as a state or its summary vectors, or the
    disk is too full. Not retried unless named in `SchedulerOptions.retry_kinds`."""


TERMINAL_STATES = frozenset({
    MemberState.FINISHED,
    MemberState.FAILED,
    MemberState.STOPPED,
    MemberState.SKIPPED,
})
"""States a member does not leave."""


class WorkerPool(typing.Protocol):
    """
    What the scheduler needs from whatever runs members: three commands, no answers.

    Results come back through the scheduler's `report_*` methods.
    """

    def launch(self, *, member_id: str, attempt: Integer, is_gated: Boolean = False) -> None:
        """
        Start the member on a free worker. May raise, which the scheduler treats as a crash.

        A gated member does everything but its first solve: it is set up while the pilot compiles
        the kernels, and waits there until `release`.
        """
        ...

    def release(self, *, member_id: str) -> None:
        """Let a gated member go on to its first solve."""
        ...

    def request_stop(self, *, member_id: str, reason: str | None) -> None:
        """Ask the member to stop cleanly after its current step."""
        ...

    def kill(self, *, member_id: str) -> None:
        """End the member's worker at once."""
        ...


@attrs.frozen(kw_only=True)
class SchedulerMember:
    """One member as the scheduler sees it."""

    id: str
    """Unique id of the member."""

    memory: Integer = 0
    """Bytes the member is assumed to use while it runs, `0` if that is not known."""

    priority: Integer = 0
    """Members with a higher priority start first."""


@attrs.frozen(kw_only=True)
class SchedulerOptions:
    """The limits and policies of a schedule."""

    worker_count: Integer = 1
    """Members that may run at once."""

    memory_budget: Integer | None = None
    """Bytes all running members may use together, `None` for no limit. One member always runs."""

    timeout: Number | None = None
    """Seconds a member may run before it is asked to stop. `None` for no limit."""

    timeout_from_first_step: Boolean = True
    """
    Whether `timeout` counts from the member's first step instead of its launch. Before its first
    step a member may be compiling kernels, which can take many minutes with an empty cache and
    says nothing about the member. A member that never takes a step then has no limit.
    """

    build_timeout: Number | None = None
    """
    Seconds a member may take from its launch to its first step before it is asked to stop and fails
    with a timeout. `None` for no limit. With `timeout_from_first_step`, a member that hangs while
    its case is built or loaded has no other limit. The pilot compiles the kernels in that time, so
    leave room for it with an empty cache, which can take many minutes.
    """

    grace: Number = 10.0
    """Seconds between asking a member to stop and killing its worker. A stop waits for the step, or
    the case being built, to finish."""

    retries: Integer = 1
    """Times a member is started again after an infrastructure failure."""

    retry_kinds: frozenset[FailureKind] = frozenset({
        FailureKind.CRASHED,
        FailureKind.OUT_OF_MEMORY,
    })
    """
    Failure kinds that may be retried: a worker that died. A simulation or build error would fail
    the same way again, and so would a member that ran out of time, so they are not retried unless
    named here.
    """

    backoff: Number = 1.0
    """Seconds to wait before the first retry. Each later retry waits `backoff_factor` times more."""

    backoff_factor: Number = 2.0
    """Growth of the retry delay."""

    backoff_maximum: Number = 60.0
    """Longest retry delay, in seconds."""

    maximum_failures: Integer | None = None
    """Final failures tolerated. `None` never gives up, `0` stops at the first one."""

    pilot: Boolean | None = None
    """
    Let the first member take its first step before the others take theirs. It compiles what the
    kernel cache is missing, which the others would each compile again. The others are started
    meanwhile, build their cases and then wait for it, so with a cache that is full the wait is
    short and the setup is not lost. If the pilot ends without a step, another member that waits
    takes its place. `None` leaves the choice to the ensemble: yes with worker processes, no
    without. A `Scheduler` of its own takes it as no.
    """

    pilot_memory: Integer = PILOT_MEMORY
    """Bytes the pilot is assumed to use until its first progress report."""

    def __attrs_post_init__(self) -> None:
        if self.worker_count < 1:
            raise ValidationError(f"`worker_count` must be at least 1, got {self.worker_count}.")
        for name in ("retries", "backoff", "grace", "backoff_maximum"):
            if getattr(self, name) < 0:
                raise ValidationError(f"`{name}` must not be negative, got {getattr(self, name)}.")
        if self.backoff_factor < 1:
            raise ValidationError(
                f"`backoff_factor` must be at least 1, got {self.backoff_factor}."
            )
        if self.timeout is not None and self.timeout <= 0:
            raise ValidationError(f"`timeout` must be positive, got {self.timeout}.")
        if self.build_timeout is not None and self.build_timeout <= 0:
            raise ValidationError(f"`build_timeout` must be positive, got {self.build_timeout}.")
        if self.maximum_failures is not None and self.maximum_failures < 0:
            raise ValidationError(
                f"`maximum_failures` must not be negative, got {self.maximum_failures}."
            )


@attrs.frozen(kw_only=True)
class MemberRecord:
    """What the scheduler keeps of a member: small, and never its results."""

    id: str
    """Id of the member."""

    state: MemberState
    """Where the member is now."""

    attempts: Integer
    """Times the member was launched."""

    failure_kind: FailureKind | None = None
    """Why the member failed, for the last failure (also set on a member that then succeeded)."""

    message: str | None = None
    """The last failure message, cut to a few hundred characters."""

    reason: str | None = None
    """Why the member was stopped or skipped."""

    resumed: Boolean = False
    """The member was already finished in an earlier ensemble run and was not run again."""


@attrs.define(eq=False, kw_only=True)
class _Entry:
    """What the scheduler keeps about one member while the ensemble runs."""

    member: SchedulerMember
    """The member as it was given."""

    index: Integer
    """Where the member is in the list the ensemble was given."""

    rank: Integer = 0
    """Its place in the order the members start in."""

    state: MemberState = MemberState.PENDING
    """Where the member is now."""

    attempts: Integer = 0
    """Times the member was launched."""

    failure_kind: FailureKind | None = None
    """Why the member last failed, `None` if it never has."""

    message: str | None = None
    """The last failure message, cut to `MESSAGE_LIMIT` characters."""

    reason: str | None = None
    """Why the member was stopped or skipped."""

    resumed: Boolean = False
    """The member was finished in an earlier run and is not run again."""

    not_before: Number = 0.0
    """Clock time before which a member waiting to be tried again is not launched again."""

    started_at: Number = 0.0
    """Clock time at which the member was last launched."""

    memory: Integer = 0
    """Bytes the member is assumed to take while it runs, `0` when it is not running."""

    timeout_at: Number | None = None
    """Clock time at which the member is stopped for taking too long, `None` for no limit yet."""

    is_gated: Boolean = False
    """The member was started while the pilot had not taken a step, and waits for `release` before
    its first solve."""

    build_deadline: Number | None = None
    """Clock time by which the member has to take its first step, `None` for no limit or once it has."""

    stop_requested: Boolean = False
    """The member has been asked to stop and has not ended yet."""

    stop_deadline: Number | None = None
    """Clock time at which a member that was asked to stop is ended by force."""

    timed_out: Boolean = False
    """The member was asked to stop because it ran out of time, not because someone stopped it."""

    stop_reason: str | None = None
    """Why the member was asked to stop."""

    def record(self) -> MemberRecord:
        return MemberRecord(
            id=self.member.id,
            state=self.state,
            attempts=self.attempts,
            failure_kind=self.failure_kind,
            message=self.message,
            reason=self.reason,
            resumed=self.resumed,
        )


class Scheduler:
    """
    Decides which member runs when. See the module docstring for how a driver uses it.

    Not thread safe: one driver thread calls it.
    """

    def __init__(
        self,
        *,
        members: typing.Sequence[SchedulerMember],
        pool: WorkerPool,
        clock: typing.Callable[[], Number],
        options: SchedulerOptions | None = None,
        finished_ids: typing.Collection[str] = (),
    ) -> None:
        """
        :param members: The members, in the order they start (within one priority).
        :param pool: Runs the commands.
        :param clock: Returns a time in seconds that never goes back.
        :param options: Limits and policies.
        :param finished_ids: Ids already finished in an earlier ensemble run. They are recorded
            as finished and resumed, and not run again. Ids that match no member are ignored.
        :raises ValidationError: If member ids repeat.
        """
        self._pool = pool
        self._clock = clock
        self._options = options if options is not None else SchedulerOptions()
        self._entries: dict[str, _Entry] = {}
        for index, member in enumerate(members):
            if member.id in self._entries:
                raise ValidationError(f"Member id {member.id!r} is used more than once.")
            self._entries[member.id] = _Entry(member=member, index=index)

        for member_id in finished_ids:
            entry = self._entries.get(member_id)
            if entry is not None:
                entry.state = MemberState.FINISHED
                entry.resumed = True

        order = sorted(
            self._entries.values(), key=lambda entry: (-entry.member.priority, entry.index)
        )
        for rank, entry in enumerate(order):
            entry.rank = rank

        self._running: dict[str, _Entry] = {}
        self._ready: list[tuple[Integer, _Entry]] = [
            (entry.rank, entry) for entry in order if entry.state is MemberState.PENDING
        ]
        """Heap, by rank, of the members that may start. One that was stopped while it waited stays
        until it comes up."""
        self._delayed: dict[str, _Entry] = {}
        """The members that wait out a retry delay."""
        self._ended: collections.deque[_Entry] = collections.deque()
        """The members that ended and that `take_ended` has not given out."""
        self._retried: collections.deque[MemberRecord] = collections.deque()
        """The members that were launched again and that `take_retried` has not given out."""
        self._open_count = len(self._ready)
        """Members that have not ended."""
        self._worker_limit = int(self._options.worker_count)
        self._failure_count = 0
        self._halt_reason: str | None = None
        self._pilot_id: str | None = None
        self._pilot_done = not self._options.pilot
        self._default_memory = 0

    @property
    def options(self) -> SchedulerOptions:
        """The limits and policies in force."""
        return self._options

    @property
    def worker_limit(self) -> int:
        """Members allowed at once now. It falls by one, to a minimum of one, after each
        out-of-memory failure."""
        return self._worker_limit

    @property
    def failure_count(self) -> int:
        """Members that ended in a final failure."""
        return self._failure_count

    @property
    def halt_reason(self) -> str | None:
        """Why the schedule stopped starting members (failure limit or stop-all), if it did."""
        return self._halt_reason

    @property
    def is_done(self) -> Boolean:
        """`True` when no member is pending or running."""
        return self._open_count == 0

    @property
    def running_ids(self) -> list[str]:
        """Ids of the running members, in start order of the queue."""
        return [entry.member.id for entry in self._get_running()]

    def record(self, member_id: str) -> MemberRecord:
        """
        :param member_id: Id of a member.
        :returns: A snapshot of its record.
        :raises KeyError: If there is no such member.
        """
        return self._entry(member_id).record()

    def records(self) -> list[MemberRecord]:
        """
        :returns: Snapshots of every record, in the order the members were given.
        """
        return [entry.record() for entry in self._entries.values()]

    def take_ended(self) -> MemberRecord | None:
        """
        Gives out each member that has ended once, in the order they did. Those that were finished
        before the schedule began are left out.

        :returns: The record of the next one, `None` if there is no other so far.
        """
        return self._ended.popleft().record() if self._ended else None

    def take_retried(self) -> MemberRecord | None:
        """
        Gives out each launch of a member that failed before, once, in the order they happened.

        :returns: The record of the next such member, whose `attempts` is the new attempt and whose
            failure is what the one before it failed with, `None` if there is no other so far.
        """
        return self._retried.popleft() if self._retried else None

    def counts(self) -> dict[MemberState, int]:
        """
        :returns: How many members are in each state (every state is present).
        """
        counts = {state: 0 for state in MemberState}
        for entry in self._entries.values():
            counts[entry.state] += 1
        return counts

    def memory_in_use(self) -> int:
        """
        :returns: Bytes the running members are assumed to use.
        """
        return sum(int(entry.memory) for entry in self._running.values())

    def next_wakeup(self) -> Number | None:
        """
        Says when to call `advance` again. A retry whose delay was over at the last `advance` and that
        did not start was held back by the limits, so it waits for a member to end and not for the
        clock.

        :returns: The earliest time `advance` has something to do without a new event (a timeout,
            a stop deadline or the end of a retry delay), or `None` if nothing is timed.
        """
        times = [entry.not_before for entry in self._delayed.values()]
        for entry in self._running.values():
            if entry.stop_deadline is not None:
                times.append(entry.stop_deadline)
            if entry.timeout_at is not None and not entry.stop_requested:
                times.append(entry.timeout_at)
            if entry.build_deadline is not None and not entry.stop_requested:
                times.append(entry.build_deadline)
        return min(times) if times else None

    def advance(self) -> None:
        """Act on the clock: ask overdue members to stop, kill those past their grace, and launch
        as many pending members as the limits allow."""
        now = self._clock()
        for entry in self._get_running():
            if (
                entry.timeout_at is not None
                and not entry.stop_requested
                and now >= entry.timeout_at
            ):
                entry.timed_out = True
                self._ask_to_stop(entry=entry, reason="Timed out.", now=now)
            elif (
                entry.build_deadline is not None
                and not entry.stop_requested
                and now >= entry.build_deadline
            ):
                entry.timed_out = True
                self._ask_to_stop(entry=entry, reason="Took no step in time.", now=now)
            elif entry.stop_deadline is not None and now >= entry.stop_deadline:
                self._kill(entry=entry, now=now)

        if self._halt_reason is None:
            self._launch_pending(now=now)

    def report_progress(self, *, member_id: str) -> None:
        """
        Tell the scheduler a member took a step. The first report of an attempt starts its timeout,
        if that counts from the first step, and the first report of the pilot lets the others
        start.

        :param member_id: Id of the member.
        """
        entry = self._entry(member_id)
        if entry.state is not MemberState.RUNNING:
            return
        entry.build_deadline = None
        if entry.timeout_at is None and self._options.timeout is not None:
            entry.timeout_at = self._clock() + self._options.timeout
        if member_id == self._pilot_id and not self._pilot_done:
            self._pilot_done = True
            entry.memory = self._assumed_memory(entry)
            for gated in self._get_running():
                if gated.is_gated:
                    self._release(entry=gated)

    def set_default_memory(self, *, memory: Integer) -> None:
        """
        Sets what is assumed for the members that say nothing about their memory. Members that run
        already are left as they are.

        :param memory: Bytes such a member is assumed to use.
        """
        self._default_memory = int(memory)

    def report_memory(self, *, member_id: str, memory: Integer) -> None:
        """
        Replace a running member's assumed memory with a measurement.

        :param member_id: Id of the member.
        :param memory: Bytes it uses.
        """
        entry = self._entry(member_id)
        if entry.state is MemberState.RUNNING:
            entry.memory = int(memory)

    def report_completed(self, *, member_id: str) -> None:
        """
        Tell the scheduler a member's run reached the end of its timer.

        :param member_id: Id of the member. A report for a member that is not running is ignored.
        """
        entry = self._entry(member_id)
        if entry.state is MemberState.RUNNING:
            self._end(entry=entry, state=MemberState.FINISHED)

    def report_stopped(self, *, member_id: str, reason: str | None = None) -> None:
        """
        Tell the scheduler a member's run ended early because it was stopped. If the scheduler
        stopped it for a timeout, that is a timeout failure.

        :param member_id: Id of the member. A report for a member that is not running is ignored.
        :param reason: Why it stopped, if the worker said.
        """
        entry = self._entry(member_id)
        if entry.state is not MemberState.RUNNING:
            return
        if entry.timed_out:
            self._fail(
                entry=entry, kind=FailureKind.TIMEOUT, message=entry.stop_reason or "Timed out."
            )
        else:
            entry.reason = entry.stop_reason or reason
            self._end(entry=entry, state=MemberState.STOPPED)

    def report_failure(self, *, member_id: str, kind: FailureKind, message: str = "") -> None:
        """
        Tell the scheduler a member failed.

        :param member_id: Id of the member. A report for a member that is not running is ignored.
        :param kind: Why it failed.
        :param message: What went wrong, kept cut to a few hundred characters.
        """
        entry = self._entry(member_id)
        if entry.state is MemberState.RUNNING:
            self._fail(entry=entry, kind=kind, message=message)

    def stop_member(self, *, member_id: str, reason: str | None = None) -> None:
        """
        Stop one member: a pending one will not start, a running one is asked to stop.

        :param member_id: Id of the member. A member that has ended is left alone.
        :param reason: Why, recorded on the member.
        """
        self.stop_members(member_ids=[member_id], reason=reason)

    def stop_members(self, *, member_ids: typing.Iterable[str], reason: str | None = None) -> None:
        """
        Stop several members.

        :param member_ids: Ids of the members.
        :param reason: Why, recorded on each.
        """
        now = self._clock()
        for member_id in member_ids:
            entry = self._entry(member_id)
            if entry.state is MemberState.PENDING:
                entry.reason = reason
                self._end(entry=entry, state=MemberState.STOPPED)
            elif entry.state is MemberState.RUNNING and not entry.stop_requested:
                self._ask_to_stop(entry=entry, reason=reason, now=now)

    def stop_all(self, *, reason: str | None = None) -> None:
        """
        Stop everything: no member starts again, and the running ones are asked to stop.

        :param reason: Why, recorded on each member that did not finish.
        """
        if self._halt_reason is None:
            self._halt_reason = reason or "Stopped."
        self._halt(reason=reason or "Stopped.", pending_state=MemberState.STOPPED)

    def _entry(self, member_id: str) -> _Entry:
        try:
            return self._entries[member_id]
        except KeyError:
            raise KeyError(f"No member with id {member_id!r}.") from None

    def _get_running(self) -> list[_Entry]:
        """The running members in the order of the queue, as a list, since acting on one can end it."""
        return sorted(self._running.values(), key=lambda entry: entry.rank)

    def _assumed_memory(self, entry: _Entry) -> int:
        return int(entry.member.memory or self._default_memory)

    def _halt(self, *, reason: str, pending_state: MemberState) -> None:
        now = self._clock()
        waiting = [*(entry for _, entry in self._ready), *self._delayed.values()]
        for entry in sorted(waiting, key=lambda entry: entry.index):
            if entry.state is MemberState.PENDING:
                entry.reason = reason
                if entry.failure_kind is not None and pending_state is MemberState.SKIPPED:
                    # It failed and waited to be tried again. That failure is what it ended with
                    self._end(entry=entry, state=MemberState.FAILED)
                    continue
                self._end(entry=entry, state=pending_state)
        self._ready.clear()
        for entry in self._get_running():
            if not entry.stop_requested:
                self._ask_to_stop(entry=entry, reason=reason, now=now)

    def _ask_to_stop(self, *, entry: _Entry, reason: str | None, now: Number) -> None:
        entry.stop_requested = True
        entry.stop_reason = reason
        entry.stop_deadline = now + self._options.grace
        try:
            self._pool.request_stop(member_id=entry.member.id, reason=reason)
        except Exception:
            logger.exception("Could not ask member %r to stop; killing it.", entry.member.id)
            self._kill(entry=entry, now=now)

    def _kill(self, *, entry: _Entry, now: Number) -> None:
        try:
            self._pool.kill(member_id=entry.member.id)
        except Exception:
            logger.exception("Could not kill member %r.", entry.member.id)
        if entry.timed_out:
            self._fail(entry=entry, kind=FailureKind.TIMEOUT, message="Timed out and was killed.")
        else:
            entry.reason = entry.stop_reason
            self._end(entry=entry, state=MemberState.STOPPED)

    def _end(self, *, entry: _Entry, state: MemberState) -> None:
        """Takes a member out of the running or waiting ones. `PENDING` is one that is tried again."""
        entry.state = state
        self._running.pop(entry.member.id, None)
        self._delayed.pop(entry.member.id, None)
        if state in TERMINAL_STATES:
            self._open_count -= 1
            self._ended.append(entry)
        entry.memory = 0
        entry.timeout_at = None
        entry.build_deadline = None
        entry.stop_deadline = None
        entry.is_gated = False
        if entry.member.id == self._pilot_id and not self._pilot_done:
            # It says nothing about the kernels, so another member is the pilot: one that waits
            # already, or else the next to start
            self._pilot_id = None
            waiting = [other for other in self._get_running() if other.is_gated]
            if waiting:
                self._pilot_id = waiting[0].member.id
                waiting[0].memory = max(waiting[0].memory, int(self._options.pilot_memory))
                self._release(entry=waiting[0])

    def _fail(self, *, entry: _Entry, kind: FailureKind, message: str) -> None:
        entry.failure_kind = kind
        entry.message = message[:MESSAGE_LIMIT]
        if entry.timed_out and kind is not FailureKind.TIMEOUT:
            # It was asked to stop for taking too long and then died, say by being killed. Its
            # time ran out, which is not repeated, and not the crash
            kind = FailureKind.TIMEOUT
            entry.failure_kind = kind
        was_stopping = entry.stop_requested and not entry.timed_out
        retries_used = entry.attempts - 1
        if kind is FailureKind.OUT_OF_MEMORY and self._worker_limit > 1:
            self._worker_limit -= 1

        retry = (
            kind in self._options.retry_kinds
            and retries_used < self._options.retries
            and self._halt_reason is None
            and not was_stopping
        )
        state = MemberState.PENDING if retry else MemberState.FAILED
        if was_stopping:
            # The user asked for the stop, so the failure is how it ended, not a policy matter
            state, entry.reason = MemberState.STOPPED, entry.stop_reason
        self._end(entry=entry, state=state)
        entry.stop_requested = False
        entry.timed_out = False
        if retry:
            delay = min(
                self._options.backoff * self._options.backoff_factor**retries_used,
                self._options.backoff_maximum,
            )
            entry.not_before = self._clock() + delay
            self._delayed[entry.member.id] = entry
            return

        if was_stopping:
            return

        self._failure_count += 1
        limit = self._options.maximum_failures
        if limit is not None and self._failure_count > limit and self._halt_reason is None:
            self._halt_reason = f"Stopped after {self._failure_count} failed members."
            self._halt(reason=self._halt_reason, pending_state=MemberState.SKIPPED)

    def _launch_pending(self, *, now: Number) -> None:
        for entry in [entry for entry in self._delayed.values() if entry.not_before <= now]:
            del self._delayed[entry.member.id]
            heapq.heappush(self._ready, (entry.rank, entry))

        while self._ready and self._halt_reason is None:
            _, entry = self._ready[0]
            if entry.state is not MemberState.PENDING:
                heapq.heappop(self._ready)
                continue

            running_count = len(self._running)
            if running_count >= self._worker_limit:
                return
            if not memory_allows_launch(
                memory_in_use=self.memory_in_use(),
                member_memory=self._assumed_memory(entry),
                memory_budget=self._options.memory_budget,
                running_count=running_count,
            ):
                return

            heapq.heappop(self._ready)
            self._launch(entry=entry, now=now)

    def _release(self, *, entry: _Entry) -> None:
        """Lets a gated member go on, and starts its time to its first step."""
        entry.is_gated = False
        if self._options.build_timeout is not None:
            entry.build_deadline = self._clock() + self._options.build_timeout
        try:
            self._pool.release(member_id=entry.member.id)
        except Exception:
            logger.exception("Could not release member %r.", entry.member.id)

    def _launch(self, *, entry: _Entry, now: Number) -> None:
        entry.state = MemberState.RUNNING
        self._running[entry.member.id] = entry
        entry.attempts += 1
        if entry.attempts > 1:
            self._retried.append(entry.record())
        entry.started_at = now
        entry.memory = self._assumed_memory(entry)
        entry.not_before = 0.0
        entry.timeout_at = None
        if self._options.timeout is not None and not self._options.timeout_from_first_step:
            entry.timeout_at = now + self._options.timeout
        if self._options.build_timeout is not None:
            entry.build_deadline = now + self._options.build_timeout

        if not self._pilot_done and self._pilot_id is None:
            self._pilot_id = entry.member.id
            entry.memory = max(entry.memory, int(self._options.pilot_memory))
        elif not self._pilot_done:
            entry.is_gated = True
            # Its time to its first step starts when it is let go, not while the pilot compiles
            entry.build_deadline = None
        try:
            self._pool.launch(
                member_id=entry.member.id, attempt=entry.attempts, is_gated=entry.is_gated
            )
        except Exception as error:
            logger.exception("Could not launch member %r.", entry.member.id)
            self._fail(entry=entry, kind=FailureKind.CRASHED, message=f"Launch failed: {error}")
