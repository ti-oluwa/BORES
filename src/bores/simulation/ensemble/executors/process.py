"""
Runs the members of an ensemble in worker processes, several at once.

`ProcessExecutor` is the `Executor` behind `Ensemble(executor="process")`. It starts workers as
members need them, reuses them, listens to all of them with one `wait`, and notices when one dies.
`worker` has both sides of one worker, the process and the parent's handle on it, and `interrupts`
is how Ctrl-C ends an ensemble. Everything here happens in the thread that iterates over
the ensemble, except `wake`.

**Starting.** Workers are always spawned, on every platform. Forking copies numba's threading layer
in a state it cannot continue from, and a fork server would not see a worker's thread budget.

**The pilot.** With kernels that are not cached, the first member compiles them and the others would
compile them again. So the first member, the pilot, takes its first step before the others take
theirs. The others are started at once, though: their workers import BORES, load and build their cases,
and then wait (`release`) until the pilot has taken a step. The wait is short with a full cache, and
what could be done meanwhile is done. A few kernels that run while a case is set up, before the wait,
may still be compiled by more than one worker with an empty cache.

**Workers x threads.** `plan_execution` keeps their product within the physical cores and the
members within the memory. The BLAS and OpenMP variables are set around the start of a process, and
the worker itself limits numba.

**Replacing.** A worker is replaced after a member that failed, since what broke the member may have
broken the process (after a `MemoryError` the next members failed too when it was kept). The one
exception is an ordinary Python exception raised while the member's case is built or checked, before
its run starts, such as a bad deck, a build function that raises or a case that fails its validation:
it says something about the member and not about the process, so the worker goes on with the next
member and the import, the kernels and the parsed deck are not paid for again. A crash, a signal, a
lack of memory, a time limit, an exit of the build function, a stop and a failure after the run began
still replace it. A worker is also replaced when its memory stays `Ensemble.growth_limit` times above
that after its first member.

**Names.** The process of the third worker started for ensemble `kv` is `kv-worker-3`, and its
threads are `kv-worker-3-receiver` and `kv-worker-3-sender`. A replacement has a new number. They are
the names Python knows, so logs, tracebacks and `py-spy` show them. `ps` and `top` list the command
line, which is the same for all.

**Interrupts.** While the ensemble's own code runs, `InterruptWatch` takes the place of the Ctrl-C
and SIGTERM handlers. It counts and wakes the `wait`, and raises nothing in the middle of a message.
The first press raises `KeyboardInterrupt` from `wait`, which closes the ensemble: its members are
asked to stop and get `SchedulerOptions.grace` seconds. Another press ends the workers at once. A
third one raises where it comes, which gets out of an observer that hangs but may leave results
unwritten. In the caller's loop body the caller's own handlers are back.

A SIGTERM that also goes to the workers, as when the time of a cluster job is up, has them stop their
members in order. One sent to a single worker stops its member, and the others go on.

**Platforms.** This has run on Linux only. For Windows and macOS it follows the source of Python
3.10 to 3.13 and Microsoft's documentation, and the Windows branches are tested on Linux with
stand-ins. The CI runs the real thing on both. Until it has, take what follows as read and not seen.

On Windows a worker inherits that Ctrl-C is ignored and later ignores Ctrl-Break by itself. In the
parent a Ctrl-C ends the `wait` with an `InterruptedError`, and a Ctrl-Break is noticed within
`SIGNAL_CHECK_INTERVAL`. Closing the console ends all processes at once. Pipe handles are not
inherited, so a worker sees the end of its pipe when the parent dies, as elsewhere. In a virtual
environment Python starts the real interpreter and not the launcher, so `kill` reaches the worker.
Exit codes are unsigned and are not signals, and a killed worker has -15. One `wait` takes at most 63
handles, and from Python 3.13 more than 60 are waited for in another way, so `plan_execution` allows
29 workers.

macOS has the POSIX behaviour, with no control groups, CPU affinity or `malloc_trim`.
"""

import collections
import contextlib
import errno
import logging
import multiprocessing
import pickle
import shutil
import sys
import tempfile
import threading
import time as clock
import typing
import weakref
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_for_any
from pathlib import Path

import attrs
import numpy as np

from bores.constants import Constant, get_constant_overrides
from bores.errors import EnsembleError, ValidationError
from bores.precision import get_dtype
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberProgressed,
)
from bores.simulation.ensemble.executors.cache_lock import install_numba_cache_lock
from bores.simulation.ensemble.executors.interrupts import InterruptWatch, limit_wait
from bores.simulation.ensemble.executors.worker import (
    MISSING_GUARD,
    WINDOWS_INTERRUPTED,
    MemberReport,
    ReleaseRequest,
    RunAssignment,
    StopRequest,
    WorkerMessage,
    WorkerOutput,
    WorkerProcess,
    WorkerReady,
    WorkerSettings,
    classify_exit,
    exceeds_baseline,
    is_building_error,
    name_worker,
)
from bores.simulation.ensemble.members import Member, count_active_cells, estimate_memory
from bores.simulation.ensemble.resources.planning import (
    MEBIBYTE,
    estimate_member_memory,
    plan_execution,
)
from bores.simulation.ensemble.resources.system import available_memory, detect_system_info
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.scheduler import PILOT_MEMORY, FailureKind, MemberState
from bores.types import Boolean, Integer, Number
from bores.units import get_unit_system

__all__ = ["ProcessExecutor"]

logger = logging.getLogger(__name__)


def get_picklable_overrides() -> dict[str, Constant]:
    """
    The constants that differ from the defaults and can be sent to a worker. One that cannot is
    left out with a warning, as the ensemble can still run.

    :returns: The constants by name.
    """
    overrides: dict[str, Constant] = {}
    for name, constant in get_constant_overrides().items():
        try:
            pickle.dumps(constant)
        except Exception as error:
            logger.warning(
                "The constant %r cannot be sent to the worker processes, which use its default: %s",
                name,
                error,
            )
        else:
            overrides[name] = constant
    return overrides


BROKEN_PIPE_ERRORS = (errno.EPIPE, errno.EINVAL)
"""What writing to a process that is gone gives: `EPIPE`, or on Windows also `EINVAL`."""


def _describe_unpicklable(*, what: str, error: Exception) -> str:
    """Says that something cannot be sent to a worker, and what to do about it."""
    return (
        f"{what} cannot be sent to a worker process: {error}. Use functions and classes from the "
        "top level of a module, no lambdas or local ones, give a member that is hard to pickle as "
        "a function that builds its case, or use `executor='serial'`."
    )


class ProcessExecutor:
    """Runs members in worker processes. See the module docstring."""

    uses_pilot: Boolean = True
    """Several workers with an empty kernel cache would each compile the same kernels."""

    def __init__(
        self, *, ensemble: Ensemble, shared: typing.Mapping[str, typing.Any] | None = None
    ) -> None:
        """
        Plans the workers. None is started.

        :param ensemble: The ensemble, for its members and limits.
        :param shared: What every member gets besides its own case, by name. It is only checked.
        :raises ValidationError: If this is a worker process itself, a limit is not positive, or
            something in `shared` cannot be sent to a worker.
        """
        if multiprocessing.current_process().daemon:
            raise ValidationError(
                "An ensemble cannot use worker processes inside a worker process. Use "
                "`executor='serial'` there."
            )
        for name, value in (shared or {}).items():
            try:
                pickle.dumps(value)
            except Exception as error:
                raise ValidationError(
                    _describe_unpicklable(what=f"`{name}`", error=error)
                ) from error

        self.info = detect_system_info()
        self._ensemble = ensemble
        self.grace = ensemble.scheduler_options.grace
        self.growth_limit = ensemble.growth_limit
        self.low_memory = ensemble.low_memory
        self.exit_timeout = ensemble.exit_timeout
        self.worker_memory_floor = ensemble.worker_memory_floor
        self.ensemble_name = ensemble.name
        self.precision = np.dtype(get_dtype()).name
        """The storage precision of the process that made the executor."""
        self.constants = get_picklable_overrides()
        """The constants that differ from the defaults where the executor was made."""
        self.unit_system = get_unit_system()
        """The unit system active where the executor was made."""
        self.plan_for(members=ensemble.members)

        self._jobs: typing.Mapping[str, MemberJob] = {}
        self._workers: list[WorkerProcess] = []
        """Workers that run a member or can."""
        self._dismissed: list[WorkerProcess] = []
        """Workers that are on their way out."""
        self._start_count = 0
        """Workers started so far, replacements included."""
        self._events: collections.deque[MemberEvent] = collections.deque()
        """Events not handed over yet."""
        self._directory: Path | None = None
        """Holds the pickled jobs no worker has read yet."""
        self._file_count = 0
        self._has_started_one = False
        """Whether any worker has come up, so the script that starts them is sound."""
        self._start_error: EnsembleError | None = None
        """Why no worker can come up, if `launch` found out. `wait` raises it."""
        self._is_closed = False

        self._wake_lock = threading.RLock()
        """Reentrant, since a signal handler can interrupt its owner."""
        self._is_woken = False
        self._wake_reader: Connection | None = None
        self._wake_writer: Connection | None = None
        self.interrupts = InterruptWatch(wake=self.wake)

    def plan_for(self, *, members: typing.Sequence[Member]) -> None:
        """
        Plans the workers and threads for the members that are to run. A resumed ensemble has fewer
        than it has, and a plan for all of them would start workers that have nothing to do.

        :param members: The members to run.
        :raises ValidationError: If a limit of the ensemble is not positive.
        """
        ensemble = self._ensemble
        cases = [member.case for member in members if isinstance(member.case, SimulationCase)]
        # Whether threads help is only known if every member's size is
        cell_counts = (
            [count_active_cells(case) for case in cases] if len(cases) == len(members) else []
        )
        floor = estimate_member_memory(
            cell_count=0,
            worker_floor=ensemble.worker_memory_floor,
            memory_per_cell=ensemble.planned_memory_per_cell,
        )
        self.plan = plan_execution(
            member_count=len(members),
            info=self.info,
            cell_counts=cell_counts,
            member_memory=max(
                (
                    estimate_memory(
                        member,
                        worker_floor=ensemble.worker_memory_floor,
                        memory_per_cell=ensemble.planned_memory_per_cell,
                    )
                    or floor
                    for member in members
                ),
                default=floor,
            ),
            worker_count=ensemble.worker_count,
            thread_count=ensemble.thread_count,
            memory_budget=ensemble.memory_budget,
            serial_row_limit=ensemble.serial_row_limit,
            memory_fraction=ensemble.memory_fraction,
            worker_floor=ensemble.worker_memory_floor,
            memory_per_cell=ensemble.planned_memory_per_cell,
        )
        self.worker_count: Integer = self.plan.worker_count
        self.thread_count: Integer | None = self.plan.thread_count
        self.memory_budget: Integer | None = self.plan.memory_budget
        self.settings = WorkerSettings(
            thread_count=self.plan.thread_count,
            grace=self.grace,
            precision=self.precision,
            constants=self.constants,
            unit_system=self.unit_system,
        )
        """What the workers have in common. Each gets a name besides."""

    def guard(self) -> typing.ContextManager[None]:
        """
        :returns: The context manager that holds off Ctrl-C, see `InterruptWatch.guard`.
        """
        return self.interrupts.guard()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """
        :param jobs: The jobs, by member id.
        """
        self._jobs = jobs
        self._wake_reader, self._wake_writer = multiprocessing.Pipe(duplex=False)
        self._directory = Path(tempfile.mkdtemp(prefix="bores-jobs-"))
        # For a program that ends without closing the ensemble. A killed one leaves it
        weakref.finalize(self, shutil.rmtree, self._directory, ignore_errors=True)
        # The caller's loop may compile while the workers do
        install_numba_cache_lock()
        logger.info(
            "Up to %d workers with %d threads each and %d MiB in all (limited by %s).",
            self.plan.worker_count,
            self.plan.thread_count,
            self.plan.memory_budget // MEBIBYTE,
            self.plan.limited_by,
        )
        free = available_memory(info=self.info)
        if jobs and free < PILOT_MEMORY:
            logger.warning(
                "Only %d MiB of memory is free. Compiling the kernels, if they are not cached, can "
                "take %d.",
                free // MEBIBYTE,
                PILOT_MEMORY // MEBIBYTE,
            )

    def launch(self, *, member_id: str, attempt: Integer, is_gated: Boolean = False) -> None:
        """
        Hands a member to a free worker, or to a new one. A member that cannot be pickled fails.

        :param member_id: Id of the member.
        :param attempt: Which attempt it is, from 1.
        :param is_gated: Whether the worker waits for `release` before the first solve of the member,
            while the pilot compiles the kernels.
        :raises OSError: If the job cannot be written or no worker can be started.
        """
        assert self._directory is not None, "the executor is not open"
        job = self._jobs[member_id]
        self._file_count += 1
        path = self._directory / f"{self._file_count}.pickle"
        try:
            with open(path, "wb") as file:
                pickle.dump(job, file, protocol=pickle.HIGHEST_PROTOCOL)
        except (OSError, MemoryError) as error:
            # The disk of the temporary directory is full, or there is no memory to pickle. Another
            # worker would not help, and it is not a crash of the worker, so it is not tried again
            # as one
            path.unlink(missing_ok=True)
            is_memory = isinstance(error, MemoryError)
            failure = MemberFailure(
                kind=FailureKind.OUT_OF_MEMORY if is_memory else FailureKind.BUILD,
                error_type=type(error).__name__,
                message=(
                    f"The job of member {member_id!r} could not be written to {self._directory}: "
                    f"{error or type(error).__name__}. Free space there, or set TMPDIR."
                ),
            )
            self._report_failure(member_id=member_id, attempt=attempt, failure=failure)
            return
        except Exception as error:
            path.unlink(missing_ok=True)
            failure = MemberFailure(
                kind=FailureKind.BUILD,
                error_type=type(error).__name__,
                message=_describe_unpicklable(what=f"Member {member_id!r}", error=error),
            )
            self._report_failure(member_id=member_id, attempt=attempt, failure=failure)
            return

        assignment = RunAssignment(
            member_id=member_id,
            run_id=job.run_id,
            attempt=attempt,
            path=path,
            is_gated=is_gated,
        )
        for worker in [worker for worker in self._workers if worker.assignment is None]:
            try:
                worker.send(assignment)
            except OSError:
                # It died while it had nothing to do
                self._dismiss(worker)
                continue
            worker.assignment = assignment
            return

        self._start_count += 1
        name = name_worker(ensemble_name=self.ensemble_name, number=self._start_count)
        try:
            worker = WorkerProcess(settings=attrs.evolve(self.settings, name=name))
        except OSError as error:
            if self._has_started_one or error.errno not in BROKEN_PIPE_ERRORS:
                raise
            # It ended before it had read what it was sent, which takes longer than the pipe holds
            # if the module search path is long. The scheduler would only try again
            self._start_error = self._make_start_error()
            return

        self._workers.append(worker)
        worker.assignment = assignment
        with contextlib.suppress(OSError):
            # If it is dead already, `wait` finds out and says so
            worker.send(assignment)

    def release(self, *, member_id: str) -> None:
        """
        Lets a member that was launched gated go on to its first solve.

        :param member_id: Id of the member. One that does not run is ignored.
        """
        worker = self._find_worker(member_id)
        if worker is not None:
            with contextlib.suppress(OSError):
                worker.send(ReleaseRequest(member_id=member_id))

    def request_stop(self, *, member_id: str, reason: str | None) -> None:
        """
        Asks a member to stop after its step.

        :param member_id: Id of the member. One that does not run is ignored.
        :param reason: Why.
        """
        worker = self._find_worker(member_id)
        if worker is not None:
            with contextlib.suppress(OSError):
                worker.send(StopRequest(member_id=member_id, reason=reason))

    def kill(self, *, member_id: str) -> None:
        """
        Ends a member's worker at once.

        :param member_id: Id of the member. One that does not run is ignored.
        """
        worker = self._find_worker(member_id)
        if worker is not None:
            self._workers.remove(worker)
            worker.end(timeout=0)

    def wait(self, *, timeout: Number | None) -> typing.Sequence[MemberEvent]:
        """
        Waits for the workers.

        :param timeout: Seconds to wait at most, `None` for no limit.
        :returns: The events that came in. Of a member's progress only the latest.
        :raises KeyboardInterrupt: After a Ctrl-C.
        :raises SystemExit: After a SIGTERM, or a Ctrl-Break on Windows.
        :raises EnsembleError: If worker processes cannot come up at all.
        """
        self.interrupts.raise_pending()
        if self._start_error is not None:
            raise self._start_error
        if not self._events:
            self._listen(timeout=timeout)
            self._reap()
            # Events that came in as well are kept for `close`
            self.interrupts.raise_pending()
        events = tuple(self._events)
        self._events.clear()
        return events

    def wake(self) -> None:
        """Ends the `wait` that is going, or the next one. For any thread and signal handler."""
        with self._wake_lock:
            if self._is_woken or self._wake_writer is None:
                return

            self._is_woken = True
            with contextlib.suppress(OSError):
                self._wake_writer.send_bytes(b"x")

    def close(self) -> typing.Sequence[MemberEvent]:
        """
        Ends every worker. The members that still run get the grace period to stop, unless the user
        interrupts again. No process, pipe or file is left.

        :returns: How those members ended, and any other event not handed over yet.
        """
        if self._is_closed:
            return ()

        self._is_closed = True
        earlier = self.interrupts.count
        deadline = clock.monotonic() + float(self.grace)
        for worker in self._workers:
            worker.dismiss()

        try:
            while any(worker.assignment is not None for worker in self._workers):
                remaining = deadline - clock.monotonic()
                if remaining <= 0 or self.interrupts.count > earlier:
                    break
                self._listen(timeout=remaining)
        finally:
            for worker in self._workers:
                if worker.assignment is not None:
                    worker.process.kill()

            for worker in (*self._workers, *self._dismissed):
                worker.end(timeout=self.exit_timeout)

            self._workers.clear()
            self._dismissed.clear()
            with self._wake_lock:
                for connection in (self._wake_reader, self._wake_writer):
                    if connection is not None:
                        connection.close()
                self._wake_reader = self._wake_writer = None

            if self._directory is not None:
                shutil.rmtree(self._directory, ignore_errors=True)

        events = tuple(self._events)
        self._events.clear()
        return events

    def _find_worker(self, member_id: str) -> WorkerProcess | None:
        """The worker that runs a member."""
        for worker in self._workers:
            if worker.assignment is not None and worker.assignment.member_id == member_id:
                return worker
        return None

    def _listen(self, *, timeout: Number | None) -> None:
        """Waits until a worker or `wake` has something, and takes in what there is."""
        assert self._wake_reader is not None, "the executor is not open"
        sources: list[typing.Any] = [self._wake_reader]
        for worker in self._workers:
            sources.extend((worker.outbox, worker.process.sentinel))

        try:
            ready = wait_for_any(sources, timeout=limit_wait(timeout=timeout))
        except InterruptedError:
            # On Windows a Ctrl-C ends the wait with this, after the handler has run. Elsewhere Python
            # goes on waiting by itself
            ready = []
        if self._wake_reader in ready:
            with self._wake_lock:
                self._wake_reader.recv_bytes()
                self._is_woken = False

        for worker in list(self._workers):
            if worker.outbox in ready or worker.process.sentinel in ready:
                # Looked at before the pipe is read, so nothing it sent is missed
                is_dead = worker.process.sentinel in ready
                for message in worker.read():
                    self._handle_message(worker=worker, message=message)
                if (is_dead or worker.has_ended) and worker in self._workers:
                    self._handle_exit(worker)

    def _handle_message(self, *, worker: WorkerProcess, message: WorkerMessage) -> None:
        """Takes in what a worker says, and decides whether it can go on."""
        if isinstance(message, WorkerReady):
            self._has_started_one = True
            return

        if isinstance(message, WorkerOutput):
            self._write_output(message)
            return

        if not isinstance(message, MemberReport):
            if isinstance(message, MemberProgressed):
                worker.memory = int(message.memory or 0)
                last = self._events[-1] if self._events else None
                if isinstance(last, MemberProgressed) and last.member_id == message.member_id:
                    self._events.pop()
            self._events.append(message)
            return

        worker.assignment = None
        worker.memory = int(message.memory)
        self._events.append(message.ended)
        if (
            message.is_last
            or (
                message.ended.status is MemberState.FAILED and not is_building_error(message.ended)
            )
            or exceeds_baseline(
                memory=message.memory, baseline=worker.baseline, growth_limit=self.growth_limit
            )
        ):
            logger.debug("A worker is replaced after member %s.", message.ended.member_id)
            self._dismiss(worker)
        elif worker.baseline is None:
            worker.baseline = int(message.memory)

    @staticmethod
    def _write_output(message: WorkerOutput) -> None:
        """Writes what a worker wrote, to the streams of this process, which a live display owns."""
        stream = sys.stderr if message.stream == "stderr" else sys.stdout
        try:
            stream.write(message.text)
            stream.flush()
        except Exception as error:
            logger.debug("A worker's output could not be written (%r).", error)

    def _handle_exit(self, worker: WorkerProcess) -> None:
        """Takes a dead worker out and says what became of its member."""
        self._workers.remove(worker)
        assignment = worker.assignment
        # What it used is free again, so take that off to see what it had to live with
        free = available_memory(info=detect_system_info())
        used = worker.memory or self.worker_memory_floor
        exit_code = worker.end(timeout=self.exit_timeout)
        if assignment is None:
            return
        if exit_code == WINDOWS_INTERRUPTED and self.interrupts.count:
            # The Ctrl-Break that ends the ensemble also ended a worker that did not ignore it yet, so
            # its member was stopped and did not fail
            return

        kind, message = classify_exit(
            exit_code=exit_code, memory_available=free - used, low_memory=self.low_memory
        )
        self._report_failure(
            member_id=assignment.member_id,
            attempt=assignment.attempt,
            failure=MemberFailure(kind=kind, message=message),
        )
        if exit_code == 1 and not self._has_started_one and not self._is_closed:
            # Python gave up before the worker could read its assignment. It would every time
            raise self._make_start_error()

    @staticmethod
    def _make_start_error() -> EnsembleError:
        """The error for a script no worker can import."""
        return EnsembleError(
            "The worker processes cannot start: the first one failed while it imported the "
            f"script, with the error printed above. {MISSING_GUARD}"
        )

    def _report_failure(self, *, member_id: str, attempt: Integer, failure: MemberFailure) -> None:
        """Makes the last event of a member whose worker could not."""
        self._events.append(
            MemberEnded(
                member_id=member_id, attempt=attempt, status=MemberState.FAILED, failure=failure
            )
        )

    def _dismiss(self, worker: WorkerProcess) -> None:
        """Lets a worker go without waiting for it to exit."""
        self._workers.remove(worker)
        worker.dismiss()
        self._dismissed.append(worker)

    def _reap(self) -> None:
        """Clears away the dismissed workers that have exited."""
        for worker in list(self._dismissed):
            if not worker.process.is_alive():
                self._dismissed.remove(worker)
                worker.end(timeout=0)
