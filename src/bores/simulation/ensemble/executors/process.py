"""
Runs the members of an ensemble in worker processes, several at once.

`ProcessExecutor` is the `Executor` behind `Ensemble(executor="process")`. It starts workers as
members need them, reuses them, listens to all of them with one `wait`, and notices when one dies.
What a worker does is in `bores.simulation.ensemble.executors.worker`. Everything here happens in the thread that
iterates over the ensemble, except `wake`.

**Starting.** Workers are always spawned, on every platform. Forking copies numba's threading layer
in a state it cannot continue from, and a fork server would not see a worker's thread budget.

**Workers x threads.** `plan_execution` keeps their product within the physical cores and the
members within the memory. The BLAS and OpenMP variables are set around the start of a process, and
the worker itself limits numba.

**Replacing.** A worker is replaced after any member that failed, since what broke the member may
have broken the process (after a `MemoryError` the next members failed too when it was kept). It is
also replaced when its memory stays `Ensemble.growth_limit` times above that after its first member.

**Interrupts.** While the ensemble's own code runs, `InterruptWatch` takes the place of the Ctrl-C
and SIGTERM handlers. It counts and wakes the `wait`, and raises nothing in the middle of a message.
The first press raises `KeyboardInterrupt` from `wait`, which closes the ensemble: its members are
asked to stop and get `SchedulerOptions.grace` seconds. Another press ends the workers at once. In
the caller's loop body the caller's own handlers are back.

**Platforms.** Only Linux was tested. On Windows there is no signal mask, `Process.kill` is
`TerminateProcess`, exit codes are not signals, and one `wait` takes 63 handles, which is why
`plan_execution` allows 30 workers there. macOS has the POSIX behaviour, without `malloc_trim`.
"""

import collections
import contextlib
import logging
import multiprocessing
import os
import pickle
import shutil
import signal
import sys
import tempfile
import threading
import time as clock
import types
import typing
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_for_any
from pathlib import Path

from bores.errors import EnsembleError, ValidationError
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.base import GROWTH_LIMIT, LOW_MEMORY, Ensemble
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberProgressed,
)
from bores.simulation.ensemble.executors.numba_cache import install_numba_cache_lock
from bores.simulation.ensemble.executors.worker import (
    MISSING_GUARD,
    WORKER_MARKER,
    MemberReport,
    RunAssignment,
    StopRequest,
    WorkerMessage,
    WorkerReady,
    WorkerSettings,
    run_worker,
)
from bores.simulation.ensemble.members import count_active_cells, estimate_memory
from bores.simulation.ensemble.resources.planning import (
    MEBIBYTE,
    estimate_member_memory,
    plan_execution,
)
from bores.simulation.ensemble.resources.system import available_memory, detect_system_info
from bores.simulation.ensemble.resources.threads import thread_budget_environment
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.scheduler import PILOT_MEMORY, FailureKind, MemberState
from bores.types import Boolean, Integer, Number

__all__ = [
    "InterruptWatch",
    "ProcessExecutor",
    "classify_exit",
    "exceeds_baseline",
    "hold_interrupts",
]

logger = logging.getLogger(__name__)

TERMINATED_EXIT_CODE = 128 + int(signal.SIGTERM)
"""Exit code after a SIGTERM, as a shell reports it. It is a convention, so it is fixed on purpose."""

MEMORY_EXIT_SIGNALS = ("SIGKILL", "SIGABRT", "SIGSEGV")
"""Signals that end a process short of memory: the system's killer, and native code that fails to
allocate, which is by far the most common. What ends a process short of memory is knowledge, not a
tuning knob, so it is fixed on purpose."""

WINDOWS_NO_MEMORY = 0xC0000017
"""Windows exit code (`STATUS_NO_MEMORY`) of a process that could not allocate."""

WINDOWS_CRASHES = frozenset({
    3,  # `abort`
    0xC0000005,  # access violation
    0xC0000409,  # fail fast
})
"""Windows exit codes that native code short of memory can end with."""


def classify_exit(
    *,
    exit_code: Integer | None,
    memory_available: Integer,
    platform: str = sys.platform,
    low_memory: Integer = LOW_MEMORY,
) -> tuple[FailureKind, str]:
    """
    Decides why a worker process died.

    :param exit_code: Its exit code, negative for a signal on POSIX. `None` if it is not known.
    :param memory_available: Bytes that were free while it lived, as far as is known.
    :param platform: `sys.platform` of the machine.
    :param low_memory: Free bytes below which a crash is put down to the memory.
    :returns: `OUT_OF_MEMORY` or `CRASHED`, and a sentence that says what happened.
    """
    text = f"The worker process ended unexpectedly with exit code {exit_code}"
    is_suspect = False
    is_certain = False
    if platform == "win32":
        is_certain = exit_code == WINDOWS_NO_MEMORY
        is_suspect = exit_code in WINDOWS_CRASHES
    elif exit_code is not None and exit_code < 0:
        try:
            name = signal.Signals(-int(exit_code)).name
        except ValueError:
            name = f"signal {-int(exit_code)}"
        text += f" ({name})"
        is_suspect = name in MEMORY_EXIT_SIGNALS

    if is_certain or (is_suspect and memory_available < low_memory):
        free = max(0, int(memory_available)) // MEBIBYTE
        return FailureKind.OUT_OF_MEMORY, f"{text}, with about {free} MiB of memory free."
    return FailureKind.CRASHED, f"{text}."


def exceeds_baseline(
    *, memory: Integer, baseline: Integer | None, growth_limit: Number = GROWTH_LIMIT
) -> Boolean:
    """
    Decides whether a worker kept too much memory of its members to go on.

    :param memory: Resident bytes it has between two members.
    :param baseline: Resident bytes it had after its first member, `None` if this was the first.
        The level after the imports says nothing, since the first member adds the kernels.
    :param growth_limit: How many times the baseline the memory may reach.
    :returns: Whether to replace it.
    """
    return baseline is not None and memory > growth_limit * baseline


@contextlib.contextmanager
def hold_interrupts() -> typing.Iterator[None]:
    """
    Keeps Ctrl-C from a process started in the block, until the process says that it ignores it.

    On POSIX the new process inherits the blocked signal, and a press during the block reaches this
    one right after. On Windows it inherits that Ctrl-C is ignored, and such a press is lost (not
    tested).

    :returns: A context manager.
    """
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.SetConsoleCtrlHandler(None, True)
        try:
            yield
        finally:
            kernel.SetConsoleCtrlHandler(None, False)
        return

    # The first start of a process also starts this helper, which unblocks the signal again
    from multiprocessing import resource_tracker

    resource_tracker.ensure_running()
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


class InterruptWatch:
    """
    Counts the times the user or the system asks this process to end, instead of ending at once.

    `guard` puts it in place. Python lets only the main thread do that, so elsewhere it does
    nothing. A SIGINT that is ignored stays so, and a SIGTERM handler of the caller's is kept.
    """

    def __init__(self, *, wake: typing.Callable[[], None]) -> None:
        """
        :param wake: Called at every signal, to end a wait.
        """
        self.count = 0
        """Signals so far."""
        self._wake = wake
        self._exception: BaseException | None = None

    @contextlib.contextmanager
    def guard(self) -> typing.Iterator[None]:
        """
        Counts signals while the block runs, then puts the earlier handlers back. If one came and
        nobody has been told, it raises at the end.

        :returns: A context manager.
        :raises KeyboardInterrupt: After a Ctrl-C.
        :raises SystemExit: After a SIGTERM.
        """
        earlier: dict[int, typing.Any] = {}
        if threading.current_thread() is threading.main_thread():
            if signal.getsignal(signal.SIGINT) not in (signal.SIG_IGN, None):
                earlier[signal.SIGINT] = signal.signal(signal.SIGINT, self._on_signal)
            # Windows has a SIGTERM that nothing but this process can send, so this is harmless
            if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
                earlier[signal.SIGTERM] = signal.signal(signal.SIGTERM, self._on_signal)
        try:
            yield
        finally:
            for number, handler in earlier.items():
                signal.signal(number, handler)
        self.raise_pending()

    def raise_pending(self) -> None:
        """
        Raises for the first signal, once.

        :raises KeyboardInterrupt: If it was a Ctrl-C.
        :raises SystemExit: If it was a SIGTERM.
        """
        exception, self._exception = self._exception, None
        if exception is not None:
            raise exception

    def _on_signal(self, number: int, frame: types.FrameType | None) -> None:
        self.count += 1
        if self.count == 1:
            self._exception = (
                SystemExit(TERMINATED_EXIT_CODE)
                if number == signal.SIGTERM
                else KeyboardInterrupt()
            )
        self._wake()


class WorkerProcess:
    """The parent's side of one worker."""

    def __init__(self, *, settings: WorkerSettings) -> None:
        """
        Starts the process.

        :param settings: Its settings.
        :raises OSError: If it cannot be started.
        """
        # Always this one: see the module docstring
        context = multiprocessing.get_context("spawn")
        inbox, self.inbox = context.Pipe(duplex=False)
        self.outbox, outbox = context.Pipe(duplex=False)
        self.process = context.Process(
            target=run_worker,
            kwargs={"inbox": inbox, "outbox": outbox, "settings": settings},
            name="bores-worker",
            daemon=True,
        )
        self.assignment: RunAssignment | None = None
        """The member it runs."""
        self.has_ended = False
        """Whether its pipe has come to its end, so there is nothing more to read."""
        self.baseline: int | None = None
        """Bytes it had after its first member."""
        self.memory = 0
        """Bytes it had when it last said."""
        try:
            with thread_budget_environment(thread_count=settings.thread_count), hold_interrupts():
                os.environ[WORKER_MARKER] = str(os.getpid())
                try:
                    self.process.start()
                finally:
                    del os.environ[WORKER_MARKER]
        except BaseException:
            self.inbox.close()
            self.outbox.close()
            raise
        finally:
            # The worker has its own copies. With these open, the end of a pipe would never show
            inbox.close()
            outbox.close()

    def send(self, message: RunAssignment | StopRequest) -> None:
        """
        :param message: What to tell the worker.
        :raises OSError: If it is gone.
        """
        self.inbox.send(message)

    def read(self) -> list[WorkerMessage]:
        """
        :returns: What has come in, without waiting. `has_ended` is set at the end of the pipe.
        """
        messages: list[WorkerMessage] = []
        try:
            while self.outbox.poll():
                messages.append(self.outbox.recv())
        except (EOFError, OSError):
            self.has_ended = True
        return messages

    def dismiss(self) -> None:
        """Tells the worker that there is no more work. It stops its member, if it has one, and
        exits."""
        self.inbox.close()

    def end(self, *, timeout: Number) -> int | None:
        """
        Waits for the process to exit, and kills it if it does not. No zombie is left.

        :param timeout: Seconds to wait.
        :returns: Its exit code.
        """
        self.inbox.close()
        self.process.join(timeout=float(timeout))
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        exit_code = self.process.exitcode
        self.outbox.close()
        self.process.close()
        return exit_code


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

    def __init__(self, *, ensemble: Ensemble) -> None:
        """
        Plans the workers. None is started.

        :param ensemble: The ensemble, for its members and limits.
        :raises ValidationError: If this is a worker process itself, or a limit is not positive.
        """
        if multiprocessing.current_process().daemon:
            raise ValidationError(
                "An ensemble cannot use worker processes inside a worker process. Use "
                "`executor='serial'` there."
            )
        self.info = detect_system_info()
        cases = [
            member.case for member in ensemble.members if isinstance(member.case, SimulationCase)
        ]
        # Whether threads help is only known if every member's size is
        cell_counts = (
            [count_active_cells(case) for case in cases]
            if len(cases) == len(ensemble.members)
            else []
        )
        floor = estimate_member_memory(
            cell_count=0,
            worker_floor=ensemble.worker_memory_floor,
            memory_per_cell=ensemble.memory_per_cell,
        )
        self.plan = plan_execution(
            member_count=len(ensemble.members),
            info=self.info,
            cell_counts=cell_counts,
            member_memory=max(
                estimate_memory(
                    member,
                    worker_floor=ensemble.worker_memory_floor,
                    memory_per_cell=ensemble.memory_per_cell,
                )
                or floor
                for member in ensemble.members
            ),
            worker_count=ensemble.worker_count,
            thread_count=ensemble.thread_count,
            memory_budget=ensemble.memory_budget,
            serial_row_limit=ensemble.serial_row_limit,
            memory_fraction=ensemble.memory_fraction,
            worker_floor=ensemble.worker_memory_floor,
            memory_per_cell=ensemble.memory_per_cell,
        )
        self.worker_count: Integer = self.plan.worker_count
        self.thread_count: Integer | None = self.plan.thread_count
        self.memory_budget: Integer | None = self.plan.memory_budget
        self.grace = ensemble.scheduler_options.grace
        self.growth_limit = ensemble.growth_limit
        self.low_memory = ensemble.low_memory
        self.exit_timeout = ensemble.exit_timeout
        self.worker_memory_floor = ensemble.worker_memory_floor
        self.settings = WorkerSettings(thread_count=self.plan.thread_count, grace=self.grace)

        self._jobs: typing.Mapping[str, MemberJob] = {}
        self._workers: list[WorkerProcess] = []
        """Workers that run a member or can."""
        self._dismissed: list[WorkerProcess] = []
        """Workers that are on their way out."""
        self._events: collections.deque[MemberEvent] = collections.deque()
        """Events not handed over yet."""
        self._directory: Path | None = None
        """Holds the pickled jobs no worker has read yet."""
        self._file_count = 0
        self._has_started_one = False
        """Whether any worker has come up, so the script that starts them is sound."""
        self._is_closed = False

        self._wake_lock = threading.RLock()
        """Reentrant, since a signal handler can interrupt its owner."""
        self._is_woken = False
        self._wake_reader: Connection | None = None
        self._wake_writer: Connection | None = None
        self.interrupts = InterruptWatch(wake=self.wake)

    def guard(self) -> typing.ContextManager[None]:
        """
        :returns: The context manager that holds off Ctrl-C, see `InterruptWatch.guard`.
        """
        return self.interrupts.guard()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """
        :param jobs: The jobs, by member id.
        :raises ValidationError: If what the members share cannot be sent to a worker.
        """
        for job in jobs.values():
            for name in ("metrics", "member_observers", "newton_options"):
                try:
                    pickle.dumps(getattr(job, name))
                except Exception as error:
                    raise ValidationError(
                        _describe_unpicklable(what=f"`{name}`", error=error)
                    ) from error
            # They are the same for every member
            break

        self._jobs = jobs
        self._wake_reader, self._wake_writer = multiprocessing.Pipe(duplex=False)
        self._directory = Path(tempfile.mkdtemp(prefix="bores-jobs-"))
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

    def launch(self, *, member_id: str, attempt: Integer) -> None:
        """
        Hands a member to a free worker, or to a new one. A member that cannot be pickled fails.

        :param member_id: Id of the member.
        :param attempt: Which attempt it is, from 1.
        :raises OSError: If the job cannot be written or no worker can be started.
        """
        assert self._directory is not None, "the executor is not open"
        job = self._jobs[member_id]
        self._file_count += 1
        path = self._directory / f"{self._file_count}.pickle"
        try:
            with open(path, "wb") as file:
                pickle.dump(job, file, protocol=pickle.HIGHEST_PROTOCOL)
        except (OSError, MemoryError):
            path.unlink(missing_ok=True)
            raise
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
            member_id=member_id, run_id=job.run_id, attempt=attempt, path=path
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

        worker = WorkerProcess(settings=self.settings)
        self._workers.append(worker)
        worker.assignment = assignment
        with contextlib.suppress(OSError):
            # If it is dead already, `wait` finds out and says so
            worker.send(assignment)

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
        :raises SystemExit: After a SIGTERM.
        :raises EnsembleError: If worker processes cannot come up at all.
        """
        self.interrupts.raise_pending()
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

        ready = wait_for_any(sources, timeout=None if timeout is None else float(timeout))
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
        if message.ended.status is MemberState.FAILED or exceeds_baseline(
            memory=message.memory, baseline=worker.baseline, growth_limit=self.growth_limit
        ):
            logger.debug("A worker is replaced after member %s.", message.ended.member_id)
            self._dismiss(worker)
        elif worker.baseline is None:
            worker.baseline = int(message.memory)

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
            raise EnsembleError(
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
