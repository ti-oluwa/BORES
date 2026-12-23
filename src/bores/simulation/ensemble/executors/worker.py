"""
What a worker process of an ensemble does: it runs the members it is sent, one after another.

This is the worker's side. The parent's is in `bores.simulation.ensemble.executors.worker_process`,
which starts `run_worker` in a spawned process for `ProcessExecutor` and talks to it over two
one-way pipes:

- **in**: a `RunAssignment` for each member and a `StopRequest` to end the one that runs. The end of
  the pipe means that there is no more work. It is how the parent dismisses a worker, and what a
  worker sees when the parent died, so no worker outlives its parent.
- **out**: one `WorkerReady`, then the `MemberEvent`s of each member. The `MemberEnded` comes in a
  `MemberReport`, sent after the worker has let go of the member's case, so it is free again.

Three threads share the work. The main one runs the members. `AssignmentReceiver` reads the pipe, so
a stop reaches a member in the middle of a step. `EventSender` writes the events, so a parent that
is slow to read never holds up a step: while the pipe is full it keeps only the member's latest
progress.

A spawned process imports BORES before it reaches the first line of `run_worker`, since that is
where the function lives. The parent therefore keeps Ctrl-C from the process until `run_worker`
says that it ignores it (see `hold_interrupts`).
"""

import collections
import ctypes
import gc
import os
import pickle
import queue
import signal
import sys
import threading
import typing
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import attrs
import psutil

from bores.simulation.ensemble.executors.attempts import (
    AttemptHandle,
    describe_error,
    execute_member,
)
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberProgressed,
)
from bores.simulation.ensemble.executors.numba_cache import install_numba_cache_lock
from bores.simulation.ensemble.resources.threads import set_numba_thread_count
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.types import Integer, Number

__all__ = [
    "AssignmentReceiver",
    "EventSender",
    "MemberReport",
    "RunAssignment",
    "StopRequest",
    "WorkerMessage",
    "WorkerReady",
    "WorkerSettings",
    "release_memory",
    "run_worker",
]

WORKER_MARKER = "BORES_ENSEMBLE_WORKER"
"""Environment variable with the parent's process id that a worker process has until it is up. An
ensemble started there is the parent's own, run again as the worker imports the main module. It is
fixed on purpose: the parent and its workers have to agree on it, so it is not a setting."""

MISSING_GUARD = (
    'The script that runs the ensemble has to start it under `if __name__ == "__main__":`, or in '
    "a function called from there. A worker process imports the script to find its functions, and "
    "without the guard that starts the ensemble again."
)
"""What to tell the user when a worker runs the parent's ensemble as it starts. It is a message, so
it is fixed on purpose."""

KEEP_CORE_DUMPS_VARIABLE = "BORES_KEEP_CORE_DUMPS"
"""Environment variable that, if set, lets a crashed worker leave a core dump, to debug it."""

ABANDONED_EXIT_CODE = 70
"""Exit code of a worker that gave up on a member that would not stop after the parent was gone."""


@attrs.frozen(kw_only=True)
class WorkerSettings:
    """What a worker needs to know from the start."""

    thread_count: Integer
    """Threads the kernels may use."""

    grace: Number
    """Seconds a member has to stop once the parent is gone. Then the worker ends anyway."""


@attrs.frozen(kw_only=True)
class RunAssignment:
    """Tells a worker to run a member."""

    member_id: str
    """Id of the member."""

    run_id: str
    """Id of its run."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    path: Path
    """File with the pickled `MemberJob`. The worker removes it once it is read."""


@attrs.frozen(kw_only=True)
class StopRequest:
    """Tells a worker to end a member after its step."""

    member_id: str
    """Id of the member. If it is no longer the one that runs, nothing happens."""

    reason: str | None = None
    """Why."""


@attrs.frozen(kw_only=True)
class WorkerReady:
    """A worker is up. One that ends without having said so could not be started."""


@attrs.frozen(kw_only=True)
class MemberReport:
    """A member has ended and its worker is free."""

    ended: MemberEnded
    """How it ended."""

    memory: Integer
    """Resident bytes of the worker after it let go of the member."""


WorkerMessage: typing.TypeAlias = WorkerReady | MemberEvent | MemberReport
"""What a worker sends."""


class EventSender:
    """
    Sends messages from a thread of its own, so whoever posts one never waits for the parent.

    What waits to be sent stays small: a progress event takes the place of an unsent one just before
    it. Nothing else is ever dropped, and the order is kept.
    """

    def __init__(self, *, connection: Connection) -> None:
        """
        :param connection: The pipe to write to. Nothing else may write to it.
        """
        self._connection = connection
        self._condition = threading.Condition()
        self._waiting: collections.deque[tuple[bool, typing.Any]] = collections.deque()
        """Pickled messages, each with whether a newer one may take its place."""
        self._is_closing = False
        self._thread = threading.Thread(target=self._send_all, name="bores-sender", daemon=True)
        self._thread.start()

    def post(self, message: WorkerMessage) -> None:
        """
        Leaves a message to be sent.

        :param message: The message. It is pickled here, so an error in that is the caller's.
        """
        is_progress = isinstance(message, MemberProgressed)
        content = ForkingPickler.dumps(message)
        with self._condition:
            if is_progress and self._waiting and self._waiting[-1][0]:
                self._waiting.pop()
            self._waiting.append((is_progress, content))
            self._condition.notify()

    def close(self) -> None:
        """Waits until everything is sent, or the parent is gone."""
        with self._condition:
            self._is_closing = True
            self._condition.notify()
        self._thread.join()

    def _send_all(self) -> None:
        while True:
            with self._condition:
                while not self._waiting and not self._is_closing:
                    self._condition.wait()
                if not self._waiting:
                    return
                _, content = self._waiting.popleft()
            try:
                self._connection.send_bytes(content)
            except OSError:
                # The parent is gone. `AssignmentReceiver` sees that too and ends the worker
                return


class AssignmentReceiver:
    """
    Reads what the parent sends, from a thread of its own.

    It makes the handle of each run as the assignment comes in, so a stop that follows at once finds
    it, whether or not the run has started.
    """

    def __init__(self, *, connection: Connection, grace: Number) -> None:
        """
        :param connection: The pipe to read from.
        :param grace: Seconds a member has to stop once the pipe has ended.
        """
        self._connection = connection
        self._grace = float(grace)
        self._assignments: queue.SimpleQueue[tuple[RunAssignment, AttemptHandle] | None] = (
            queue.SimpleQueue()
        )
        self._member_id: str | None = None
        self._handle: AttemptHandle | None = None
        self._thread = threading.Thread(target=self._receive, name="bores-receiver", daemon=True)
        self._thread.start()

    def take(self) -> tuple[RunAssignment, AttemptHandle] | None:
        """
        Waits for the next member.

        :returns: The assignment and the handle of its run, `None` when there is no more work.
        """
        return self._assignments.get()

    def _receive(self) -> None:
        while True:
            try:
                message = self._connection.recv()
            except (EOFError, OSError):
                break
            if isinstance(message, RunAssignment):
                self._member_id = message.member_id
                self._handle = AttemptHandle(id=message.run_id)
                self._assignments.put((message, self._handle))
            elif self._handle is not None and message.member_id == self._member_id:
                self._handle.stop(message.reason)

        self._assignments.put(None)
        if self._handle is not None:
            self._handle.stop("The process that runs the ensemble is gone.")
        # This thread ends with the process, so it only gets past here if a member does not stop
        threading.Event().wait(timeout=self._grace)
        os._exit(ABANDONED_EXIT_CODE)


def ignore_interrupts() -> None:
    """Leaves Ctrl-C to the parent, which stops the members in order. The terminal sends it to every
    process it runs."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform != "win32":
        # The parent blocked it for the time this process took to get here
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def disable_core_dumps() -> None:
    """Keeps a crash from writing a core dump, which takes seconds and disk space. Windows has no
    such limit."""
    if sys.platform == "win32" or os.environ.get(KEEP_CORE_DUMPS_VARIABLE):
        return
    import resource

    _, hard_limit = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard_limit))


def release_memory() -> int:
    """
    Gives back the memory of a member that has ended, as far as that is possible.

    A case is held in reference cycles, so it takes a collection to free it. Glibc then keeps the
    memory for itself unless it is told not to (about 370 MiB after a Norne run). Other C libraries
    have no such call.

    :returns: Resident bytes of this process afterwards.
    """
    gc.collect()
    if sys.platform == "linux":
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)
    return int(psutil.Process().memory_info().rss)


def load_job(path: Path) -> MemberJob:
    """
    Reads a job and removes its file.

    :param path: The file.
    :returns: The job.
    """
    try:
        with open(path, "rb") as file:
            return pickle.load(file)
    finally:
        path.unlink(missing_ok=True)


def describe_load_failure(error: Exception) -> MemberFailure:
    """
    Says why a job could not be read here though the parent could write it.

    :param error: What reading it raised.
    :returns: The failure, with what to do about it if a function was not found.
    """
    failure = describe_error(error=error, kind=FailureKind.BUILD)
    if isinstance(error, (AttributeError, ImportError)):
        failure = attrs.evolve(
            failure,
            message=(
                f"{failure.message}. A worker process finds functions and classes by importing the "
                "module they are in. Put them at the top level of a module or of the script, not "
                "in a notebook or an interactive session."
            ),
        )
    return failure


def run_assignment(
    *, assignment: RunAssignment, handle: AttemptHandle, sender: EventSender
) -> MemberEnded:
    """
    Runs one member and posts its events, except the last.

    :param assignment: Which member.
    :param handle: The handle of its run.
    :param sender: Where the events go.
    :returns: How it ended.
    """
    try:
        job = load_job(assignment.path)
    except Exception as error:
        return MemberEnded(
            member_id=assignment.member_id,
            attempt=assignment.attempt,
            status=MemberState.FAILED,
            failure=describe_load_failure(error),
        )

    ended: MemberEnded | None = None
    for events in execute_member(job=job, attempt=assignment.attempt, handle=handle):
        for event in events:
            if isinstance(event, MemberEnded):
                ended = event
            else:
                sender.post(event)
    assert ended is not None, "`execute_member` always ends with a `MemberEnded`"
    return ended


def run_worker(*, inbox: Connection, outbox: Connection, settings: WorkerSettings) -> None:
    """
    Runs members until the parent has no more. The target of a worker process.

    :param inbox: The pipe assignments come from.
    :param outbox: The pipe events go to.
    :param settings: The worker's settings.
    """
    ignore_interrupts()
    disable_core_dumps()
    os.environ.pop(WORKER_MARKER, None)
    receiver = AssignmentReceiver(connection=inbox, grace=settings.grace)
    sender = EventSender(connection=outbox)

    # Nothing of BORES is compiled until a member runs
    install_numba_cache_lock()
    # The count is kept per thread, and this is the one the members run in
    set_numba_thread_count(thread_count=settings.thread_count)
    sender.post(WorkerReady())

    while (work := receiver.take()) is not None:
        assignment, handle = work
        ended = run_assignment(assignment=assignment, handle=handle, sender=sender)
        del handle, work
        sender.post(MemberReport(ended=ended, memory=release_memory()))
    sender.close()
