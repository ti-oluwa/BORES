"""
A worker process of an ensemble, seen from both of its ends.

`WorkerProcess` starts `run_worker` in a spawned process for `ProcessExecutor` and talks to it over
two one-way pipes:

- **in**: a `RunAssignment` for each member and a `StopRequest` to end the one that runs. The end of
  the pipe means that there is no more work. It is how the parent dismisses a worker, and what a
  worker sees when the parent died, so no worker outlives its parent.
- **out**: one `WorkerReady`, then the `MemberEvent`s of each member. The `MemberEnded` comes in a
  `MemberReport`, sent after the worker has let go of the member's case, so it is free again.

**The first half runs in the worker.** It runs the members it is sent, one after another. Three
threads share the work. The main one runs the members. `AssignmentReceiver` reads the pipe, so a
stop reaches a member in the middle of a step. `EventSender` writes the events, so a parent that is
slow to read never holds up a step: while the pipe is full it keeps only the member's latest
progress.

**The second half runs in the parent.** `WorkerProcess` is its handle on one worker, `classify_exit`
says why one died and `exceeds_baseline` whether one has grown too large to be used again.

A spawned process imports BORES before it reaches the first line of `run_worker`, since that is
where the function lives. The parent therefore keeps Ctrl-C from the process until `run_worker`
says that it ignores it (see `hold_interrupts`).
"""

import collections
import contextlib
import ctypes
import gc
import io
import logging
import multiprocessing
import os
import pickle
import queue
import signal
import sys
import threading
import traceback
import types
import typing
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import attrs
import psutil

from bores.constants import Constant, Constants, set_constants
from bores.precision import Precision, set_output_precision
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import GROWTH_LIMIT, LOW_MEMORY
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
from bores.simulation.ensemble.executors.cache_lock import install_numba_cache_lock
from bores.simulation.ensemble.executors.interrupts import hold_interrupts
from bores.simulation.ensemble.members import LAST_DECK
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.resources.threads import (
    set_numba_thread_count,
    thread_budget_environment,
)
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.units import set_unit_system

__all__ = [
    "AssignmentReceiver",
    "EventSender",
    "MemberReport",
    "OutputForwarder",
    "ReleaseRequest",
    "RunAssignment",
    "StopRequest",
    "WorkerMessage",
    "WorkerOutput",
    "WorkerProcess",
    "WorkerReady",
    "WorkerSettings",
    "classify_exit",
    "exceeds_baseline",
    "is_building_error",
    "leave_on_sigterm",
    "name_worker",
    "release_memory",
    "run_worker",
]

logger = logging.getLogger(__name__)

OUTPUT_LINE_LIMIT = 65536
"""Characters a worker may write without a line feed before they are sent as a line."""

WORKER_MARKER = "BORES_ENSEMBLE_WORKER"
"""Environment variable with the parent's process id that a worker process has until it is up. An
ensemble started there is the parent's own, run again as the worker imports the main module. It is
fixed on purpose: the parent and its workers have to agree on it, so it is not a setting."""

MISSING_GUARD = (
    'The script that runs the ensemble has to start it under `if __name__ == "__main__":`, or in '
    "a function called from there. A worker process imports the script to find its functions, and "
    "without the guard that starts the ensemble again. A frozen program also has to call "
    "`multiprocessing.freeze_support()` first thing under it."
)
"""What to tell the user when a worker runs the parent's ensemble as it starts. It is a message, so
it is fixed on purpose."""


NAME_PREFIX = "bores"
"""What the names of processes and threads start with if there is no ensemble to name them after."""

ENSEMBLE_NAME_LIMIT = 40
"""Characters of an ensemble's name that a worker's name takes in, so that names stay readable in a
list of processes. It changes nothing else, so it is not a setting."""

KEEP_CORE_DUMPS_VARIABLE = "BORES_KEEP_CORE_DUMPS"
"""Environment variable that, if set, lets a crashed worker leave a core dump, to debug it."""

ABANDONED_EXIT_CODE = 70
"""Exit code of a worker that gave up on a member that would not stop after the parent was gone or
the worker was asked to end."""

KILL_TIMEOUT = 10.0
"""Seconds a killed process gets to be gone. The system takes far less, unless the process waits for
a device that does not answer, such as a lost network drive. It only keeps the ensemble from waiting
for that too, so it is not a setting."""


def name_worker(*, ensemble_name: str | None, number: Integer) -> str:
    """
    Names a worker, for logs and tools that list processes and threads.

    :param ensemble_name: Name of the ensemble it works for, `None` if it has none.
    :param number: Which worker of the ensemble it is, from 1. A replacement has a number of its own.
    :returns: Such as `"kv-worker-3"`.
    """
    return f"{(ensemble_name or NAME_PREFIX)[:ENSEMBLE_NAME_LIMIT]}-worker-{number}"


@attrs.frozen(kw_only=True)
class WorkerSettings:
    """What a worker needs to know from the start."""

    name: str = f"{NAME_PREFIX}-worker"
    """Name of the process, see `name_worker`. Those of its threads start with it."""

    thread_count: Integer
    """Threads the kernels may use."""

    grace: Number
    """Seconds a member has to stop once the parent is gone. Then the worker ends anyway."""

    output_precision: Precision = Precision.DOUBLE
    """The output precision the parent had when the ensemble started. A worker is a new process,
    so it would not have the one that `output_precision` set in the parent."""

    constants: typing.Mapping[str, Constant] = attrs.field(factory=dict)
    """The constants that differed from the defaults where the ensemble was run, so that a member
    built in the worker reads the values the parent would."""

    unit_system: UnitSystem | None = None
    """The unit system that was active where the ensemble was run, `None` to keep the default."""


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

    is_gated: Boolean = False
    """Whether the member waits for a `ReleaseRequest` before its first solve."""


@attrs.frozen(kw_only=True)
class StopRequest:
    """Tells a worker to end a member after its step."""

    member_id: str
    """Id of the member. If it is no longer the one that runs, nothing happens."""

    reason: str | None = None
    """Why."""


@attrs.frozen(kw_only=True)
class ReleaseRequest:
    """Tells a worker that its gated member may go on to its first solve."""

    member_id: str
    """Id of the member. If it is no longer the one that runs, nothing happens."""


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

    is_last: Boolean = False
    """Whether the worker was asked to end, so it takes no other member."""


@attrs.frozen(kw_only=True)
class WorkerOutput:
    """Text a worker wrote to its standard output or error, for the parent to write instead."""

    stream: str
    """`"stdout"` or `"stderr"`."""

    text: str
    """What was written, whole lines, each with its line feed."""


WorkerMessage: typing.TypeAlias = WorkerReady | MemberEvent | MemberReport | WorkerOutput
"""What a worker sends."""


class EventSender:
    """
    Sends messages from a thread of its own, so whoever posts one never waits for the parent.

    What waits to be sent stays small: a progress event takes the place of an unsent one just before
    it. Nothing else is ever dropped, and the order is kept.
    """

    def __init__(self, *, connection: Connection, name: str = f"{NAME_PREFIX}-sender") -> None:
        """
        :param connection: The pipe to write to. Nothing else may write to it.
        :param name: Name of the thread.
        """
        self._connection = connection
        self._condition = threading.Condition()
        self._waiting: collections.deque[tuple[bool, typing.Any]] = collections.deque()
        """Pickled messages, each with whether a newer one may take its place."""
        self._is_closing = False
        self._thread = threading.Thread(target=self._send_all, name=name, daemon=True)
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


class OutputForwarder(io.TextIOBase):
    """
    A text stream that sends what is written to it to the parent, a line at a time.

    A worker shares the terminal with the parent. Text it wrote there itself, a warning say, would
    land inside the live display of the parent and leave part of a frame behind. The parent
    writes it instead, through whatever it has put in place of its own streams.
    """

    def __init__(self, *, sender: EventSender, stream: str) -> None:
        """
        :param sender: Where the lines go.
        :param stream: `"stdout"` or `"stderr"`, which the parent writes them to.
        """
        super().__init__()
        self._sender = sender
        self._stream = stream
        self._lock = threading.Lock()
        self._partial = ""
        """The text after the last line feed, which waits for the rest of its line."""

    @property
    def encoding(self) -> str:  # type: ignore[override]
        """The encoding the stream claims, which text is not encoded with."""
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        """
        Takes text and sends the lines it completes.

        :param text: What is written.
        :returns: The number of characters taken.
        """
        with self._lock:
            self._partial += text
            head, separator, self._partial = self._partial.rpartition("\n")
            ready = head + separator
            if len(self._partial) > OUTPUT_LINE_LIMIT:
                ready += self._partial + "\n"
                self._partial = ""
        if ready:
            self._send(ready)
        return len(text)

    def flush(self) -> None:
        """Sends the line that is not ended, if there is one."""
        with self._lock:
            rest, self._partial = self._partial, ""
        if rest:
            self._send(rest + "\n")

    def _send(self, text: str) -> None:
        try:
            self._sender.post(WorkerOutput(stream=self._stream, text=text))
        except Exception:
            # There is nowhere else to write it, and a member must not fail over its output
            pass


class AssignmentReceiver:
    """
    Reads what the parent sends, from a thread of its own.

    It makes the handle of each run as the assignment comes in, so a stop that follows at once finds
    it, whether or not the run has started.
    """

    def __init__(
        self, *, connection: Connection, grace: Number, name: str = f"{NAME_PREFIX}-receiver"
    ) -> None:
        """
        :param connection: The pipe to read from.
        :param grace: Seconds a member has to stop once the pipe has ended.
        :param name: Name of the thread.
        """
        self._connection = connection
        self._grace = float(grace)
        self._assignments: queue.SimpleQueue[tuple[RunAssignment, AttemptHandle] | None] = (
            queue.SimpleQueue()
        )
        self._member_id: str | None = None
        self._handle: AttemptHandle | None = None
        self.is_leaving = False
        """Whether `leave` was called."""
        self._thread = threading.Thread(target=self._receive, name=name, daemon=True)
        self._thread.start()

    def take(self) -> tuple[RunAssignment, AttemptHandle] | None:
        """
        Waits for the next member.

        :returns: The assignment and the handle of its run, `None` when there is no more work.
        """
        return None if self.is_leaving else self._assignments.get()

    def leave(self, reason: str) -> None:
        """
        Stops the member that runs and gives out no other, and ends the process if the member takes
        longer than the grace period. A signal handler can call it.

        :param reason: Why.
        """
        if self.is_leaving:
            return

        self.is_leaving = True
        # For a `take` that waits already
        self._assignments.put(None)
        if self._handle is not None:
            self._handle.stop(reason)
        threading.Thread(target=self._give_up, daemon=True).start()

    def finish(self) -> None:
        """
        Lets go of the member that has ended and of its run, which holds its summary, so that the
        memory is free while the worker waits for the next. A stop for it that comes late finds
        nothing, as it should.
        """
        self._member_id = None
        self._handle = None

    def _receive(self) -> None:
        while True:
            try:
                message = self._connection.recv()
            except (EOFError, OSError):
                break

            if isinstance(message, RunAssignment):
                self._member_id = message.member_id
                self._handle = AttemptHandle(id=message.run_id, is_gated=message.is_gated)
                self._assignments.put((message, self._handle))
            elif self._handle is not None and message.member_id == self._member_id:
                if isinstance(message, ReleaseRequest):
                    self._handle.gate.set()
                else:
                    self._handle.stop(message.reason)

        self._assignments.put(None)
        if self._handle is not None:
            self._handle.stop("The process that runs the ensemble is gone.")
        self._give_up()

    def _give_up(self) -> None:
        """Ends the process after the grace period. The thread that calls this ends with the process,
        so it only gets that far if a member does not stop."""
        threading.Event().wait(timeout=self._grace)
        os._exit(ABANDONED_EXIT_CODE)


def ignore_interrupts() -> None:
    """
    Leaves Ctrl-C, and Ctrl-Break on Windows, to the parent, which stops the members in order. The
    terminal sends it to every process it runs.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ctrl_break = getattr(signal, "SIGBREAK", None)
    if ctrl_break is not None:
        signal.signal(ctrl_break, signal.SIG_IGN)
    if sys.platform != "win32":
        # The parent blocked it for the time this process took to get here
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def leave_on_sigterm(receiver: AssignmentReceiver) -> None:
    """
    Makes a SIGTERM end this process in order: its member stops after its step and its files are
    written. A queue system sends one to every process of a job whose time is up, and Python sends
    one to the workers of a program that ends without closing the ensemble. Windows has no SIGTERM
    from outside.

    :param receiver: What gives the worker its members.
    """

    def leave(number: int, frame: types.FrameType | None) -> None:
        receiver.leave("The worker process was asked to end.")

    signal.signal(signal.SIGTERM, leave)


def disable_core_dumps() -> None:
    """
    Keeps a crash from writing a core dump, which takes seconds and disk space. Windows has no
    such limit.
    """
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
        # On Windows a file that a virus scanner has open cannot be removed. The parent removes the
        # directory in the end, so that is no reason to fail the member
        with contextlib.suppress(OSError):
            path.unlink()


def describe_load_failure(error: BaseException) -> MemberFailure:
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
    summary: RunSummary | None = None
    try:
        job = load_job(assignment.path)
    except (Exception, SystemExit) as error:
        failure = describe_load_failure(error)
    else:
        try:
            ended: MemberEnded | None = None
            for events in execute_member(job=job, attempt=assignment.attempt, handle=handle):
                for event in events:
                    if isinstance(event, MemberEnded):
                        ended = event
                    else:
                        sender.post(event)
            assert ended is not None, "`execute_member` always ends with a `MemberEnded`"
            return ended
        except (Exception, SystemExit) as error:
            # A `sys.exit()` in a member's function, or an event that does not pickle. It is that
            # member's failure, and must not end the worker, which would count as a crash
            if handle.summary is not None:
                summary = attrs.evolve(handle.summary, report=None)

            failure = describe_error(
                error=error,
                kind=FailureKind.BUILD if summary is None else FailureKind.SIMULATION,
            )
            traceback.clear_frames(error.__traceback__)

    return MemberEnded(
        member_id=assignment.member_id,
        attempt=assignment.attempt,
        status=MemberState.FAILED,
        summary=summary,
        failure=failure,
    )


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
    set_output_precision(settings.output_precision)
    # A member's factory runs here and reads these as it would have in the parent
    if settings.constants:
        set_constants(Constants(defaults=dict(settings.constants)))
    if settings.unit_system is not None:
        set_unit_system(settings.unit_system)

    receiver = AssignmentReceiver(
        connection=inbox, grace=settings.grace, name=f"{settings.name}-receiver"
    )
    leave_on_sigterm(receiver)
    sender = EventSender(connection=outbox, name=f"{settings.name}-sender")
    # What the member writes goes through the parent, which owns the terminal and its live display
    sys.stdout = OutputForwarder(sender=sender, stream="stdout")
    sys.stderr = OutputForwarder(sender=sender, stream="stderr")

    # A member of a deck that follows one of the same deck does not parse it again
    LAST_DECK.is_enabled = True
    # Nothing of BORES is compiled until a member runs
    install_numba_cache_lock()
    # The count is kept per thread, and this is the one the members run in
    set_numba_thread_count(thread_count=settings.thread_count)
    # What the imports made stays for the life of the process, so a collection need not look at it.
    # It was 42 ms over 210,000 objects, at every one
    gc.collect()
    gc.freeze()
    sender.post(WorkerReady())

    while (work := receiver.take()) is not None:
        assignment, handle = work
        ended = run_assignment(assignment=assignment, handle=handle, sender=sender)
        receiver.finish()
        del handle, work
        memory = release_memory()
        sender.post(MemberReport(ended=ended, memory=memory, is_last=receiver.is_leaving))
        del ended

    sys.stdout.flush()
    sys.stderr.flush()
    sender.close()


MEMORY_EXIT_SIGNALS = ("SIGKILL", "SIGABRT", "SIGSEGV")
"""
Signals that end a process short of memory: the system's killer, and native code that fails to
allocate, which is by far the most common. What ends a process short of memory is knowledge, not a
tuning knob, so it is fixed on purpose.
"""

WINDOWS_INTERRUPTED = 0xC000013A
"""Windows exit code (`STATUS_CONTROL_C_EXIT`) of a process that a Ctrl-C or Ctrl-Break ended."""

WINDOWS_NO_MEMORY = frozenset({
    0xC0000017,  # `STATUS_NO_MEMORY`
    0xC000012D,  # `STATUS_COMMITMENT_LIMIT`
})
"""Windows exit codes of a process that could not allocate. Windows kills no process to free memory:
an allocation fails, which is a `MemoryError` or, in native code, one of these or a crash."""

WINDOWS_CRASHES = frozenset({
    3,  # `abort` that does not report the failure
    0xC0000005,  # access violation
    0xC00000FD,  # stack overflow, also when the stack cannot get another page
    0xC0000409,  # fail fast, which is what `abort` does by default
})
"""Windows exit codes that native code short of memory can end with."""

WINDOWS_EXIT_NAMES = {
    0xC0000005: "access violation",
    0xC0000017: "not enough memory",
    0xC00000FD: "stack overflow",
    0xC000012D: "commit limit reached",
    0xC000013A: "Ctrl-C or Ctrl-Break",
    0xC0000374: "heap corruption",
    0xC0000409: "fail fast or abort",
}
"""What to call the Windows exit codes a crash gives. A crash ends a process with the code of the
exception that nobody handled, and Python reports it as an unsigned number."""


def classify_exit(
    *,
    exit_code: Integer | None,
    memory_available: Integer,
    platform: str = sys.platform,
    low_memory: Integer = LOW_MEMORY,
) -> tuple[FailureKind, str]:
    """
    Decides why a worker process died.

    :param exit_code: Its exit code as `Process.exitcode` gives it: negative for a signal on POSIX,
        an unsigned number on Windows, except -15 for a process ended by `Process.kill`. `None` if
        it is not known.
    :param memory_available: Bytes that were free while it lived, as far as is known.
    :param platform: `sys.platform` of the machine.
    :param low_memory: Free bytes below which a crash is put down to the memory.
    :returns: `OUT_OF_MEMORY` or `CRASHED`, and a sentence that says what happened.
    """
    text = f"The worker process ended unexpectedly with exit code {exit_code}"
    is_suspect = False
    is_certain = False
    if platform == "win32":
        name = WINDOWS_EXIT_NAMES.get(int(exit_code)) if exit_code is not None else None
        if name is not None:
            text += f" (0x{exit_code:08X}, {name})"
        is_certain = exit_code in WINDOWS_NO_MEMORY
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


def is_building_error(ended: MemberEnded) -> Boolean:
    """
    Says whether a member failed with an ordinary exception while its case was built or checked,
    before its run began. Such an error says something about the member and nothing about the
    process, which is fit to run the next one. A crash, a lack of memory, a signal, a time limit,
    an exit of the function that builds the case and a failure in the run are not that: what broke
    the member may have broken the process.

    :param ended: How the member ended.
    :returns: Whether the worker may be kept.
    """
    failure = ended.failure
    return (
        failure is not None
        and failure.kind is FailureKind.BUILD
        and failure.error_type not in NOT_ORDINARY_ERRORS
    )


NOT_ORDINARY_ERRORS = frozenset({"SystemExit", "KeyboardInterrupt", "GeneratorExit"})
"""Names of what is raised to end a process or a run and not to report a mistake."""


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


class WorkerProcess:
    """The parent's side of one worker."""

    def __init__(self, *, settings: WorkerSettings) -> None:
        """
        Starts the process.

        :param settings: Its settings.
        :raises OSError: If it cannot be started.
        """
        context = multiprocessing.get_context("spawn")
        inbox, self.inbox = context.Pipe(duplex=False)
        self.outbox, outbox = context.Pipe(duplex=False)
        self.process = context.Process(
            target=run_worker,
            kwargs={"inbox": inbox, "outbox": outbox, "settings": settings},
            name=settings.name,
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

    def send(self, message: RunAssignment | StopRequest | ReleaseRequest) -> None:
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
        while True:
            try:
                if not self.outbox.poll():
                    break
                messages.append(self.outbox.recv())
            except InterruptedError:
                # A Ctrl-C on Windows, which says nothing about the worker
                continue
            except (EOFError, OSError):
                self.has_ended = True
                break
        return messages

    def dismiss(self) -> None:
        """Tells the worker that there is no more work. It stops its member, if it has one, and
        exits."""
        self.inbox.close()

    def end(self, *, timeout: Number) -> int | None:
        """
        Waits for the process to exit, and kills it if it does not. No zombie is left, unless the
        system cannot end the process, which is logged.

        :param timeout: Seconds to wait before it is killed.
        :returns: Its exit code, `None` if it is still there.
        """
        self.inbox.close()
        self.process.join(timeout=float(timeout))
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=KILL_TIMEOUT)

        exit_code = self.process.exitcode
        self.outbox.close()
        if exit_code is None:
            logger.warning(
                "The process %s (%s) was killed and is still there. It may wait for a device.",
                self.process.name,
                self.process.pid,
            )
        else:
            self.process.close()
        return exit_code
