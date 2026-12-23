"""
A worker process as its parent sees it: starting it, talking to it, and what its end or its memory
says.

This is the parent's side. What happens inside the process is in
`bores.simulation.ensemble.executors.worker`.
"""

import multiprocessing
import os
import signal
import sys

from bores.simulation.ensemble.base import GROWTH_LIMIT, LOW_MEMORY
from bores.simulation.ensemble.executors.interrupts import hold_interrupts
from bores.simulation.ensemble.executors.worker import (
    WORKER_MARKER,
    RunAssignment,
    StopRequest,
    WorkerMessage,
    WorkerSettings,
    run_worker,
)
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.resources.threads import thread_budget_environment
from bores.simulation.ensemble.scheduler import FailureKind
from bores.types import Boolean, Integer, Number

__all__ = ["WorkerProcess", "classify_exit", "exceeds_baseline"]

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
