"""Runs the members of an ensemble in this process, one after another."""

import contextlib
import gc
import threading
import typing

from bores.simulation.ensemble.executors.attempts import AttemptHandle, execute_member
from bores.simulation.ensemble.executors.base import MemberEnded, MemberEvent, MemberJob
from bores.types import Boolean, Integer, Number

__all__ = ["SerialExecutor"]


class SerialExecutor:
    """
    Runs the members in this process, one at a time, a step for each `wait`.

    Between two steps the caller has control, so stops, timeouts and the failure policy work as with
    worker processes. A step, or the building of a case, cannot be interrupted, so `kill` takes
    effect after it. The time the caller takes between two updates counts towards the timeout.
    """

    worker_count: Integer = 1
    """One member runs at a time."""

    thread_count: Integer | None = None
    """The threads are left as they are."""

    memory_budget: Integer | None = None
    """There is no limit, since one member may always run."""

    uses_pilot: Boolean = False
    """There is never more than one member to compile for."""

    def __init__(self) -> None:
        self._jobs: typing.Mapping[str, MemberJob] = {}
        self._active_id: str | None = None
        self._handle: AttemptHandle | None = None
        self._events: typing.Generator[tuple[MemberEvent, ...], None, None] | None = None
        self._woken = threading.Event()

    def guard(self) -> typing.ContextManager[None]:
        """
        :returns: A context manager that does nothing, so Ctrl-C raises in the member's step.
        """
        return contextlib.nullcontext()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """
        :param jobs: The jobs, by member id.
        """
        self._jobs = jobs

    def launch(self, *, member_id: str, attempt: Integer) -> None:
        """
        Makes a member the active one. The next `wait` builds its case.

        :param member_id: Id of the member.
        :param attempt: Which attempt it is, from 1.
        :raises RuntimeError: If another member is active.
        """
        if self._active_id is not None:
            raise RuntimeError(f"Member {self._active_id!r} is still running.")

        job = self._jobs[member_id]
        self._active_id = member_id
        self._handle = AttemptHandle(id=job.run_id)
        self._events = execute_member(job=job, attempt=attempt, handle=self._handle)

    def request_stop(self, *, member_id: str, reason: str | None) -> None:
        """
        Asks the active member to stop after its step.

        :param member_id: Id of the member. Another one is not running, so it is ignored.
        :param reason: Why.
        """
        if self._handle is not None and member_id == self._active_id:
            self._handle.stop(reason)

    def kill(self, *, member_id: str) -> None:
        """
        Ends the active member's run without waiting for it to stop.

        :param member_id: Id of the member. Another one is not running, so it is ignored.
        """
        if member_id == self._active_id:
            self._release()

    def wait(self, *, timeout: Number | None) -> typing.Sequence[MemberEvent]:
        """
        Takes the active member one step further. With none active, as during the delay before a
        retry, it waits.

        :param timeout: Seconds to wait at most when no member is active.
        :returns: The events of the step.
        """
        if self._events is None:
            self._woken.wait(timeout=None if timeout is None else float(timeout))
            self._woken.clear()
            return ()

        events = next(self._events)
        if any(isinstance(event, MemberEnded) for event in events):
            self._release()
        return events

    def wake(self) -> None:
        """Ends a wait for a retry early."""
        self._woken.set()

    def close(self) -> typing.Sequence[MemberEvent]:
        """
        Ends the active member's run, if there is one.

        :returns: No events.
        """
        self._release()
        return ()

    def _release(self) -> None:
        """Ends the active run and frees its case, which the run's own closures keep in cycles."""
        if self._events is None:
            return
        self._events.close()
        self._events = None
        self._handle = None
        self._active_id = None
        gc.collect()
