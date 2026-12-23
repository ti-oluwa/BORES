"""
Controlling runs from outside the loop that drives them: stop one, several or a group.

A `RunHandle` belongs to one run. `bores.run(case, handle=handle)` ties the run to it, and
`handle.stop()` ends that run cleanly after the step it is on, from any thread. The handle is the
control. `stop(target=...)`, `is_running` and `active_runs` look handles up by id on top of it, and
a `RunGroup` holds the handles of runs that belong together, such as the members of an ensemble.

A run reads its handle's flag after every accepted step, and between a rejected attempt and its
retry. That is one `threading.Event.is_set` read, with no lock and no I/O.
"""

import contextvars
import enum
import logging
import threading
import typing
from uuid import uuid4

from bores.errors import ValidationError
from bores.types import Boolean, Integer

if typing.TYPE_CHECKING:
    from bores.simulation.run import RunSummary

__all__ = [
    "RunGroup",
    "RunHandle",
    "RunStatus",
    "RunTarget",
    "active_runs",
    "is_running",
    "stop",
]

logger = logging.getLogger(__name__)

DEFAULT_STOP_REASON = "Stopped by user."
"""The reason recorded when `stop` is given none."""


class RunStatus(enum.Enum):
    """Where a run is in its life."""

    PENDING = "pending"
    """Made, but the run has not started."""

    RUNNING = "running"
    """The run has started and not ended."""

    COMPLETED = "completed"
    """The run reached the end of its timer."""

    STOPPED = "stopped"
    """The run ended early: it was stopped, ended by the schedule or its generator was closed."""

    FAILED = "failed"
    """The run raised."""


_ENDED = frozenset({RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.FAILED})


class RunHandle:
    """
    The control of one run. Pass it to `run(case, handle=handle)`, keep it, and call `stop` on it
    from the loop, an observer, another thread or a UI. A handle serves one run only.
    """

    __slots__ = ("_event", "_id", "_lock", "_reason", "_status", "_summary")

    def __init__(self, *, id: str | None = None) -> None:
        """
        :param id: The name the run is known by to `stop(target=...)` and `is_running`. It has to
            differ from the id of every run going. Defaults to a short random one.
        """
        self._id: str = id if id is not None else uuid4().hex[:8]
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._status = RunStatus.PENDING
        self._reason: str | None = None
        self._summary: RunSummary | None = None

    @property
    def id(self) -> str:
        """The run's id."""
        return self._id

    @property
    def status(self) -> RunStatus:
        """Where the run is."""
        return self._status

    @property
    def reason(self) -> str | None:
        """Why the run was asked to stop. The first reason given wins. `None` if it was not."""
        return self._reason

    @property
    def summary(self) -> "RunSummary | None":
        """The run's live summary, `None` before the run starts. It stays after a failure."""
        return self._summary

    @property
    def is_running(self) -> Boolean:
        """Whether the run has started and not ended."""
        return self._status is RunStatus.RUNNING

    @property
    def stop_requested(self) -> Boolean:
        """Whether `stop` was called, which a run reads after every accepted step."""
        return self._event.is_set()

    def stop(self, reason: str | None = None) -> Boolean:
        """
        Asks the run to end cleanly after the step it is on. It can be called before the run
        starts, then the run yields its initial item, takes no steps and ends.

        :param reason: Why. Defaults to `"Stopped by user."`. Only the first reason is kept.
        :returns: `False` if the run has already ended, `True` otherwise.
        """
        with self._lock:
            if self._status in _ENDED:
                return False
            if self._reason is None:
                self._reason = reason if reason is not None else DEFAULT_STOP_REASON
            self._event.set()
        return True

    def start(self, *, summary: "RunSummary") -> None:
        """
        Marks the run as started and registers it. `run` calls this at its first step.

        :param summary: The run's live summary.
        :raises ValidationError: If the handle already served a run, or another run going has
            the same id.
        """
        with _registry_lock:
            if self._status is not RunStatus.PENDING:
                raise ValidationError(
                    f"The run handle {self._id!r} has already been used. Make one handle per run."
                )
            if self._id in _registry:
                raise ValidationError(
                    f"A run with the id {self._id!r} is already going. Give this run another id."
                )
            _registry[self._id] = self
            with self._lock:
                self._summary = summary
                self._status = RunStatus.RUNNING

    def finish(self, *, status: RunStatus, reason: str | None = None) -> None:
        """
        Marks the run as ended and takes it out of the registry. `run` calls this as it ends.

        :param status: How the run ended.
        :param reason: Why it ended early, kept if no stop reason was given.
        """
        with self._lock:
            self._status = status
            if self._reason is None:
                self._reason = reason
        with _registry_lock:
            if _registry.get(self._id) is self:
                del _registry[self._id]

    def __repr__(self) -> str:
        return f"RunHandle(id={self._id!r}, status={self._status.name})"


RunTarget: typing.TypeAlias = RunHandle | str | typing.Iterable[RunHandle | str]
"""What `stop` and `is_running` take: a handle, a run id, or several of either."""

_registry: dict[str, RunHandle] = {}
_registry_lock = threading.Lock()
_current: contextvars.ContextVar[tuple[RunHandle, ...]] = contextvars.ContextVar(
    "bores_current_runs", default=()
)


def make_current(handle: RunHandle) -> None:
    """
    Makes `handle` the current context's run, the one `stop()` with no target stops. A run does
    this each time it resumes, so with runs interleaved in one thread the current one is the one
    advanced last.

    :param handle: The run's handle.
    """
    others = tuple(item for item in _current.get() if item is not handle)
    _current.set((*others, handle))


def leave_current(handle: RunHandle) -> None:
    """
    Takes `handle` out of the current context's runs, by identity.

    :param handle: The run's handle.
    """
    _current.set(tuple(item for item in _current.get() if item is not handle))


def get_current() -> RunHandle | None:
    """The run `stop()` would stop in this context, the last one advanced that has not ended."""
    for handle in reversed(_current.get()):
        if handle.status in (RunStatus.PENDING, RunStatus.RUNNING):
            return handle
    return None


def resolve(target: RunTarget) -> list[RunHandle]:
    """
    Turns a target into the handles of the runs going.

    :param target: A handle, an id, or an iterable of them.
    :returns: The handles. An id no run has is logged and left out.
    """
    items: typing.Iterable[RunHandle | str]
    if isinstance(target, (RunHandle, str)):
        items = (target,)
    else:
        items = target
    found: list[RunHandle] = []
    for item in items:
        if isinstance(item, RunHandle):
            found.append(item)
            continue
        with _registry_lock:
            handle = _registry.get(item)
        if handle is None:
            logger.warning("No run with the id %r is going.", item)
        else:
            found.append(handle)
    return found


def stop(reason: str | None = None, *, target: RunTarget | None = None) -> Integer:
    """
    Asks runs to end cleanly after the step they are on. They yield their last update and end.

    :param reason: Why. Defaults to `"Stopped by user."`. A run keeps the first reason it is given.
    :param target: The run or runs to stop: a `RunHandle`, a run id, or several of either.
        `None` stops the run going in this context, the last one advanced. To stop every run in
        the process, give `target=active_runs()`.
    :returns: How many runs were asked to stop. A run that has ended or an id no run has is not
        counted, since a caller can always lose the race with a run that just ended.
    """
    if target is None:
        current = get_current()
        handles = [] if current is None else [current]
    else:
        handles = resolve(target)
    return sum(1 for handle in handles if handle.stop(reason))


def is_running(target: RunTarget | None = None) -> Boolean:
    """
    Whether runs are going.

    :param target: A `RunHandle`, a run id, or several of either. `None` asks about the run going
        in this context, so a loop over `run(...)` sees `True`.
    :returns: Whether any of the runs has started and not ended.
    """
    if target is None:
        return get_current() is not None
    return any(handle.is_running for handle in resolve(target))


def active_runs() -> tuple[RunHandle, ...]:
    """The handles of every run going in the process, in the order they started."""
    with _registry_lock:
        return tuple(_registry.values())


class RunGroup:
    """
    The handles of runs that belong together, such as the members of an ensemble, so they can be
    stopped as one. A handle added after the whole group was stopped starts out stopped.
    """

    __slots__ = ("_handles", "_lock", "_name", "_stopped_reason")

    def __init__(self, *, name: str | None = None) -> None:
        """
        :param name: Prefixes the id of every handle the group makes (`"<name>/<id>"`), so groups
            cannot clash with each other. Defaults to a short random one.
        """
        self._name: str = name if name is not None else uuid4().hex[:8]
        self._lock = threading.Lock()
        self._handles: dict[str, RunHandle] = {}
        self._stopped_reason: str | None = None

    @property
    def name(self) -> str:
        """The group's name."""
        return self._name

    @property
    def handles(self) -> tuple[RunHandle, ...]:
        """The handles added so far, in order."""
        with self._lock:
            return tuple(self._handles.values())

    @property
    def stopped(self) -> Boolean:
        """Whether the whole group was stopped."""
        return self._stopped_reason is not None

    def add(self, *, id: str | None = None) -> RunHandle:
        """
        Makes a handle for a member and keeps it.

        :param id: The member's name. The handle's id is `"<group name>/<id>"`. Defaults to the
            member's number.
        :returns: The handle, already stopped if the whole group was.
        :raises ValidationError: If the group has a member of that id.
        """
        with self._lock:
            member = id if id is not None else str(len(self._handles))
            if member in self._handles:
                raise ValidationError(f"The group {self._name!r} already has a member {member!r}.")
            handle = RunHandle(id=f"{self._name}/{member}")
            self._handles[member] = handle
            reason = self._stopped_reason
        if reason is not None:
            handle.stop(reason)
        return handle

    def stop(
        self, reason: str | None = None, *, members: typing.Iterable[str] | None = None
    ) -> Integer:
        """
        Asks members to stop.

        :param reason: Why. Defaults to `"Stopped by user."`.
        :param members: The members to stop, by the `id` they were added with. `None` stops all of
            them, and any member added later.
        :returns: How many members were asked to stop. A member that has ended is not counted.
        :raises ValidationError: If a member is not in the group.
        """
        with self._lock:
            if members is None:
                if self._stopped_reason is None:
                    self._stopped_reason = reason if reason is not None else DEFAULT_STOP_REASON
                chosen = list(self._handles.values())
            else:
                chosen = []
                for member in members:
                    if member not in self._handles:
                        raise ValidationError(
                            f"The group {self._name!r} has no member {member!r}."
                        )
                    chosen.append(self._handles[member])
        return sum(1 for handle in chosen if handle.stop(reason))
