"""
Controlling runs from outside the loop that drives them: stop one, several or a group.

A `RunHandle` belongs to one run. `bores.run(case, handle=handle)` ties the run to it, and
`handle.stop()` ends that run cleanly after the step it is on, from any thread. The handle is the
control. `stop(target=...)`, `is_running` and `active_runs` look handles up by id on top of it, and
a `RunGroup` holds the handles of runs that belong together, such as the members of an ensemble.

A run reads its handle's flag after every accepted step, and between a rejected attempt and its
retry. That is one `threading.Event.is_set` read, with no lock and no I/O.

Locks, in the one order they are ever taken: the registry lock, then a handle's lock. A group's lock
is never held while a handle's lock is taken or a callback runs, so a stop callback may call back
into the group.
"""

import contextvars
import enum
import logging
import threading
import types
import typing
import weakref
from uuid import uuid4

from typing_extensions import Self

from bores.errors import ValidationError
from bores.types import Boolean, Integer

if typing.TYPE_CHECKING:
    from bores.simulation.case.results import RunSummary

__all__ = ["RunGroup", "RunHandle", "RunStatus", "RunTarget", "active_runs", "is_running", "stop"]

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

    __slots__ = (
        "__weakref__",
        "_event",
        "_id",
        "_lock",
        "_on_stop",
        "_reason",
        "_status",
        "_summary",
    )

    def __init__(self, *, id: str | None = None) -> None:
        """
        :param id: The name the run is known by to `stop(target=...)` and `is_running`. It has to
            differ from the id of every run going. Defaults to a short random one.
        """
        self._id: str = id if id is not None else uuid4().hex[:8]
        self._event = threading.Event()
        self._lock = threading.RLock()
        self._status = RunStatus.PENDING
        self._reason: str | None = None
        self._summary: RunSummary | None = None
        self._on_stop: StopCallback | None = None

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
        starts, then the run yields its initial item, takes no steps and ends. The stop callback,
        if one is set, is called by the first stop that takes effect, in the calling thread and
        after the handle's lock is released.

        :param reason: Why. Defaults to `"Stopped by user."`. Only the first reason is kept.
        :returns: `False` if the run has already ended, `True` otherwise.
        """
        callback: StopCallback | None = None
        kept: str | None = None
        with self._lock:
            if self._status in _ENDED:
                return False

            if not self._event.is_set():
                self._reason = reason if reason is not None else DEFAULT_STOP_REASON
                self._event.set()
                callback = self._on_stop
                self._on_stop = None
                kept = self._reason

        if callback is not None:
            _notify(callback, kept)
        return True

    def set_stop_callback(self, callback: "StopCallback | None") -> None:
        """
        Sets the function that hears the stop, so a scheduler need not poll. It is called once, with
        the reason, by the thread whose `stop` took effect first. If the run was stopped already, it
        is called now, in this thread. A run that ended without a stop never calls it. An exception
        in it is logged and swallowed. Setting another one replaces the first if the run was not
        stopped yet.

        :param callback: The function, or `None` to remove it.
        """
        with self._lock:
            if not self._event.is_set():
                self._on_stop = None if self._status in _ENDED else callback
                return
            kept = self._reason

        if callback is not None:
            _notify(callback, kept)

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

            with self._lock:
                self._summary = summary
                self._status = RunStatus.RUNNING
            _registry[self._id] = self

    def finish(self, *, status: RunStatus, reason: str | None = None) -> None:
        """
        Marks the run as ended, takes it out of the registry and drops its stop callback. `run`
        calls this as it ends. Calling it again changes nothing.

        :param status: How the run ended.
        :param reason: Why it ended early, kept if no stop reason was given.
        """
        with self._lock:
            if self._status in _ENDED:
                return
            self._status = status
            self._on_stop = None
            if self._reason is None:
                self._reason = reason

        with _registry_lock:
            if _registry.get(self._id) is self:
                del _registry[self._id]

    def __repr__(self) -> str:
        return f"RunHandle(id={self._id!r}, status={self._status.name})"


StopCallback: typing.TypeAlias = typing.Callable[[str], None]
"""A function that hears why a run was stopped."""


def _notify(callback: StopCallback, reason: str | None) -> None:
    """Calls a stop callback, logging and swallowing what it raises."""
    try:
        callback(reason if reason is not None else DEFAULT_STOP_REASON)
    except Exception:
        logger.exception("A run's stop callback raised.")


_registry: "weakref.WeakValueDictionary[str, RunHandle]" = weakref.WeakValueDictionary()
"""
The runs going, by id. It holds them weakly, so a run that is dropped without ending leaves
no entry behind. The run's own frame keeps its handle alive while it goes.
"""
_registry_lock = threading.RLock()
_current: contextvars.ContextVar[tuple["RunOwner", ...]] = contextvars.ContextVar(
    "bores_current_runs", default=()
)


def make_current(owner: "RunOwner") -> None:
    """
    Makes `owner` the current context's run, the one `stop()` with no target stops. A run does
    this each time it resumes, so with runs interleaved in one thread the current one is the one
    advanced last. A group is the owner of an ensemble's loop: `stop()` there stops all its members.

    :param owner: The run's handle, or the group of an ensemble's runs.
    """
    others = tuple(item for item in _current.get() if item is not owner)
    _current.set((*others, owner))


def leave_current(owner: "RunOwner") -> None:
    """
    Takes `owner` out of the current context's runs, by identity.

    :param owner: The run's handle, or the group.
    """
    _current.set(tuple(item for item in _current.get() if item is not owner))


def get_current() -> "RunOwner | None":
    """The run or group `stop()` would stop in this context, the last one advanced that is not over."""
    for owner in reversed(_current.get()):
        if isinstance(owner, RunGroup):
            if not owner.closed:
                return owner
        elif owner.status in (RunStatus.PENDING, RunStatus.RUNNING):
            return owner
    return None


def _split(target: "RunTarget") -> tuple[list["RunGroup"], list[RunHandle]]:
    """Sorts a target into its groups and the handles it names. An unknown id is logged."""
    items: typing.Iterable[RunHandle | RunGroup | str]
    if isinstance(target, (RunHandle, RunGroup, str)):
        items = (target,)
    else:
        items = target

    groups: list[RunGroup] = []
    handles: list[RunHandle] = []
    for item in items:
        if isinstance(item, RunGroup):
            groups.append(item)
        elif isinstance(item, RunHandle):
            handles.append(item)
        else:
            with _registry_lock:
                handle = _registry.get(item)
            if handle is None:
                logger.warning("No run with the id %r is going.", item)
            else:
                handles.append(handle)
    return groups, handles


def resolve(target: "RunTarget") -> list[RunHandle]:
    """
    Turns a target into the handles of the runs it stands for. A group stands for the members it
    has when this is called.

    :param target: A handle, a group, an id, or an iterable of them.
    :returns: The handles, each once. An id no run has is logged and left out.
    """
    groups, handles = _split(target)
    for group in groups:
        handles.extend(group.handles)
    return list({id(handle): handle for handle in handles}.values())


def stop(reason: str | None = None, *, target: "RunTarget | None" = None) -> Integer:
    """
    Asks runs to end cleanly after the step they are on. They yield their last update and end.

    :param reason: Why. Defaults to `"Stopped by user."`. A run keeps the first reason it is given.
    :param target: The run or runs to stop: a `RunHandle`, a `RunGroup`, a run id, or several of
        them. A group is stopped whole, so a member added to it later starts out stopped. `None`
        stops the run going in this context, the last one advanced, or the group of an ensemble
        whose loop this is. To stop every run in the process, give `target=active_runs()`.
    :returns: How many runs were asked to stop. A run that has ended or an id no run has is not
        counted, since a caller can always lose the race with a run that just ended.
    """
    if target is None:
        current = get_current()
        if current is None:
            return 0
        if isinstance(current, RunGroup):
            return current.stop(reason)
        return int(current.stop(reason))

    groups, handles = _split(target)
    for group in groups:
        handles.extend(group._claim(reason=reason, members=None))
    unique = list({id(handle): handle for handle in handles}.values())
    return sum(1 for handle in unique if handle.stop(reason))


def is_running(target: "RunTarget | None" = None) -> Boolean:
    """
    Whether runs are going.

    :param target: A `RunHandle`, a `RunGroup`, a run id, or several of them. `None` asks about
        the run or group going in this context, so a loop over `run(...)` sees `True`.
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
    stopped as one. A handle added after the whole group was stopped starts out stopped. Call
    `close` when the runs are over, so the group lets go of its handles.
    """

    __slots__ = ("_closed", "_count", "_handles", "_lock", "_name", "_stopped_reason")

    def __init__(self, *, name: str | None = None) -> None:
        """
        :param name: Prefixes the id of every handle the group makes (`"<name>/<id>"`), so groups
            cannot clash with each other. Defaults to a short random one.
        """
        self._name: str = name if name is not None else uuid4().hex[:8]
        self._lock = threading.RLock()
        self._handles: dict[str, RunHandle] = {}
        self._stopped_reason: str | None = None
        self._count: int = 0
        self._closed: bool = False

    @property
    def name(self) -> str:
        """The group's name."""
        return self._name

    @property
    def handles(self) -> tuple[RunHandle, ...]:
        """The handles it holds, in the order they were added."""
        with self._lock:
            return tuple(self._handles.values())

    @property
    def stopped(self) -> Boolean:
        """Whether the whole group was stopped."""
        return self._stopped_reason is not None

    @property
    def closed(self) -> Boolean:
        """Whether `close` was called."""
        return self._closed

    @property
    def is_running(self) -> Boolean:
        """Whether any member has started and not ended."""
        return any(handle.is_running for handle in self.handles)

    def members(self) -> typing.Mapping[str, RunHandle]:
        """
        A read-only snapshot of the members by the `id` they were added with. It does not change
        as members are added or dropped later.
        """
        with self._lock:
            return types.MappingProxyType(dict(self._handles))

    def statuses(self) -> typing.Mapping[str, RunStatus]:
        """A read-only snapshot of where each member is, by the `id` it was added with."""
        return types.MappingProxyType({
            member: handle.status for member, handle in self.members().items()
        })

    def add(self, *, id: str | None = None) -> RunHandle:
        """
        Makes a handle for a member and keeps it.

        :param id: The member's name. The handle's id is `"<group name>/<id>"`. Defaults to the
            member's number.
        :returns: The handle, already stopped if the whole group was.
        :raises ValidationError: If the group has a member of that id or was closed.
        """
        with self._lock:
            if self._closed:
                raise ValidationError(f"The group {self._name!r} is closed.")

            member = id if id is not None else str(self._count)
            if member in self._handles:
                raise ValidationError(f"The group {self._name!r} already has a member {member!r}.")

            handle = RunHandle(id=f"{self._name}/{member}")
            self._handles[member] = handle
            self._count += 1
            reason = self._stopped_reason

        if reason is not None:
            handle.stop(reason)
        return handle

    def _claim(
        self, *, reason: str | None, members: typing.Iterable[str] | None
    ) -> list[RunHandle]:
        """
        Chooses the handles a stop is for, and when it is for all of them records the stop so a
        member added later starts out stopped. Takes only the group's lock.
        """
        with self._lock:
            if members is None:
                if self._stopped_reason is None and not self._closed:
                    self._stopped_reason = reason if reason is not None else DEFAULT_STOP_REASON
                return list(self._handles.values())

            chosen: list[RunHandle] = []
            for member in members:
                if member not in self._handles:
                    raise ValidationError(f"The group {self._name!r} has no member {member!r}.")
                chosen.append(self._handles[member])
            return chosen

    def stop(
        self, reason: str | None = None, *, members: typing.Iterable[str] | None = None
    ) -> Integer:
        """
        Asks members to stop. Their stop callbacks run here, after the group's lock is released.

        :param reason: Why. Defaults to `"Stopped by user."`.
        :param members: The members to stop, by the `id` they were added with. `None` stops all of
            them, and any member added later.
        :returns: How many members were asked to stop. A member that has ended is not counted.
        :raises ValidationError: If a member is not in the group.
        """
        chosen = self._claim(reason=reason, members=members)
        return sum(1 for handle in chosen if handle.stop(reason))

    def prune(self) -> Integer:
        """
        Drops the members that have ended, so a long ensemble does not hold every finished handle.

        :returns: How many were dropped.
        """
        with self._lock:
            ended = [member for member, handle in self._handles.items() if handle.status in _ENDED]
            for member in ended:
                del self._handles[member]
        return len(ended)

    def close(self) -> None:
        """
        Lets go of every handle and refuses new members. A run still going keeps its own handle, so
        it ends as usual. Closing twice is fine. A closed group is no longer the current run.
        """
        with self._lock:
            self._closed = True
            self._handles.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


RunTarget: typing.TypeAlias = (
    RunHandle | RunGroup | str | typing.Iterable[RunHandle | RunGroup | str]
)
"""What `stop` and `is_running` take: a handle, a group, a run id, or several of them."""

RunOwner: typing.TypeAlias = RunHandle | RunGroup
"""What can be the current run: one run's handle, or the group of an ensemble."""
