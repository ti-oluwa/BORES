"""
Watching an ensemble: the hooks of an `EnsembleObserver`, and what they are told.

Subclass it, or write any class with one or more of its hooks. It hears of the start and the end of
every member and, a few times a second at most, of the latest step of each running one.
`EnsembleLogObserver`, `EnsembleProgressObserver` and `EnsemblePanelObserver` are the ready-made
ones.
"""

from __future__ import annotations

import typing

import attrs

from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.types import Boolean, Integer

if typing.TYPE_CHECKING:
    from pathlib import Path

    from bores.simulation.ensemble.results.base import EnsembleSummary, MemberFailure, MemberResult
    from bores.simulation.monitoring.metrics import Metric

__all__ = ["EnsembleInfo", "EnsembleObserver", "MemberProgress"]


@attrs.frozen(kw_only=True)
class EnsembleInfo:
    """Describes an ensemble to an observer when it starts."""

    name: str
    """The ensemble's name, the first part of every member's run id."""

    member_ids: tuple[str, ...]
    """Ids of the members, in the order they were given."""

    resumed_ids: tuple[str, ...] = ()
    """Ids of the members an earlier run of the ensemble finished, which are not run again."""

    executor: str = "serial"
    """What runs the members, `"serial"` or `"process"`."""

    worker_count: Integer = 1
    """Members that may run at once."""

    thread_count: Integer | None = None
    """Threads each member may use, `None` for no limit of the ensemble's own."""

    metrics: tuple[Metric, ...] = ()
    """The metrics recorded for every member, for their units and formats."""

    pilot: bool = False
    """Whether the first member runs alone until its first step. It may be compiling kernels until
    then, which takes many minutes with an empty cache."""

    directory: Path | None = None
    """The results directory, `None` for a temporary one."""


@attrs.frozen(kw_only=True)
class MemberProgress:
    """The latest accepted step of a running member."""

    member: str
    """Id of the member."""

    report: StepReport
    """The step, with the metrics due at it. Its `wells` are empty: they would make the message
    large for a field of hundreds of wells. A member observer (`member_observers=`) or the history
    has them."""

    rejections: Integer = 0
    """Steps cut so far, counting those between two progress reports."""

    last_rejection: RejectionReport | None = None
    """The last cut step, `None` if none was."""

    newton_iterations: Integer = 0
    """Newton iterations of the accepted steps so far."""

    state_count: Integer = 0
    """Model states of the member written so far, all of which can be read. It is the total, so a
    progress report that was left out loses nothing."""

    state_failures: Integer = 0
    """Writes of a state that failed so far, with `StateOutput.on_write_error` at `"ignore"` or
    `"stop"`."""


@typing.runtime_checkable
class EnsembleObserver(typing.Protocol):
    """
    What watches an ensemble. There are two ways to make one:

    - subclass it and override the hooks of interest: the others do nothing;
    - write any class with one or more of the hooks. The missing ones are skipped. A type checker,
      and `isinstance`, take such a class for an `EnsembleObserver` only if it has all of them.

    `EnsembleObserver()` itself cannot be made, as it is a protocol.

    An observer lives in the process that iterates over the ensemble, whatever runs the members, so
    it is never pickled. A member's hooks come in the order start, progress, end, but members are
    not ordered among each other. A member that is tried again after a failure starts again. If a
    hook raises, the error is logged and the observer is dropped: its `on_ensemble_end` is called
    with that error, and then nothing more.
    """

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        """
        Called once before the first member.

        :param info: The ensemble: its members, its executor and its metrics.
        """

    def on_member_start(self, member: str, info: RunInfo) -> None:
        """
        Called when a member's case is built and its run starts.

        :param member: Id of the member.
        :param info: What its run is about.
        """

    def on_member_progress(self, progress: MemberProgress) -> None:
        """
        Called with a member's latest step, at most once per `Ensemble.progress_interval`. The
        steps in between are left out. Its last step always arrives before its end.

        :param progress: The member's id, its latest step and its cuts so far.
        """

    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        """
        Called when a member that failed is started again, before its `on_member_start`. Only a
        failure of the worker, such as a crash or a lack of memory, is tried again, up to
        `SchedulerOptions.retries` times. A hook that this observer does not have is skipped.

        :param member: Id of the member.
        :param attempt: Which attempt it is now, from 2.
        :param failure: What the attempt before it failed with.
        """

    def on_member_end(self, result: MemberResult) -> None:
        """
        Called once for every member that ends, also for one that failed or never started. Not
        called for a member that an earlier run finished.

        :param result: How the member ended, with its summary or its failure.
        """

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        """
        Called once when the ensemble ends, or earlier if a hook of this observer raises.

        :param summary: What the members did.
        :param error: The exception that ended the ensemble early, `None` if none did. For an
            observer that is dropped, what its own hook raised.
        """


ENSEMBLE_HOOKS = (
    "on_ensemble_start",
    "on_member_start",
    "on_member_progress",
    "on_member_retry",
    "on_member_end",
    "on_ensemble_end",
)
"""The hooks of an `EnsembleObserver`."""


def has_ensemble_hooks(observer: object) -> Boolean:
    """
    Says whether an object can watch an ensemble.

    :param observer: The object.
    :returns: Whether it has at least one of the `ENSEMBLE_HOOKS`.
    """
    return any(callable(getattr(observer, hook, None)) for hook in ENSEMBLE_HOOKS)
