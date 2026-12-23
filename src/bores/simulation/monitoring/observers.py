"""
The hooks of an observer, and how they are called.

- `on_run_start(RunInfo)` once, before the first step;
- `on_step_accepted(StepReport)` after every accepted step;
- `on_step_rejected(RejectionReport)` after every step the solver or the timer cut;
- `on_run_end(RunSummary, error)` once, also when the run fails or its generator is closed.

Subclass `RunObserver`, or write any class with one or more of these hooks: the missing ones are
skipped.

An observer that raises is reported once in the log and then dropped, so a broken display never ends
a simulation.
"""

from __future__ import annotations

import logging
import typing

from bores.errors import ValidationError
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport

if typing.TYPE_CHECKING:
    from bores.simulation.case.results import RunSummary
    from bores.simulation.ensemble.observers import EnsembleObserver

__all__ = ["RunObserver", "notify"]

logger = logging.getLogger(__name__)


@typing.runtime_checkable
class RunObserver(typing.Protocol):
    """
    What watches the run of one case. There are two ways to make one:

    - subclass it and override the hooks of interest: the others do nothing;
    - write any class with one or more of the hooks. The missing ones are skipped. A type checker,
      and `isinstance`, take such a class for a `RunObserver` only if it has all of them.

    `RunObserver()` itself cannot be made, as it is a protocol. An observer is used by one run at a
    time, in the process of that run. If a hook raises, the error is logged and the observer is
    dropped.
    """

    def on_run_start(self, info: RunInfo) -> None:
        """
        Called once before the first step.

        :param info: What the run is about: its length, its cells, its components and its metrics.
        """

    def on_step_accepted(self, report: StepReport) -> None:
        """
        Called after every accepted step.

        :param report: The step: its size, its convergence, its wells and the metrics due at it.
        """

    def on_step_rejected(self, report: RejectionReport) -> None:
        """
        Called after every step the solver or the timer cut.

        :param report: The attempt that failed, and why.
        """

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        """
        Called once when the run ends.

        :param summary: What the run did, `None` if it ended before it could be summarized.
        :param error: The exception that broke the run, `None` if it did not fail. The caller of
            the run gets it as the cause of a `SimulationCaseError`.
        """


RUN_HOOKS = ("on_run_start", "on_step_accepted", "on_step_rejected", "on_run_end")
"""The hooks of a `RunObserver`."""


def check_run_observers(observers: typing.Iterable[typing.Any]) -> None:
    """
    Refuses what cannot watch the run of one case.

    :param observers: The observers given for the run.
    :raises ValidationError: If one of them has none of the `RUN_HOOKS`.
    """
    for observer in observers:
        if not any(callable(getattr(observer, hook, None)) for hook in RUN_HOOKS):
            hooks = ", ".join(f"`{hook}`" for hook in RUN_HOOKS)
            raise ValidationError(
                f"The run of one case is watched by `RunObserver`s, not by a "
                f"{type(observer).__name__}, which has none of the hooks {hooks}. An "
                "`EnsembleObserver` watches an ensemble."
            )


def notify(
    observers: list[RunObserver] | list[EnsembleObserver],
    hook: str,
    *arguments: typing.Any,
    raising: bool = False,
) -> None:
    """
    Calls `hook` of every observer that has it. An observer that raises is logged once and removed
    from `observers`, so the run goes on without it.

    :param observers: The live observers, edited in place.
    :param hook: Name of the hook, such as `"on_step_accepted"`.
    :param arguments: What to hand each hook.
    :param raising: Let the error of an observer through, for a test of an observer.
    """
    for observer in tuple(observers):
        called = getattr(observer, hook, None)
        if called is None:
            continue
        try:
            called(*arguments)
        except Exception:
            if raising:
                raise
            logger.exception(
                f"Observer {type(observer).__name__} failed in {hook} and is dropped from the run."
            )
            observers.remove(observer)  # type: ignore[arg-type]
