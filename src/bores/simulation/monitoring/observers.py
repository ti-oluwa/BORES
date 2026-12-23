"""
The hooks of an observer, and how they are called.

- `on_run_start(RunInfo)` once, before the first step;
- `on_step_accepted(StepReport)` after every accepted step;
- `on_step_rejected(RejectionReport)` after every step the solver or the timer cut;
- `on_run_end(RunSummary, error)` once, also when the run fails or its generator is closed.

An observer that raises is reported once in the log and then dropped, so a broken display never ends
a simulation.
"""

from __future__ import annotations

import logging
import typing

from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport

if typing.TYPE_CHECKING:
    from bores.simulation.case.results import RunSummary
    from bores.simulation.ensemble.observers import EnsembleObserver

__all__ = ["RunObserver", "notify"]

logger = logging.getLogger(__name__)


class RunObserver:
    """Base class for receiving progress reports from a simulation run.

    Override the hooks of interest: they are called at run start, after accepted or rejected steps,
    and when the run ends. All hooks are no-ops by default. An observer instance is used by one run
    at a time; if a hook raises, the run logs the error and drops that observer.
    """

    def on_run_start(self, info: RunInfo) -> None:
        """Called once before the first step."""

    def on_step_accepted(self, report: StepReport) -> None:
        """Called after every accepted step."""

    def on_step_rejected(self, report: RejectionReport) -> None:
        """Called after every cut step."""

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        """
        Called once when the run ends.

        :param summary: What the run did, `None` if it ended before it could be summarized.
        :param error: The exception that broke the run, `None` if it did not fail. The caller of
            the run gets it as the cause of a `SimulationCaseError`.
        """


def notify(
    observers: list[RunObserver] | list[EnsembleObserver],
    hook: str,
    *arguments: typing.Any,
    raising: bool = False,
) -> None:
    """
    Calls `hook` of every observer that has it. An observer that raises is logged once and removed from
    `observers`, so the run goes on without it.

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
