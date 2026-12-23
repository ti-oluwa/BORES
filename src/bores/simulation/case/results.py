"""
What the run of a case gives back: `RunSummary`, and `RunUpdate`, which adds a state.

It does not import the loop (`bores.simulation.case.run`), so the run control, the observers and
the ensemble can use it alone.
"""

import typing

import attrs

from bores.blackoil.state import BlackOilModelState
from bores.schedule.summary import SummaryReport
from bores.simulation.monitoring.reports import StepReport
from bores.solvers.ledger import MaterialBalanceLedger
from bores.types import Boolean, Integer, Number

__all__ = ["RunSummary", "RunUpdate", "YieldStates"]


@attrs.define(slots=True)
class RunSummary:
    """What a run did, returned by `run` when it finishes."""

    steps: Integer = 0
    """Accepted steps."""

    rejections: Integer = 0
    """Steps that were cut and retried."""

    newton_iterations: Integer = 0
    """Newton iterations over the accepted steps."""

    time: Number = 0.0
    """Simulation time reached, in the model's time unit as the timer counts it, so nothing is
    converted away from the compiled case. The reports observers get are in days."""

    wall_time: Number = 0.0
    """Seconds spent in the loop."""

    stopped_by_schedule: Boolean = False
    """Whether an `EndRun` action ended the run."""

    stop_reason: str | None = None
    """Why the run ended early: the reason given to `stop`, the `EndRun` action's, or that its
    generator was closed. `None` if the run reached the end of its timer, even if a stop came during
    its last step."""

    cumulative_mass_balance_error: tuple[Number, ...] = ()
    """
    Per component, the sum over the accepted steps of the converged step's `dt |sum R| / sum PV`:
    what the run lost or made up, as a fraction of the pore volume, counting the wells and the
    boundaries as inflow and outflow. Zero for a run that conserves mass.
    """

    maximum_mass_balance_error: Number = 0.0
    """The largest `dt |sum R| / sum PV` of any accepted step, over the components."""

    ledger: MaterialBalanceLedger | None = None
    """
    The material balance of the run by component, in surface volumes: what was in the grid, what
    the injectors and the boundaries put in, what the producers took out and what was left.
    """

    report: SummaryReport | None = None
    """
    The summary vectors the case's schedule recorded during the run: `case.summary`, which the
    `SUMMARY` section of a deck fills. `report.as_dataframe()` is the table of them.
    """


YieldStates = Boolean | typing.Collection[int] | typing.Callable[[StepReport], Boolean]
"""What `yield_states` takes: a switch, the accepted step numbers wanted, or a predicate."""


class RunUpdate(typing.NamedTuple):
    """What `run` yields when it yields states."""

    state: BlackOilModelState
    """The model state, with the case's precision."""

    summary: RunSummary
    """What the run has done so far. The same object every time, so it is final after the last."""
