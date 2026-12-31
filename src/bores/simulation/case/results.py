"""
What the run of a case gives back: `RunSummary`, and `RunUpdate`, which adds a state.

It does not import the loop (`bores.simulation.case.run`), so the run control, the observers and
the ensemble can use it alone.
"""

import typing

import attrs

from bores.blackoil.state import BlackOilModelState
from bores.outputs.run import OutputError
from bores.profiling import RunProfile
from bores.schedule.summary import SummaryReport
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.hints import Hint
from bores.simulation.monitoring.reports import StepReport
from bores.solvers.newton.ledger import MaterialBalanceLedger
from bores.types import Boolean, Integer, Number
from bores.utils import TABLE_WIDTH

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
    """The run's own seconds from the first step to the last: the solves, the schedule, the building
    of states and the observers, but not the setup and not the time the caller keeps the run
    between two items. It is current when an observer is told of a step."""

    setup_seconds: Number = 0.0
    """Seconds before the first step: validating the case and building the workspaces."""

    held_seconds: Number = 0.0
    """Seconds the caller kept the run between two items it yielded. The run does not count them
    in `wall_time`."""

    step_seconds: Number = 0.0
    """The sum of the accepted steps' own seconds (`StepReport.wall_time`)."""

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

    profile: RunProfile | None = None
    """Where the run's time went and how much work it did, summed over its attempts: the time of
    each phase and the counters, for the accepted steps and for the attempts that were cut. `None`
    for a run that was not profiled."""

    active_cells: Integer = 0
    """The active cells of the model, `0` for a run that did not get as far as building them."""

    hints: tuple[Hint, ...] = ()
    """The hints on the setup of the run (`bores.simulation.case.hints`), drawn when it ends. None
    unless `OutputOptions.hints` is set."""

    output_errors: list[OutputError] = attrs.field(factory=list)
    """
    The failures to write the files the run was asked for (`outputs=`): what was being written,
    the step and time it first failed at, the error, and how many times it came again. Empty for
    a run that wrote everything, and for one that wrote no files. A failed write does not stop
    the run, so this is where it can be seen.
    """

    capture_checkpoint: typing.Callable[[], RunCheckpoint] | None = attrs.field(
        default=None, repr=False, eq=False
    )
    """
    Takes a `RunCheckpoint` of the run as it stands, which is after the last accepted step when the
    run is between two items it yielded. Set by the run; `None` before it starts. It closes over
    the run's workspace, so it is not kept when the summary is pickled or copied: a summary that
    reaches another process or a copy has `None`, and a checkpoint can be taken only inside the
    run that made it.
    """

    def __getstate__(self) -> dict[str, typing.Any]:
        state = {field.name: getattr(self, field.name) for field in attrs.fields(type(self))}
        state["capture_checkpoint"] = None
        return state

    def __setstate__(self, state: dict[str, typing.Any]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)

    @property
    def between_steps_seconds(self) -> Number:
        """
        The part of `wall_time` that is in no step: the schedule, the building of states and the
        observers. `step_seconds + between_steps_seconds` is `wall_time`.

        :returns: Seconds.
        """
        return self.wall_time - self.step_seconds

    @property
    def total_seconds(self) -> Number:
        """
        What a stopwatch around the whole run reads: `setup_seconds + wall_time + held_seconds`.

        :returns: Seconds.
        """
        return self.setup_seconds + self.wall_time + self.held_seconds

    def describe_profile(
        self, *, table: Boolean = False, table_width: Integer = TABLE_WIDTH
    ) -> str:
        """
        A text block of where the run's time went and how much work it did.

        :param table: Draw the block as a table with a header row, rather than as aligned text.
        :param table_width: Columns the table is drawn within, if `table` is set.
        :returns: One line for each phase with its time, its share of the run and its wasted
            share, then the counters. A sentence saying so for a run that was not profiled.
        """
        if self.profile is None:
            return "The run was not profiled."
        return self.profile.describe(
            wall_time=self.wall_time, table=table, table_width=table_width
        )

    def profile_totals(self) -> dict[str, Number]:
        """
        The run's profile as plain numbers.

        :returns: Seconds and wasted seconds of each phase, the counters and their wasted parts,
            the setup time, the time in no phase and the wall time, by name. Empty for a run that
            was not profiled.
        """
        if self.profile is None:
            return {}
        return self.profile.as_dict(wall_time=self.wall_time)


YieldStates = Boolean | typing.Collection[int] | typing.Callable[[StepReport], Boolean]
"""What `yield_states` takes: a switch, the accepted step numbers wanted, or a predicate."""


class RunUpdate(typing.NamedTuple):
    """What `run` yields when it yields states."""

    state: BlackOilModelState
    """The model state, with the case's precision."""

    summary: RunSummary
    """What the run has done so far. The same object every time, so it is final after the last."""
