"""
Main simulation entry point.
"""

import typing

import numpy as np

from bores.blackoil.state import BlackOilModelState
from bores.errors import ValidationError
from bores.outputs.restart import RestartPoint
from bores.outputs.run import OutputRequest
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.results import RunSummary, RunUpdate, YieldStates
from bores.simulation.case.run import run_case
from bores.simulation.control import RunGroup, RunHandle
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.executors.base import MemberObserverFactory
from bores.simulation.ensemble.members import MemberSource
from bores.simulation.ensemble.observers import EnsembleObserver
from bores.simulation.ensemble.results.base import EnsembleUpdate
from bores.simulation.ensemble.run import run_ensemble
from bores.simulation.monitoring.displays import Display
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver, check_run_observers
from bores.simulation.monitoring.reports import StepReport
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.types import Boolean, Integer, PathOrStr

__all__ = ["run", "states_of"]


@typing.overload
def run(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[False] = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    outputs: OutputRequest = None,
) -> typing.Generator[RunSummary, None, None]: ...
@typing.overload
def run(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[True],
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    outputs: OutputRequest = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def run(
    case: SimulationCase,
    *,
    yield_states: typing.Collection[int] | typing.Callable[[StepReport], Boolean],
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    outputs: OutputRequest = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def run(
    case: SimulationCase,
    *,
    yield_states: Boolean,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    outputs: OutputRequest = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]: ...
@typing.overload
def run(
    case: Ensemble | typing.Iterable[MemberSource],
    *,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[EnsembleObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    member_observers: MemberObserverFactory | None = None,
    group: RunGroup | None = None,
) -> typing.Generator[EnsembleUpdate, None, None]: ...


def run(
    case: SimulationCase | Ensemble | typing.Iterable[MemberSource],
    *,
    yield_states: YieldStates = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] | typing.Sequence[EnsembleObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    outputs: OutputRequest = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    member_observers: MemberObserverFactory | None = None,
    group: RunGroup | None = None,
) -> typing.Generator[RunUpdate | RunSummary | EnsembleUpdate, None, None]:
    """
    Runs one case, or every member of an ensemble, yielding progress along the way.

    One case runs to the end of its timer. The run's constants (`case.runspec.constants`) are in
    force while it runs, and the arrays of the states it yields have the case's precision
    (`case.output_precision`). The solve itself is in double precision.

    An ensemble, or several cases or decks, yields an `EnsembleUpdate` when a member starts, moves
    on and ends, and one at the end whose `summary` holds every member's result:

    ```python
    *_, last = bores.run([case, other_case])
    last.summary.as_dataframe()
    ```

    Arguments for the other kind of run are refused.

    :param case: The case, whose summary report is filled, so it is run once. Or an `Ensemble`, or several
        cases, decks, `DeckMember`s or `Member`s, which become an `Ensemble` with its defaults. An
        ensemble works on copies, so its cases can be run again.
    :param yield_states: Whether, and when, to build model states. `False` (the default) builds
        none and yields the `RunSummary` after every accepted step. `True` yields a `RunUpdate`
        (state and summary) for the initial state, at every `output_frequency`-th accepted step, at
        the report times and at the end. A collection of accepted step numbers, such as `{0, 10,
        50}` with 0 for the initial state, or a predicate of the accepted step's `StepReport`, such
        as `lambda report: report.time >= 365` (days), yields a `RunUpdate` at the steps chosen and
        at the last one; `output_frequency` and the report times do not apply to them. For one case only.
    :param newton_options: Newton options that take the place of `case.runspec.newton_options`, of
        every member for an ensemble. `None` (the default) uses the case's.
    :param observers: For one case, `RunObserver`s told of the start of the run, of every accepted
        and every cut step and of the end. For an ensemble, `EnsembleObserver`s told of the start
        and the end of the ensemble and of its members, and of the latest step of each running one.
        One that raises is logged and dropped, and the run goes on. None by default.
    :param member_observers: For an ensemble only: a function that is given a member's id and
        returns the `RunObserver`s of its run. They hear of every step, and live in the process the
        member runs in, so with worker processes it has to pickle. `None` (the default) for no such
        observers.
    :param metrics: `Metric`s evaluated at accepted steps, each as often as its `every` says, and
        handed to the observers in `StepReport.metrics`. One that raises is recorded as `NaN`. None
        by default.
    :param display: How to show progress: `"panel"` for a live terminal panel, `"bar"` for a
        progress bar, `"log"` for lines in the log, or `"none"` (the default). An ensemble has one
        display for all its members.
    :param every: Accepted steps between two refreshes of a case's panel or two lines of the log
        (of the same member, for an ensemble), 1 by default. The bar and an ensemble's panel ignore
        it.
    :param validate: Whether to check each case with `SimulationCase.validate` before it runs.
        `True` by default. Turn it off for a case that is already known to be valid.
    :param profile: Whether the run times its phases and counts its work (`RunSummary.profile`,
        `StepReport.profile`, the profile logged at the end). `None` (the default) takes
        `output_options.profile` of the run spec, which `BORES_PROFILE` sets (on without it).
    :param handle: For one case only: the `RunHandle` of the run, to stop it from another thread or
        by its id. It serves one run, and its id must differ from that of every run going. `None`
        (the default) makes one.
    :param restart: For one case only: a `RunCheckpoint` of an earlier run of the case
        (`summary.capture_checkpoint()` while that run is between two items). The run continues
        from it instead of from the start.
    :param outputs: For one case only: the summary files to write while it runs, a row for each
        accepted step (an `OutputPlan`, a directory or `True`, see `run_case`). `None` (the
        default) writes none. A write that fails does
        not stop the run, and is listed in `RunSummary.output_errors`.
    :param group: For an ensemble only: the `RunGroup` to add a handle to for each member, to stop
        them together or one by one. Its name takes the place of the ensemble's in the run ids.
        `None` (the default) makes one with the ensemble's name for the time of the run.
    :returns: A generator that runs the case or the members as it is iterated over. What it
        yields for one case follows from `yield_states`: `RunSummary` for `False`, `RunUpdate` for
        `True`, `RunUpdate` for a collection or a predicate, and one or the other for a `bool`
        known only at run time. For an ensemble it yields `EnsembleUpdate`. The summary is one live
        object, so it is final after the last item.
    :raises SimulationCaseError: If the run of the one case fails, such as when a step cannot be
        solved at the smallest step the timer allows or a schedule action raises. Its `summary` is
        what the run did until then, and its `__cause__` the error that broke it. Observers get
        that error. A member of an ensemble that fails does not raise.
    :raises EnsembleError: If more members failed than `Ensemble.maximum_failures`, after the last
        update, or if a worker process runs its parent's script again.
    :raises ValidationError: If an observer has none of the hooks for this kind of run, `display`
        is not one of the names above, two metrics share a name, `handle` was used already, a run
        with its id is going, the results directory cannot be used, or an argument is not for this
        kind of run.
    :raises FileExistsError: If `outputs` would write a file that is there and does not allow
        replacing it.
    :raises CaseValidationError: If `validate` is set and the one case is not valid.
    """
    if isinstance(case, SimulationCase):
        if member_observers is not None or group is not None:
            raise ValidationError(
                "`member_observers` and `group` are for an ensemble. For one case, pass "
                "`observers` and `handle`."
            )
        # Here too, as `run_case` checks nothing until its first item is asked for
        check_run_observers(observers)
        return run_case(
            case,
            yield_states=yield_states,
            newton_options=newton_options,
            observers=typing.cast("typing.Sequence[RunObserver]", observers),
            metrics=metrics,
            display=display,
            every=every,
            validate=validate,
            profile=profile,
            handle=handle,
            restart=restart,
            outputs=outputs,
        )

    if not isinstance(yield_states, (bool, np.bool_)) or yield_states:
        raise ValidationError(
            "An ensemble yields no states. Pass `output=EnsembleOutput(directory=..., states=...)` "
            "to the ensemble to write each member's states where it runs, and read them with "
            "`MemberResult.load_states()`. To use the states as the member makes them, pass "
            "`member_observers`, or a metric that reads `context.state()`."
        )
    if outputs is not None:
        raise ValidationError(
            "`outputs` is for one case. An ensemble writes its members' files where it is asked "
            "to, with `EnsembleOutput`."
        )
    if restart is not None:
        raise ValidationError("`restart` is for one case. An ensemble starts each member afresh.")
    if handle is not None:
        raise ValidationError(
            "A `RunHandle` serves one run. Pass `group=RunGroup(...)` to control an ensemble."
        )
    return run_ensemble(
        case,
        newton_options=newton_options,
        observers=typing.cast("typing.Sequence[EnsembleObserver]", observers),
        member_observers=member_observers,
        metrics=metrics,
        display=display,
        every=every,
        validate=validate,
        profile=profile,
        group=group,
    )


def states_of(
    updates: typing.Iterable[RunUpdate | RunSummary],
) -> typing.Generator[BlackOilModelState, None, None]:
    """
    Adapts an iterable of `RunUpdate` to one that yields just the model state of each, mostly for
    use as the source of a `DataStream`, which streams and stores serializable items. Items that
    carry no state (a `RunSummary`) are skipped, and the source is closed with the adapter.

    ```python
    stream = DataStream(
        BlackOilModelState,
        source=states_of(run(case, yield_states=True)),
        store=store,
    )
    ```

    :param updates: What `run` or `SimulationCase.run` returns.
    :returns: A generator of the state of every `RunUpdate`, in order.
    """
    try:
        for update in updates:
            if isinstance(update, RunUpdate):
                yield update.state
    finally:
        close = getattr(updates, "close", None)
        if close is not None:
            close()
