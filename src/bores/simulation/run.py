"""
The main run loop of the simulation.

`run` is a generator. By default, it builds no states and yields the `RunSummary` alone after every
accepted step, which is all a caller needs who only wants the summary report. With
`yield_states=True` it yields a `RunUpdate`, the model state with the `RunSummary` so far, first
for the initial state, then after every `output_frequency` accepted steps and after the last
one.

The summary is one live object, so the last item yielded is the finished summary.
It owns the clock and the schedule. The solver (`bores.solvers`) owns the step.

`run` only picks the runner: `_run_case` for one case, `bores.simulation.ensemble` for several.
"""

import logging
import time as clock
import typing

import attrs
import numpy as np

from bores import logs
from bores.blackoil.state import BlackOilModelState, load_model_state
from bores.constants import ConstantsContext
from bores.errors import StopSimulation, ValidationError
from bores.reservoir.workspace import load_reservoir_state
from bores.schedule.base import Firings
from bores.schedule.summary import SummaryReport
from bores.simulation.case.base import SimulationCase
from bores.simulation.control import RunGroup, RunHandle, RunStatus, leave_current, make_current
from bores.simulation.monitoring.displays import Display, build_display_observer
from bores.simulation.monitoring.ensemble import EnsembleObserver
from bores.simulation.monitoring.metrics import Metric, MetricContext, MetricRecorder, count_bytes
from bores.simulation.monitoring.observers import RunObserver, notify
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.convergence import ConvergenceReport
from bores.solvers.ledger import MaterialBalanceLedger, build_ledger, compute_in_place_volumes
from bores.solvers.newton import NewtonFailure, NewtonResult
from bores.solvers.quiescence import compute_quiescent_source
from bores.solvers.step import solve_timestep
from bores.solvers.wells import refresh_well_layout
from bores.solvers.workspace import SolverWorkspace, build_solver_workspace
from bores.timestep.control import Time, Timer
from bores.types import Boolean, FluidPhase, Integer, Number, UnitSystem
from bores.wells.compile import WellKind

__all__ = ["RunSummary", "RunUpdate", "run", "states_of"]

if typing.TYPE_CHECKING:
    from bores.simulation.ensemble import (
        Ensemble,
        EnsembleUpdate,
        MemberObserverFactory,
        MemberSource,
    )

logger = logging.getLogger(__name__)

PRESSURE_UNITS: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "psi",
    UnitSystem.METRIC: "bar",
    UnitSystem.LAB: "atm",
    UnitSystem.SI: "Pa",
}
"""The unit pressures are shown in, by unit system."""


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
    """Why the run ended early: the reason given to `stop`, or the `EndRun` action's. `None` if the
    run reached the end of its timer, even if a stop came during its last step."""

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


YieldStates = bool | typing.Collection[int] | typing.Callable[[StepReport], bool]
"""What `yield_states` takes: a switch, the accepted step numbers wanted, or a predicate."""


class RunUpdate(typing.NamedTuple):
    """What `run` yields when it yields states."""

    state: BlackOilModelState
    """The model state, with the case's precision."""

    summary: RunSummary
    """What the run has done so far. The same object every time, so it is final after the last."""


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
    handle: RunHandle | None = None,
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
    handle: RunHandle | None = None,
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def run(
    case: SimulationCase,
    *,
    yield_states: YieldStates,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    handle: RunHandle | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]: ...


@typing.overload
def run(
    case: "Ensemble | typing.Iterable[MemberSource]",
    *,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[EnsembleObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    member_observers: "MemberObserverFactory | None" = None,
    group: RunGroup | None = None,
) -> "typing.Generator[EnsembleUpdate, None, None]": ...


def run(
    case: "SimulationCase | Ensemble | typing.Iterable[MemberSource]",
    *,
    yield_states: YieldStates = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] | typing.Sequence[EnsembleObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    handle: RunHandle | None = None,
    member_observers: "MemberObserverFactory | None" = None,
    group: RunGroup | None = None,
) -> "typing.Generator[RunUpdate | RunSummary | EnsembleUpdate, None, None]":
    """
    Runs one case, or every member of an ensemble, yielding progress along the way.

    One case runs to the end of its timer. The run's constants (`case.runspec.constants`) are in
    force while it runs, and the arrays of the states it yields have the case's precision
    (`case.output_dtype`). The solve itself is in double precision.

    An ensemble, or several cases or decks, yields an `EnsembleUpdate` when a member starts, moves
    on and ends, and one at the end whose `summary` holds every member's result:

    ```python
    *_, last = bores.run([case, other_case])
    last.summary.as_dataframe()
    ```

    :param case: The case, whose timer is advanced, so it is run once. Or an `Ensemble`, or several
        cases, decks, `DeckMember`s or `Member`s, which become an `Ensemble` with its defaults. An
        ensemble works on copies, so its cases can be run again.
    :param yield_states: `False` (the default) builds no states and yields the `RunSummary` after
        every accepted step. `True` yields a `RunUpdate` of the state and the summary at the
        initial state, at every `output_frequency`-th accepted step, at report times and at the
        end. To choose the states, give the accepted step numbers wanted (`{0, 10, 50}`, with 0
        for the initial state) or a predicate of the accepted step's `StepReport`
        (`lambda report: report.time >= 365`). Those yield a `RunUpdate` only at the steps chosen
        and at the last one, so the final state and summary are never missed. One case only.
    :param newton_options: Overrides `case.runspec.newton_options`, of every member.
    :param observers: Observers of the run (`bores.simulation.monitoring`), told of the start, of
        every accepted and cut step and of the end. One that raises is dropped from the run. For
        an ensemble, `EnsembleObserver`s.
    :param metrics: Metrics (`bores.simulation.monitoring`) evaluated at every accepted step and
        handed to the observers in `StepReport.metrics`. One that raises is recorded as `NaN`.
    :param display: How to show progress: `"panel"` for a live terminal panel, `"bar"` for a
        progress bar, `"log"` for a line per step in the log, or `"none"` (the default). An
        ensemble has one display for all its members.
    :param every: Refreshes the panel or writes a log line every this many accepted steps.
    :param validate: Whether to validate the case (`SimulationCase.validate`) before the run
        starts, logging its time. Turn it off for a case that is already known to be valid.
    :param handle: The run's `RunHandle`, to stop it from another thread or by id. Made if not
        given. A handle serves one run, and its id must differ from every run going. One case only.
    :param member_observers: For an ensemble, a function that is given a member's id and returns
        the `RunObserver`s of its run. They see every step, and live where the member runs.
    :param group: For an ensemble, the `RunGroup` to add a handle to for each member, to stop them
        together or one by one. Its name then takes the place of the ensemble's in the run ids.
    :returns: A generator of `RunUpdate` or of `RunSummary`, by `yield_states`. For an ensemble, of
        `EnsembleUpdate`.
    :raises SimulationError: If a step of the one case cannot be solved at the smallest step the
        timer allows. A member that fails does not raise.
    :raises EnsembleError: If more members failed than `Ensemble.maximum_failures`.
    :raises ValidationError: If `display` is not one of the names above, if `handle` was used
        already, if a run with its id is going, or if an argument is not for this kind of run.
    :raises CaseValidationError: If `validate` is set and the one case is not valid.
    """
    if isinstance(case, SimulationCase):
        if member_observers is not None or group is not None:
            raise ValidationError(
                "`member_observers` and `group` are for an ensemble. For one case, pass "
                "`observers` and `handle`."
            )
        if any(isinstance(observer, EnsembleObserver) for observer in observers):
            raise ValidationError("An `EnsembleObserver` cannot watch the run of one case.")
        return _run_case(
            case,
            yield_states=yield_states,
            newton_options=newton_options,
            observers=typing.cast("typing.Sequence[RunObserver]", observers),
            metrics=metrics,
            display=display,
            every=every,
            validate=validate,
            handle=handle,
        )

    # The ensemble module builds on this one
    from bores.simulation.ensemble import Ensemble, run_ensemble

    if yield_states is not False:
        raise ValidationError(
            "An ensemble yields no states. Pass `member_observers`, or a metric that reads "
            "`context.state()`, to use the states where the member runs."
        )
    if handle is not None:
        raise ValidationError(
            "A `RunHandle` serves one run. Pass `group=RunGroup(...)` to control an ensemble."
        )
    return run_ensemble(
        case if isinstance(case, Ensemble) else Ensemble(case),
        newton_options=newton_options,
        observers=typing.cast("typing.Sequence[EnsembleObserver]", observers),
        member_observers=member_observers,
        metrics=metrics,
        display=display,
        every=every,
        validate=validate,
        group=group,
    )


def _run_case(
    case: SimulationCase,
    *,
    yield_states: YieldStates = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    handle: RunHandle | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]:
    """
    Runs one case. Takes the arguments of `run`, which documents them.

    :returns: A generator of `RunUpdate` or of `RunSummary`, by `yield_states`.
    """
    handle = handle if handle is not None else RunHandle()
    live = list(observers)
    shown = build_display_observer(display, every=every)
    if shown is not None:
        live.insert(0, shown)

    summary = RunSummary()
    handle.start(summary=summary)
    constants = ConstantsContext(case.runspec.constants)
    # What every log record of the run carries, kept up to date by the loop
    fields: dict[str, typing.Any] = {"run_id": handle.id, "step": 0, "elapsed_time_days": 0.0}
    stepper = _run(
        case,
        summary=summary,
        handle=handle,
        log_fields=fields,
        yield_states=yield_states,
        newton_options=newton_options,
        observers=live,
        metrics=tuple(metrics),
        validate=validate,
    )
    failure: BaseException | None = None
    warned = logs.new_warn_once_scope()
    try:
        while True:
            # The constants and log fields are in force only while the run itself computes, never
            # while the consumer holds the generator between items, or another run would see them
            make_current(handle)
            fields_token = logs.set_log_fields(**fields)
            warned_token = logs.enter_warn_once_scope(warned)
            try:
                with constants:
                    item = next(stepper)
            except StopIteration:
                break
            finally:
                logs.leave_warn_once_scope(warned_token)
                logs.reset_log_fields(fields_token)
            yield item
    except BaseException as error:
        failure = error
        raise
    finally:
        stepper.close()
        leave_current(handle)
        timer = case.runspec.timer
        failed = failure is not None and not isinstance(failure, GeneratorExit)
        ended_early = timer is None or not timer.done()
        status = (
            RunStatus.FAILED
            if failed
            else RunStatus.STOPPED
            if ended_early
            else RunStatus.COMPLETED
        )
        handle.finish(status=status, reason=summary.stop_reason)
        if not failed:
            logs.log_event(
                logger,
                logging.INFO,
                "run_end",
                "Run ended: %d steps, %d cut, %d Newton iterations, %s.",
                summary.steps,
                summary.rejections,
                summary.newton_iterations,
                logs.format_duration(summary.wall_time),
                run_id=handle.id,
                steps=summary.steps,
                cuts=summary.rejections,
                newton_iterations=summary.newton_iterations,
                wall_time=summary.wall_time,
            )
        else:
            logs.log_event(
                logger,
                logging.ERROR,
                "run_end",
                "Run failed after %d steps: %r",
                summary.steps,
                failure,
                run_id=handle.id,
                steps=summary.steps,
                cuts=summary.rejections,
                newton_iterations=summary.newton_iterations,
            )
        notify(live, "on_run_end", summary, failure)


def _run(
    case: SimulationCase,
    *,
    summary: RunSummary,
    handle: RunHandle,
    log_fields: dict[str, typing.Any],
    yield_states: YieldStates,
    newton_options: NewtonOptions | None,
    observers: list[RunObserver],
    metrics: tuple[Metric, ...] = (),
    validate: Boolean = True,
) -> typing.Generator[RunUpdate | RunSummary, None, None]:
    """
    Main simulation run loop. `_run_case` drives it one item at a time and holds the constants and the
    log fields (`log_fields`, updated here) only while it computes.
    """
    runspec = case.runspec
    timer = runspec.timer
    assert timer is not None
    base_options = newton_options or runspec.newton_options
    options = base_options
    if validate:
        # Raises `CaseValidationError` listing every error; warnings are logged
        with logs.timed(logger, "Validating the case", level=logging.INFO):
            case.validate()

    case.sync_timer()
    wells = case.model.wells
    if wells is not None:
        # Schedule actions and economic limits write the compiled wells in place. The run works on
        # its own copy of those arrays, so the case (and every copy made from it) is left as it was
        # and a second run starts from the same controls. Geometry stays shared.
        case = attrs.evolve(case, model=case.model._replace(wells=wells.copy_mutable()))

    # The solve is in double precision whatever the case's precision: the workspace is built from
    # the case's arrays once, upcast, and nothing is rounded back between steps.
    with logs.timed(logger, "Building the simulation and solver workspaces", level=logging.INFO):
        simulation_workspace = case.build_workspace()
        workspace = build_solver_workspace(case=case, simulation_workspace=simulation_workspace)

    # The timer counts in the unit system's time unit (days for FIELD and METRIC)
    days_per_unit = 1.0 / Time(days=1, unit_system=case.model.unit_system)
    summary.report = case.summary
    firings = Firings()
    compute_quiescent_source(workspace=workspace)
    initial_volumes = compute_in_place_volumes(workspace=workspace)
    started = clock.perf_counter()
    previous_time: Number | None = None
    previous_time_step: Integer | None = None
    end_reason: str | None = None
    yielded_step = -1

    def build_state(at: Number) -> BlackOilModelState:
        simulation = workspace.inputs
        source = case.source_model
        if source is not None:
            # Carries the wells' states too
            return load_model_state(
                source,
                case.model,
                simulation_workspace,
                temperature=simulation.temperature,
                time=at,
                dtype=case.output_dtype,
            )
        reservoir = case.model.reservoir
        return BlackOilModelState(
            reservoir=load_reservoir_state(
                simulation.reservoir,
                temperature=simulation.temperature,
                pore_volumes=reservoir.compute_pore_volumes(simulation.reservoir.pressure),
                pvt=case.model.fluid.pvt,
                pvt_region_index=reservoir.regions.pvt_region
                if reservoir.regions is not None
                else None,
                unit_system=case.model.unit_system,
                hysteresis=simulation.hysteresis,
                dtype=case.output_dtype,
            ),
            wells=None,
            time=at,
        )

    def advance_schedule(at: Number) -> Boolean:
        nonlocal previous_time, previous_time_step, end_reason
        applied_before = firings.applied
        try:
            case.schedule.advance(
                case.model,
                time=at,
                previous_time=previous_time,
                unit_system=case.model.unit_system,
                time_step=timer.step,
                previous_time_step=previous_time_step,
                step_size=timer.step_size,
                start_date=runspec.start_date,
                extra={
                    "timer": timer,
                    "summary_report": case.summary,
                    "workspace": simulation_workspace,
                    "runspec": runspec,
                },
                firings=firings,
            )
        except StopSimulation as ending:
            end_reason = str(ending) or None
            return True

        first_advance = previous_time is None
        previous_time = at
        previous_time_step = timer.step
        edited = firings.applied != applied_before
        if edited:
            # An item may have edited what the cached properties were evaluated from
            workspace.state.evaluated[0] = False
        if edited or first_advance:
            # Only an item that edits the model can open or shut a completion
            refresh_well_layout(
                workspace=workspace,
                cell_center_depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
            )
        return False

    recorder = MetricRecorder(metrics)
    run_info = RunInfo(
        simulation_time=timer.simulation_time * days_per_unit,
        n_cells=case.model.reservoir.n_cells,
        n_active_cells=workspace.topology.active.row_to_cell.shape[0],
        components=tuple(phase.name.lower() for phase in workspace.phase_system.components),
        precision=np.dtype(case.output_dtype).name,
        newton_tolerance=base_options.newton_tolerance,
        workspace_bytes=count_bytes(workspace),
        metrics=metrics,
        title=case.title,
        unit_system=case.model.unit_system.value,
        pressure_unit=PRESSURE_UNITS.get(case.model.unit_system, ""),
        n_wells=0 if workspace.wells is None else len(workspace.wells.compiled.names),
        run_id=handle.id,
    )
    notify(observers, "on_run_start", run_info)
    logs.log_event(
        logger,
        logging.INFO,
        "run_started",
        "Run started: %g days over %d cells (%d active), %d wells, %s units, tolerance %.1e, "
        "states in %s.",
        run_info.simulation_time,
        run_info.n_cells,
        run_info.n_active_cells,
        run_info.n_wells,
        run_info.unit_system,
        run_info.newton_tolerance,
        np.dtype(case.output_dtype).name,
        simulation_time_days=run_info.simulation_time,
        n_cells=run_info.n_cells,
        n_active_cells=run_info.n_active_cells,
        n_wells=run_info.n_wells,
        unit_system=run_info.unit_system,
        workspace_bytes=run_info.workspace_bytes,
        output_dtype=np.dtype(case.output_dtype).name,
    )

    if yield_states is False:
        yield summary
    elif yield_states is True or (
        not callable(yield_states) and 0 in yield_states  # type: ignore[operator]
    ):
        yielded_step = 0
        yield RunUpdate(state=build_state(0.0), summary=summary)

    stopped = advance_schedule(0.0)
    scheduled_stop = stopped
    interrupted = False
    while not stopped and not handle.stop_requested and not timer.done():
        step_size = timer.propose_step_size()
        log_fields.update(
            step=summary.steps + 1, elapsed_time_days=timer.elapsed_time * days_per_unit
        )
        logs.set_log_fields(**log_fields)
        step_started = clock.perf_counter()
        cuts = 0
        while True:
            limit = runspec.step_limit_options.maximum_pressure_change
            saturation_limit = runspec.step_limit_options.maximum_saturation_change
            # The timer's relative balance limits can be retuned by the schedule, so they are read
            # for every step
            options = with_timer_balance_limits(options=base_options, timer=timer)
            result = solve_timestep(
                workspace=workspace,
                time_step_size=step_size,
                time=timer.elapsed_time + step_size,
                newton_options=options,
                maximum_pressure_change=limit,
                maximum_saturation_change=saturation_limit,
            )
            if result.converged:
                break

            summary.rejections += 1
            cuts += 1
            reason = result.reason.name if result.reason is not None else "STEP_LIMIT"
            logs.log_event(
                logger,
                logging.INFO,
                "step_rejected",
                "Step of %g days rejected (%s) after %d Newton iterations; cutting it.",
                step_size * days_per_unit,
                reason,
                result.iterations,
                step_size_days=step_size * days_per_unit,
                reason=reason,
                newton_iterations=result.iterations,
            )
            failed_size = step_size
            # The saturation change is only exact for a converged iterate, which is what a refused
            # step is
            refused = result.reason is NewtonFailure.STEP_LIMIT
            # The retry is cut by at least `backoff_factor`, whatever milder cut the timer suggests
            step_size = min(
                timer.reject_step(
                    step_size,
                    newton_iterations=result.iterations,
                    maximum_pressure_change=result.maximum_pressure_change,
                    maximum_allowed_pressure_change=limit,
                    maximum_saturation_change=result.maximum_saturation_change
                    if refused
                    else None,
                    maximum_allowed_saturation_change=saturation_limit if refused else None,
                    aggressive=result.reason is NewtonFailure.NOT_FINITE,
                ),
                step_size * timer.backoff_factor,
            )
            if observers:
                notify(
                    observers,
                    "on_step_rejected",
                    RejectionReport(
                        step=summary.steps + 1,
                        time=timer.elapsed_time * days_per_unit,
                        step_size=failed_size * days_per_unit,
                        next_step_size=step_size * days_per_unit,
                        reason=reason,
                        newton_iterations=result.iterations,
                        cnv=tuple(result.report.cnv.tolist()) if result.report else (),
                        worst_cell=(
                            get_worst_cell_of(workspace=workspace, report=result.report)
                            if result.report
                            else None
                        ),
                    ),
                )
            if handle.stop_requested:
                # The solver restored the state, so the run is as after the last accepted step
                interrupted = True
                break

        if interrupted:
            break
        timer.accept_step(
            step_size,
            newton_iterations=result.iterations,
            maximum_pressure_change=result.maximum_pressure_change,
            maximum_allowed_pressure_change=limit,
            maximum_saturation_change=result.maximum_saturation_change,
            maximum_allowed_saturation_change=saturation_limit,
            **get_relative_balances(result=result, workspace=workspace),
        )
        summary.steps += 1
        summary.newton_iterations += result.iterations
        logs.log_event(
            logger,
            logging.DEBUG,
            "step_accepted",
            "Step accepted: %g days, %d Newton iterations, %d cuts, largest pressure change %.1f.",
            step_size * days_per_unit,
            result.iterations,
            cuts,
            result.maximum_pressure_change,
            step_size_days=step_size * days_per_unit,
            newton_iterations=result.iterations,
            cuts=cuts,
            maximum_pressure_change=result.maximum_pressure_change,
        )
        assert result.report is not None, "A converged step should not have a report"
        balance = result.report.mass_balance
        summary.cumulative_mass_balance_error = tuple(
            float(error + step_error)
            for error, step_error in zip(
                summary.cumulative_mass_balance_error or (0.0,) * len(balance),
                balance.tolist(),
                strict=True,
            )
        )
        summary.maximum_mass_balance_error = max(summary.maximum_mass_balance_error, balance.max())
        summary.time = timer.elapsed_time
        step_report: StepReport | None = None
        if observers or metrics or callable(yield_states):
            step_report = attach_metrics(
                build_step_report(
                    workspace=workspace,
                    result=result,
                    step=summary.steps,
                    time=timer.elapsed_time,
                    step_size=step_size,
                    cuts=cuts,
                    wall_time=clock.perf_counter() - step_started,
                    days_per_unit=days_per_unit,
                ),
                recorder=recorder,
                info=run_info,
                build_state=lambda at=timer.elapsed_time: build_state(at),
            )
            notify(observers, "on_step_accepted", step_report)

        stopped = advance_schedule(timer.elapsed_time)
        scheduled_stop = stopped
        stopped = stopped or handle.stop_requested
        summary.stopped_by_schedule = scheduled_stop
        summary.wall_time = clock.perf_counter() - started
        if yield_states is False:
            yield summary
            continue

        if yield_states is True:
            output = runspec.output_options
            at_report_time = output.output_at_report_times and (
                case.time_targets.snap(timer.elapsed_time, tolerance=timer.time_tolerance)
                is not None
            )
            wanted = at_report_time or summary.steps % output.output_frequency == 0
        elif callable(yield_states):
            assert step_report is not None, "A predicate requires a step report to be called"
            wanted = bool(yield_states(step_report))
        else:
            wanted = summary.steps in yield_states

        if timer.done() or stopped or wanted:
            yielded_step = summary.steps
            yield RunUpdate(state=build_state(timer.elapsed_time), summary=summary)

    summary.stopped_by_schedule = scheduled_stop
    if not timer.done():
        # Only a run that ended early has a reason. A stop during the last step changes nothing
        summary.stop_reason = handle.reason if handle.stop_requested else end_reason

    summary.ledger = build_ledger(workspace=workspace, initial=initial_volumes)
    summary.wall_time = clock.perf_counter() - started
    if yield_states is not False and yielded_step != summary.steps:
        # A stop can come between the checks that decide the last yield, so the final state is
        # yielded here if it has not gone out
        yield RunUpdate(state=build_state(timer.elapsed_time), summary=summary)


def get_worst_cell_of(*, workspace: SolverWorkspace, report: ConvergenceReport) -> Integer | None:
    """The grid cell with the largest convergence error of `report`, `None` if undefined."""
    component = int(np.argmax(report.cnv))
    row = int(report.worst_row[component])
    if row < 0:
        return None
    return int(workspace.topology.active.row_to_cell[row])


def attach_metrics(
    report: StepReport,
    *,
    recorder: MetricRecorder,
    info: RunInfo,
    build_state: typing.Callable[[], typing.Any],
) -> StepReport:
    """
    Update the report with the metrics due at its step.

    :param report: The accepted step.
    :param recorder: Evaluates the run's metrics.
    :param info: What the run is about.
    :param build_state: Builds the state at the end of the step, for a metric that needs it.
    :returns: `report` itself if no metric is due.
    """
    values = recorder.evaluate(MetricContext(report=report, info=info, state=build_state))
    return attrs.evolve(report, metrics=values) if values else report


def build_step_report(
    *,
    workspace: SolverWorkspace,
    result: NewtonResult,
    step: Integer,
    time: Number,
    step_size: Number,
    cuts: Integer,
    wall_time: Number,
    days_per_unit: Number,
) -> StepReport:
    """
    What the observers are told about an accepted step.

    :param days_per_unit: Days in one unit of the model's time, which `time` and `step_size` are in.
    """
    assert result.report is not None, "An accepted step has its report"
    pressure = workspace.state.x[:, 0]
    wells: tuple[WellReport, ...] = ()
    terms = workspace.wells
    if terms is not None:
        wells_workspace = terms.workspace
        wells = tuple(
            WellReport(
                name=str(name),
                bottom_hole_pressure=float(wells_workspace.bhps[row]),
                oil_rate=float(wells_workspace.surface_oil_rates[row]),
                water_rate=float(wells_workspace.surface_water_rates[row]),
                gas_rate=float(wells_workspace.surface_gas_rates[row]),
                cumulative_oil=float(wells_workspace.cumulative_oil_volumes[row]),
                cumulative_water=float(wells_workspace.cumulative_water_volumes[row]),
                cumulative_gas=float(wells_workspace.cumulative_gas_volumes[row]),
                is_injector=bool(terms.compiled.well_kinds[row] == WellKind.INJECTOR),
            )
            for row, name in enumerate(terms.compiled.names)
        )
    return StepReport(
        step=step,
        time=time * days_per_unit,
        step_size=step_size * days_per_unit,
        cuts=cuts,
        newton_iterations=result.iterations,
        switches=result.switches,
        maximum_pressure_change=result.maximum_pressure_change,
        maximum_saturation_change=result.maximum_saturation_change,
        cnv=tuple(result.report.cnv.tolist()),
        mass_balance=tuple(result.report.mass_balance.tolist()),
        worst_cell=get_worst_cell_of(workspace=workspace, report=result.report),
        average_pressure=float(pressure.mean()),
        minimum_pressure=float(pressure.min()),
        maximum_pressure=float(pressure.max()),
        wall_time=wall_time,
        wells=wells,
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


def with_timer_balance_limits(*, options: NewtonOptions, timer: Timer) -> NewtonOptions:
    """
    Tightens Newton's balance tolerance to the timer's relative balance limits.

    Newton does not accept a step above its balance tolerance, so a step the timer would refuse
    for its balance never gets as far as the timer. The tolerance is therefore the smallest of
    Newton's own and every relative limit the timer has.

    :param options: The Newton options of the run.
    :param timer: The run's timer.
    :returns: `options`, or a copy with the tighter `mass_balance_tolerance`.
    """
    limits = [
        limit
        for limit in (
            timer.maximum_total_relative_mbe,
            timer.maximum_relative_oil_mbe,
            timer.maximum_relative_water_mbe,
            timer.maximum_relative_gas_mbe,
        )
        if limit is not None and limit > 0.0
    ]
    current = options.mass_balance_tolerance or options.newton_tolerance
    if not limits or min(limits) >= current:
        return options
    return options.update(mass_balance_tolerance=min(limits))


def get_relative_balances(
    *, result: NewtonResult, workspace: SolverWorkspace
) -> dict[str, Number]:
    """
    The relative mass balance of the step as the timer takes it.

    :param result: The converged step's result.
    :param workspace: The solver workspace, for which components the system has.
    :returns: `total_relative_mbe` (the norm Newton judges) and the relative balance of each
        component the system has, as keyword arguments of `Timer.accept_step`. Empty without a
        report.
    """
    if result.report is None:
        return {}
    balance = result.report.mass_balance
    balances: dict[str, Number] = {"total_relative_mbe": balance.max()}
    components = workspace.phase_system.components
    for phase, name in (
        (FluidPhase.OIL, "relative_oil_mbe"),
        (FluidPhase.WATER, "relative_water_mbe"),
        (FluidPhase.GAS, "relative_gas_mbe"),
    ):
        if phase in components:
            balances[name] = balance[components.index(phase)]
    return balances
