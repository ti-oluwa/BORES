"""
Running one case: `run_case`, and the loop it drives.

By default, the generator builds no states and yields the `RunSummary` alone after every accepted
step, which is all a caller needs who only wants the summary report. With `yield_states=True` it
yields a `RunUpdate`, the model state with the `RunSummary` so far, first for the initial state,
then after every `output_frequency` accepted steps and after the last one.

With `yield_steps=True` as well, the generator also yields the `RunSummary` after each accepted step
that has no state to yield, so a caller that has to act after every step, as an ensemble member does,
gets control back at each of them.

The summary is one live object, so the last item yielded is the finished summary.
The loop owns the clock and the schedule. The solver (`bores.solvers`) owns the step.
"""

import copy
import logging
import os
import time as clock
import typing
import warnings

import attrs
import numpy as np

from bores import logs
from bores.blackoil.state import BlackOilModelState
from bores.constants import ConstantsContext
from bores.errors import (
    CaseValidationError,
    SimulationCaseError,
    StopSimulation,
    TimingError,
    ValidationError,
)
from bores.outputs.reports.observer import ReportObserver
from bores.outputs.reports.tables import get_control_label, is_well_open
from bores.outputs.restart import RestartPoint
from bores.outputs.run import (
    OutputRequest,
    ResumePoint,
    RunOutputs,
    collect_summary_quantities,
    merge_report_times,
    resolve_output_plan,
)
from bores.profiling import (
    CONTROL,
    LINEAR_ITERATIONS,
    LINEARIZATIONS,
    NANOSECONDS,
    NUMBER_OF_SOLVER_PHASES,
    OUTPUT,
    SCHEDULE,
    RunProfile,
    new_profile,
)
from bores.reservoir.schedule import SetCellSources, SetRegionMultipliers
from bores.schedule.base import Firings, ScheduleContext
from bores.schedule.changes import is_logging_changes, log_change
from bores.schedule.events import TimeEvent
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.changes import (
    log_connection_changes,
    log_limit_changes,
    read_connection_statuses,
    read_open_statuses,
)
from bores.simulation.case.checkpoint import (
    RunCheckpoint,
    apply_workspace_arrays,
    collect_workspace_arrays,
)
from bores.simulation.case.disable import describe_disabled, strip_disabled
from bores.simulation.case.hints import make_hints
from bores.simulation.case.memory import start_memory_guard
from bores.simulation.case.restart import (
    RestartGatherer,
    replay_schedule,
    restore_run_state,
    start_from_restart,
)
from bores.simulation.case.results import RunSummary, RunUpdate, YieldStates
from bores.simulation.case.states import ModelStateBuilder
from bores.simulation.control import RunHandle, RunStatus, leave_current, make_current
from bores.simulation.monitoring.displays import Display, build_display_observer
from bores.simulation.monitoring.metrics import Metric, MetricContext, MetricRecorder, count_bytes
from bores.simulation.monitoring.observers import RunObserver, check_run_observers, notify
from bores.simulation.monitoring.reports import (
    RejectionReport,
    RunInfo,
    StepProfile,
    StepReport,
    WellReport,
)
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.simulation.runspec.schedule import (
    SOLVER_CHANGES_KEY,
    RetuneSolver,
    apply_solver_changes,
    apply_well_solve_changes,
)
from bores.solvers.assembly.conditions import CellConditionsReader
from bores.solvers.assembly.wells import get_connection_surface_rates, refresh_well_layout
from bores.solvers.newton.convergence import ConvergenceReport
from bores.solvers.newton.ledger import build_ledger, compute_in_place_volumes
from bores.solvers.newton.newton import NewtonFailure, NewtonResult
from bores.solvers.newton.quiescence import compute_quiescent_source
from bores.solvers.newton.step import solve_timestep
from bores.solvers.unknowns.ratio_limits import limits_active, start_step_ceilings
from bores.solvers.workspace import SolverWorkspace, build_solver_workspace
from bores.timestep.control import Time, Timer
from bores.types import (
    Boolean,
    FluidPhase,
    Integer,
    Number,
    PathOrStr,
    UnitSystem,
)
from bores.utils import format_duration
from bores.validation import ValidationReport
from bores.wells.productivity import CELL_CONDITIONS_KEY
from bores.wells.runtime.compile import WellKind

__all__ = ["run_case"]

logger = logging.getLogger(__name__)

BLAS_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
"""The environment variables that set how many threads the BLAS and OpenMP libraries use, in the
order they are read."""


def describe_threads() -> str:
    """
    Says how many threads and processes the run works with.

    :returns: One line, such as `"Threads: numba 8 (tbb), blas 1; processes: 1"`. The threading
        layer is `unknown` until a parallel kernel has been compiled, and the BLAS count is `default`
        where none of `BLAS_THREAD_VARIABLES` is set.
    """
    import numba

    try:
        layer = numba.threading_layer()
    except ValueError:
        layer = "unknown"

    blas = next((os.environ[name] for name in BLAS_THREAD_VARIABLES if name in os.environ), None)
    return (
        f"Threads: numba {numba.get_num_threads()} ({layer}), blas {blas or 'default'}; "
        "processes: 1"
    )


PRESSURE_UNITS: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "psi",
    UnitSystem.METRIC: "bar",
    UnitSystem.LAB: "atm",
    UnitSystem.SI: "Pa",
}
"""The unit pressures are shown in, by unit system."""


def read_nothing() -> Integer:
    """The reading of a run that is not profiled: no clock is read."""
    return 0


MAXIMUM_STALLED_CUTS = 2
"""The cuts in a row that may leave a step's pressure change where it was before its limit is lifted."""

STALLED_CHANGE_FRACTION = 0.9
"""A cut step whose pressure change is this fraction of the one before it did not bring it down."""

CLOSED_REASON = "The run was closed."
"""Why a run ended early whose generator was closed before the end."""


@typing.overload
def run_case(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[False] = False,
    yield_steps: Boolean = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunSummary, None, None]: ...
@typing.overload
def run_case(
    case: SimulationCase,
    *,
    yield_states: typing.Literal[True],
    yield_steps: typing.Literal[False] = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def run_case(
    case: SimulationCase,
    *,
    yield_states: typing.Collection[int] | typing.Callable[[StepReport], Boolean],
    yield_steps: typing.Literal[False] = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate, None, None]: ...
@typing.overload
def run_case(
    case: SimulationCase,
    *,
    yield_states: YieldStates,
    yield_steps: typing.Literal[True],
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]: ...
@typing.overload
def run_case(
    case: SimulationCase,
    *,
    yield_states: Boolean,
    yield_steps: Boolean = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]: ...


def run_case(
    case: SimulationCase,
    *,
    yield_states: YieldStates = False,
    yield_steps: Boolean = False,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[RunObserver] = (),
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    handle: RunHandle | None = None,
    restart: RunCheckpoint | RestartPoint | PathOrStr | None = None,
    outputs: OutputRequest = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]:
    """
    Runs one case to the end of its timer with the fully implicit solver, yielding progress.

    The run's constants (`case.runspec.constants`) are in force while it computes, and only then.
    The solve is in double precision, and the states have the case's precision
    (`case.output_precision`). The run ends early when its handle is stopped or an `EndRun` action of
    the schedule applies, which is not an error: `RunSummary.stop_reason` says why.

    :param case: The case. Its summary report is filled, so it is run once. `case.update(...)`, with
        any change, gives a copy to run again. Its timer and wells are left as they are: the run
        works on its own.
    :param yield_states: Whether, and when, to build model states. `False` (the default) builds
        none and yields the `RunSummary` after every accepted step. `True` yields a `RunUpdate`
        (state and summary) for the initial state, at every `output_frequency`-th accepted step, at
        the report times and at the end. A collection of accepted step numbers, such as `{0, 10,
        50}` with 0 for the initial state, or a predicate of the accepted step's `StepReport`, such
        as `lambda report: report.time >= 365` (days), yields a `RunUpdate` at the steps chosen and
        at the last one; `output_frequency` and the report times do not apply to them.
    :param yield_steps: Whether to yield the `RunSummary` as well for the start of the run and each
        accepted step that has no state to yield, so that the caller gets control back at every
        step. Without effect when `yield_states` is `False`, which yields the summary at every step.
        `False` by default.
    :param newton_options: Newton options that take the place of `case.runspec.newton_options` for
        this run. `None` (the default) uses the case's.
    :param observers: `RunObserver`s told of the start of the run, of every accepted and every cut
        step and of the end. One that raises is logged and dropped, and the run goes on. None by
        default.
    :param metrics: `Metric`s evaluated at accepted steps, each as often as its `every` says, and
        handed to the observers in `StepReport.metrics`. One that raises is recorded as `NaN`. None
        by default.
    :param display: How to show progress: `"panel"` for a live terminal panel, `"bar"` for a
        progress bar, `"log"` for a line per step in the log, or `"none"` (the default).
    :param every: Accepted steps between two refreshes of the panel or two lines of the log, 1 by
        default. The bar ignores it.
    :param validate: Whether to check the case with `SimulationCase.validate` before it runs.
        `True` by default. Turn it off for a case that is already known to be valid.
    :param profile: Whether the run times its phases and counts its work (`RunSummary.profile`,
        `StepReport.profile`, the profile logged at the end). `None` (the default) takes
        `output_options.profile` of the run spec, which `BORES_PROFILE` sets (on without it).
    :param handle: The `RunHandle` of the run, to stop it from another thread or by its id. It
        serves one run, and its id must differ from that of every run going. `None` (the default)
        makes one.
    :param restart: Where to start from in place of the beginning. A checkpoint of an earlier run
        of this case (`summary.capture_checkpoint()`) continues it: the run goes on from its time,
        step count and timer, with the schedule not replayed and the initial state not yielded
        again, and gives the results the uninterrupted run would have given. A restart file, given
        by its path (for its last report step) or a `RestartPoint(path, step)`, starts the run at
        the date of the step with the file's state (`load_case` says what has to match): the
        schedule is applied up to that date without time steps and the run writes its own files. A
        restart file does not hold all that a checkpoint does, so this run is close to the
        uninterrupted one and not the same.
    :param outputs: What to write while the run goes. `None` or `False` writes nothing and costs
        the run nothing. `True` writes the files the case asks for (for a deck, what `RPTRST`,
        `INIT`, `FMTOUT`, `MULTOUT` and the rest say) under `BORES_OUTPUT_DIR`, or `outputs` in
        the working directory, in a directory named after the case. A path writes those files in
        it. An `OutputPlan` is taken as it is. Files that are there are refused unless the plan
        sets `overwrite`. The summary has one row for the start and for every accepted step, with
        the vectors the case's schedule records, and the restart file the unit labels the files
        use. A write that fails does not stop the run: it is listed in
        `RunSummary.output_errors`, and the step it failed at is left out of the file. The files
        are closed when the run ends, however it ends, so a run that is cut short leaves files
        that read. With `restart`, the files that are there are cut back to the checkpoint's time
        and appended to, so that the files of a run that was stopped and continued equal those of
        a whole run. A run from a restart file does the same with the summary, restart, RFT and
        report files of its name, and refuses those that do not match it: other vectors, start
        date, grid, units or phases, or a summary that does not reach the date it starts from.
        With `overwrite`, it replaces them.
    :param memory_limit: The most resident memory in bytes the process may hold, on top of what
        `RunSpec.memory_options` says, such as the share of a member of an ensemble. `None` for
        no such limit.
    :returns: A generator that runs the case as it is iterated over. What it yields follows from
        `yield_states`: `RunSummary` for `False`, `RunUpdate` for `True`, `RunUpdate` for a
        collection or a predicate, and one or the other for a `bool` known only at run time. The
        summary is one object, updated in place, so it is final after the last item.
    :raises SimulationCaseError: If the run fails, such as when a step cannot be solved at the
        smallest step the timer allows or a schedule action raises. Its `summary` is what the run
        did until then, and its `__cause__` the error that broke it. Observers get that error.
    :raises CaseValidationError: If `validate` is set and the case is not valid, if it has no timer,
        or if it was run before.
    :raises ValidationError: If an observer has none of the hooks of a `RunObserver`, `display` is
        not one of the names above, two metrics share a name, `handle` was used already, a run
        with its id is going, or the summary files `outputs` continues from `restart` hold other
        vectors than the run records or end before the checkpoint.
    :raises FileExistsError: If `outputs` would write a file that is there, does not allow
        replacing it, and the run does not continue from `restart`.
    :raises FileLockError: If another run is writing files of the same name in the same
        directory.
    """
    if isinstance(yield_states, np.bool_):
        # The run tells a switch from the other choices by identity
        yield_states = bool(yield_states)

    if case.runspec.timer is None:
        raise CaseValidationError(
            "The case has no timer, so there is no time to run to. Give its run spec one: "
            "`case.update(runspec=lambda runspec: runspec.update(timer=...))`."
        )
    if case.has_run:
        raise CaseValidationError(
            "The case was run before, and its summary holds that run. Run a copy of it, which "
            "starts from the beginning: `case.update(summary=bores.SummaryReport())`, or `case.update` "
            "with any other change."
        )

    check_run_observers(observers)
    # Refuses repeated names, which is a wrong argument and not a failed run
    MetricRecorder(metrics)
    handle = handle if handle is not None else RunHandle()
    all_observers = list(observers)

    display_observer = build_display_observer(display, every=every)
    if display_observer is not None:
        all_observers.insert(0, display_observer)

    if restart is not None and not isinstance(restart, RunCheckpoint):
        given = case
        case = start_from_restart(case, restart)
        # The summary is shared, and this run fills it
        object.__setattr__(given, "_has_run", True)
        restart = None

    # The schedule can change its settings on the way, which are for this run only
    # Checked above. A case started from a restart file keeps the run spec, and so the timer
    case_timer = typing.cast("Timer", case.runspec.timer)
    timer = (
        attrs.evolve(case_timer)
        if restart is None
        else Timer.load_state(restart.timer, time_targets=case_timer.time_targets)
    )
    if restart is None and case.restart is not None:
        timer.elapsed_time = case.restart.time

    summary = RunSummary()
    # The files are claimed last, after everything that can refuse the run, so a refused run
    # leaves no claim behind
    plan = resolve_output_plan(outputs, options=case.runspec.output_options, title=case.title)
    # A run from a restart file adds to files of its name, unless they are to be replaced
    resume = restart is not None or (case.restart is not None and not (plan and plan.overwrite))
    run_outputs = RunOutputs(plan=plan, resume=resume) if plan is not None else None
    try:
        if run_outputs is not None:
            summary.output_errors = run_outputs.errors
            if run_outputs.plan.reports:
                all_observers.append(ReportObserver(outputs=run_outputs))

        handle.start(summary=summary)
    except BaseException:
        if run_outputs is not None:
            run_outputs.finish(step=0, time=0.0)
            run_outputs.release()
        raise

    constants = ConstantsContext(case.runspec.constants)
    # What every log record of the run carries, kept up to date by the loop
    fields: dict[str, typing.Any] = {"run_id": handle.id, "step": 0, "elapsed_time_days": 0.0}
    stepper = _run(
        case,
        timer=timer,
        summary=summary,
        handle=handle,
        log_fields=fields,
        yield_states=yield_states,
        yield_steps=yield_steps,
        newton_options=newton_options,
        observers=all_observers,
        metrics=tuple(metrics),
        validate=validate,
        profile=profile,
        restart=restart,
        outputs=run_outputs,
        memory_limit=memory_limit,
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
            except (SimulationCaseError, StopSimulation):
                raise
            except Exception as error:
                failure = error
                detail = f": {error}" if str(error) else ""
                raise SimulationCaseError(
                    f"The run failed after {summary.steps} steps with "
                    f"{type(error).__name__}{detail}",
                    summary=summary,
                ) from error
            finally:
                logs.leave_warn_once_scope(warned_token)
                logs.reset_log_fields(fields_token)

            # The consumer gets the only reference, so a state it lets go of is freed while the
            # next step is solved and not after it
            handed = [item]
            del item
            yield handed.pop()
    except BaseException as error:
        # The log and the observers name what broke the run, not the error it is wrapped in
        failure = failure or error
        raise
    finally:
        stepper.close()
        if run_outputs is not None:
            run_outputs.finish(step=summary.steps, time=summary.time)

        leave_current(handle)
        failed = failure is not None and not isinstance(failure, GeneratorExit)
        ended_early = not timer.done()
        status = (
            RunStatus.FAILED
            if failed
            else RunStatus.STOPPED
            if ended_early
            else RunStatus.COMPLETED
        )
        if isinstance(failure, GeneratorExit) and ended_early and summary.stop_reason is None:
            summary.stop_reason = handle.reason or CLOSED_REASON

        handle.finish(status=status, reason=summary.stop_reason)
        if case.runspec.output_options.hints:
            add_hints(
                summary=summary,
                options=newton_options or case.runspec.newton_options,
                run_id=handle.id,
            )

        if not failed:
            logs.log_event(
                logger,
                logging.INFO,
                "run_end",
                "Run ended: %d steps, %d cut, %d Newton iterations, %s.",
                summary.steps,
                summary.rejections,
                summary.newton_iterations,
                format_duration(summary.wall_time),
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

        if summary.profile is not None and summary.steps:
            logs.log_event(
                logger,
                logging.INFO,
                "run_profile",
                "Run profile:\n%s",
                summary.describe_profile(),
                run_id=handle.id,
                **summary.profile_totals(),
            )

        notify(all_observers, "on_run_end", summary, failure if failed else None)
        if run_outputs is not None:
            # Held until the reports have written the end of the run
            run_outputs.release()


def log_lifted_limit(*, step_size: Number, change: Number) -> None:
    """
    Warns that a step is taken over its pressure change limit, as no smaller step meets it.

    :param step_size: The size of the step, in days.
    :param change: The largest pressure change it made.
    """
    logger.warning(
        "A step of %g days changes a cell's pressure by %g, over the limit of "
        "`maximum_pressure_change`, and a smaller step does not change it less. It is solved "
        "without the limit.",
        step_size,
        change,
    )


def add_hints(*, summary: RunSummary, options: NewtonOptions, run_id: str) -> None:
    """
    Puts the setup hints of a run on its summary and logs them. It never raises, as a hint is not
    worth a run.

    :param summary: The summary of the run that ended.
    :param options: The Newton options the run started with.
    :param run_id: The id of the run, for the log.
    """
    try:
        summary.hints = make_hints(
            options=options,
            active_cells=summary.active_cells,
            steps=summary.steps,
            rejections=summary.rejections,
            profile=summary.profile,
        )
        for hint in summary.hints:
            logs.log_event(
                logger,
                logging.INFO,
                "run_hint",
                "Hint %s: %s",
                hint.code,
                hint.message,
                run_id=run_id,
                hint=hint.code,
                setting=hint.setting,
            )
    except Exception:
        logger.debug("The setup hints of the run could not be drawn", exc_info=True)


def _run(
    case: SimulationCase,
    *,
    timer: Timer,
    summary: RunSummary,
    handle: RunHandle,
    log_fields: dict[str, typing.Any],
    yield_states: YieldStates,
    yield_steps: Boolean,
    newton_options: NewtonOptions | None,
    observers: list[RunObserver],
    metrics: tuple[Metric, ...] = (),
    validate: Boolean = True,
    profile: Boolean | None = None,
    restart: RunCheckpoint | None = None,
    outputs: RunOutputs | None = None,
    memory_limit: Integer | None = None,
) -> typing.Generator[RunUpdate | RunSummary, None, None]:
    """
    Main simulation run loop. `run_case` drives it one item at a time and holds the constants and
    the log fields only while it computes.

    :param case: The case to run.
    :param timer: The run's own copy of the case's timer.
    :param summary: The live summary of the run, updated in place.
    :param handle: The handle of the run, asked for a stop between steps.
    :param log_fields: The fields every log record of the run carries, updated here at each step.
    :param yield_states: `False` to yield the summary at every accepted step, `True` to yield
        states at the output steps, or the step numbers or the predicate that choose them.
    :param yield_steps: Whether to yield the summary where there is no state to yield.
    :param newton_options: Newton options that take the place of the case's, `None` for the case's.
    :param observers: The live observers. One that raises is taken out.
    :param metrics: Metrics to evaluate at accepted steps.
    :param validate: Whether to validate the case first.
    :param profile: Whether to profile the run, `None` for what the run spec says.
    :param restart: The checkpoint to continue from, or `None` to start at the beginning.
    :param outputs: The files to write to after each accepted step, `None` for none. The
        caller closes them.
    :param memory_limit: A limit on the memory of the process from outside the run spec.
    :returns: A generator of `RunSummary` if `yield_states` is `False`, else of `RunUpdate`.
    :raises CaseValidationError: If `validate` is set and the case is not valid.
    """
    runspec = attrs.evolve(case.runspec, timer=timer)
    profiling = profile if profile is not None else runspec.output_options.profile
    summary.profile = RunProfile() if profiling else None
    setup_started = clock.perf_counter()
    base_options = newton_options or runspec.newton_options
    options = base_options
    step_limits = runspec.step_limit_options

    # What a scheduled `RetuneSolver` queues; empty (and so free to check) unless a deck's later
    # `TUNING` or a user's schedule changes the solver settings
    solver_changes: dict[str, dict[str, typing.Any]] = {}
    if validate:
        # Raises `CaseValidationError` listing every error; warnings not already logged when
        # the model was compiled are logged
        with logs.timed(logger, "Validating the case", level=logging.INFO):
            case.validate(report=ValidationReport()).conclude(
                error_type=CaseValidationError, logged=case.model.logged_warnings
            )

    object.__setattr__(case, "_has_run", True)
    case = attrs.evolve(case, runspec=runspec)
    wells = case.model.wells
    if wells is not None:
        # Schedule actions and economic limits write the compiled wells in place. The run works on
        # its own copy of those arrays, so the case (and every copy made from it) is left as it was
        # and a second run starts from the same controls. Geometry stays shared.
        case = attrs.evolve(case, model=case.model._replace(wells=wells.copy_mutable()))

    disabled_text = describe_disabled(case=case)
    if restart is not None and restart.disabled != disabled_text:
        raise ValidationError(
            f"The checkpoint was taken with {restart.disabled or 'nothing'} disabled, and this "
            f"run disables {disabled_text or 'nothing'}. Restart it with the same."
        )

    # The parts left out are gone before the timer learns of the schedule and before any array is built
    case = strip_disabled(case=case)
    case.sync_timer()

    # A run too large for its memory limit is refused before any array of the solve exists
    memory_guard = start_memory_guard(case=case, runspec=runspec, ceiling=memory_limit)

    # The solve is in double precision whatever the case's precision: the workspace is built from
    # the case's arrays once, upcast, and nothing is rounded back between steps.
    with logs.timed(logger, "Building the simulation and solver workspaces", level=logging.INFO):
        simulation_workspace = case.build_workspace()
        solver_workspace = build_solver_workspace(
            case=case, simulation_workspace=simulation_workspace
        )

    run_profile = summary.profile
    summary.setup_seconds = clock.perf_counter() - setup_started
    summary.active_cells = int(solver_workspace.topology.active.n_rows)
    if run_profile is not None:
        run_profile.setup_seconds = summary.setup_seconds

    # The timer counts in the unit system's time unit (days for FIELD and METRIC)
    days_per_unit = 1.0 / Time(days=1, unit_system=case.model.unit_system)
    summary.report = case.summary
    if outputs is not None:
        run_phases = case.runspec.phases
        # The solver workspace needs them, so a run that got here has them
        assert run_phases is not None
        grid_dimensions = case.model.reservoir.grid.dimensions  # type: ignore[attr-defined]
        outputs.start(
            quantities=collect_summary_quantities(case.schedule.items),
            unit_system=case.model.unit_system,
            dimensions=(
                (grid_dimensions.nx, grid_dimensions.ny, grid_dimensions.nz)
                if grid_dimensions is not None
                else (case.model.reservoir.n_cells, 1, 1)
            ),
            start_date=runspec.start_date,
            active_cells=solver_workspace.topology.active.row_to_cell,
            phases=run_phases,
            wells=case.model.wells,
            reservoir=case.model.reservoir,  # type: ignore[arg-type]
            connections=solver_workspace.topology.connections,
            time_targets=case.time_targets,
            time_tolerance=timer.time_tolerance,
            rft_requests=runspec.output_options.rft_requests,
            resume_at=(
                ResumePoint(time=restart.time, steps=restart.steps, summary=restart.summary)
                if restart is not None
                else None
                if case.restart is None
                else ResumePoint(time=case.restart.time)
            ),
        )

    firings = Firings()
    compute_quiescent_source(workspace=solver_workspace)
    initial_volumes = compute_in_place_volumes(workspace=solver_workspace)
    if restart is not None:
        apply_workspace_arrays(workspace=solver_workspace, arrays=restart.arrays)
        # The schedule is not replayed, and a checkpoint does not hold the topology, so the
        # reservoir and the connections still have the multipliers of the start. Those in force at
        # the checkpoint are the last of the actions dated up to then.
        in_force = [
            item
            for item in case.schedule.items
            if isinstance(item.action, SetRegionMultipliers)
            and isinstance(item.event, TimeEvent)
            and item.event.at <= restart.time
        ]
        if in_force:
            latest = max(in_force, key=lambda item: item.event.at)  # type: ignore[attr-defined]
            latest.action(  # type: ignore[call-arg]
                case.model,
                ScheduleContext(
                    time=restart.time,
                    unit_system=case.model.unit_system,
                    extra={"solver_workspace": solver_workspace},
                ),
            )

        # The sources in force at the checkpoint are those of the last action dated up to it, which
        # holds all of them
        sources_in_force = [
            item
            for item in case.schedule.items
            if isinstance(item.action, SetCellSources)
            and isinstance(item.event, TimeEvent)
            and item.event.at <= restart.time
        ]
        if sources_in_force:
            max(sources_in_force, key=lambda item: item.event.at).action(  # type: ignore[attr-defined,call-arg]
                case.model,
                ScheduleContext(
                    time=restart.time,
                    unit_system=case.model.unit_system,
                    extra={"solver_workspace": solver_workspace},
                ),
            )

        # The solver settings in force at the checkpoint are those of the changes dated up to it,
        # applied in order
        for item in sorted(
            (
                item
                for item in case.schedule.items
                if isinstance(item.action, RetuneSolver)
                and isinstance(item.event, TimeEvent)
                and item.event.at <= restart.time
            ),
            key=lambda item: item.event.at,  # type: ignore[attr-defined]
        ):
            solver_changes.setdefault("newton_options", {}).update(item.action.newton_options)  # type: ignore[attr-defined]
            solver_changes.setdefault("step_limit_options", {}).update(
                item.action.step_limit_options  # type: ignore[attr-defined]
            )
            solver_changes.setdefault("well_solve_options", {}).update(
                item.action.well_solve_options  # type: ignore[attr-defined]
            )

        # The caches the checkpoint leaves out are empty, so the first step evaluates in full
        solver_workspace.state.evaluated[0] = False
        solver_workspace.state.properties_current[0] = False
        firings = Firings(
            counts=dict(restart.firings_counts),
            last_times=dict(restart.firings_last_times),
            applied=int(restart.firings_applied),
            uncarried=dict(restart.firings_uncarried),
        )
        if restart.firings_uncarried:
            warnings.warn(
                "The checkpoint was taken after schedule items fired actions that it does not "
                f"carry ({restart.firings_uncarried}). What they edited is not in the restarted "
                "model: apply it again, or give the action `carried_by_checkpoint = True` if "
                "everything it edits is in a checkpoint.",
                stacklevel=2,
            )

        if is_logging_changes():
            log_change(
                subject="The run",
                change=(
                    f"restarted from a checkpoint of step {restart.steps} "
                    f"({restart.firings_applied} schedule item firing(s) carried)"
                ),
                time=restart.time * days_per_unit,
                time_unit="d",
                cause="the restart",
            )

        summary.steps = restart.steps
        summary.rejections = restart.rejections
        summary.newton_iterations = restart.newton_iterations
        summary.cumulative_mass_balance_error = restart.cumulative_mass_balance_error
        summary.maximum_mass_balance_error = restart.maximum_mass_balance_error
        summary.time = restart.time
        restored = copy.deepcopy(restart.summary).__getstate__()
        restored["run_memory"] = copy.deepcopy(restart.summary_memory)
        case.summary.__setstate__(restored)

    def capture_checkpoint() -> RunCheckpoint:
        return RunCheckpoint(
            arrays={
                path: array.copy()
                for path, array in collect_workspace_arrays(workspace=solver_workspace).items()
            },
            timer=timer.dump_state(),
            firings_counts=dict(firings.counts),
            firings_last_times=dict(firings.last_times),
            firings_applied=firings.applied,
            firings_uncarried=dict(firings.uncarried),
            previous_time=previous_time,
            previous_time_step=previous_time_step,
            steps=summary.steps,
            rejections=summary.rejections,
            newton_iterations=summary.newton_iterations,
            cumulative_mass_balance_error=summary.cumulative_mass_balance_error,
            maximum_mass_balance_error=summary.maximum_mass_balance_error,
            time=summary.time,
            summary=copy.deepcopy(case.summary),
            disabled=disabled_text,
            summary_memory={
                str(key): dict(memory) for key, memory in case.summary.run_memory.items()
            },
        )

    summary.capture_checkpoint = capture_checkpoint
    started = clock.perf_counter()
    # Seconds the caller kept the run between two updates, which are not the run's own
    held = 0.0
    previous_time: Number | None = None if restart is None else restart.previous_time
    previous_time_step: Integer | None = None if restart is None else restart.previous_time_step
    end_reason: str | None = None
    yielded_step = -1
    # Without a profile every reading is 0, the totals are written to a list nobody reads and the
    # solver is given no list, so the clock is not read
    accepted_totals = run_profile.accepted if run_profile is not None else new_profile()
    # The readings of the attempt in progress, one list for the run
    attempt = new_profile() if profiling else None
    tick = clock.perf_counter_ns if profiling else read_nothing

    # The reference pore volumes never change during a run
    total_pore_volume = float(solver_workspace.static.reference_pore_volumes.sum())

    # Made on the first state asked for, so a run that needs none allocates nothing for them
    state_builder: ModelStateBuilder | None = None

    def get_state_builder() -> ModelStateBuilder:
        nonlocal state_builder
        if state_builder is None:
            state_builder = ModelStateBuilder(
                case=case,
                workspace=solver_workspace,
                simulation_workspace=simulation_workspace,
                non_finite_state_action=runspec.output_options.non_finite_state_action,
            )
        return state_builder

    def build_state(at: Number) -> BlackOilModelState:
        building = tick()
        try:
            return get_state_builder().build(time=at, step=summary.steps)
        finally:
            accepted_totals[OUTPUT] += tick() - building

    # One evaluation of the properties serves every action of a schedule moment, and the next
    # accepted step makes it stale
    read_conditions = CellConditionsReader(
        workspace=solver_workspace, get_version=lambda: summary.steps
    )

    # What the schedule's actions and the summary vectors read of the run
    schedule_extra: dict[str, object] = {
        CELL_CONDITIONS_KEY: read_conditions,
        "timer": timer,
        "summary_report": case.summary,
        "workspace": simulation_workspace,
        "solver_workspace": solver_workspace,
        "runspec": runspec,
        SOLVER_CHANGES_KEY: solver_changes,
    }

    def advance_schedule(at: Number) -> Boolean:
        nonlocal previous_time, previous_time_step, end_reason
        applied_before = firings.applied
        stop = False
        try:
            model = case.schedule.advance(
                case.model,
                time=at,
                previous_time=previous_time,
                unit_system=case.model.unit_system,
                time_step=timer.step,
                previous_time_step=previous_time_step,
                step_size=timer.step_size,
                start_date=runspec.start_date,
                extra=schedule_extra,
                firings=firings,
            )
        except StopSimulation as ending:
            end_reason = str(ending) or None
            stop = True
            # Items that fired at the same moment before the stop did edit the model
            model = case.model

        if model is not case.model:
            raise ValidationError(
                f"An action of the schedule returned a {type(model).__name__} that is not the "
                "model it was given. A run solves with the arrays of its model, so an action has "
                "to change them in place and return the same model."
            )

        first_advance = previous_time is None
        previous_time = at
        previous_time_step = timer.step
        edited = firings.applied != applied_before
        if edited:
            # An item may have edited what the cached properties were evaluated from
            solver_workspace.state.evaluated[0] = False
            solver_workspace.state.accepted_mass_valid[0] = False
            if state_builder is not None:
                state_builder.mark_edited()

        if edited or first_advance:
            # Only an item that edits the model can open or shut a completion
            refresh_well_layout(
                workspace=solver_workspace,
                cell_center_depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
            )
        return stop

    def write_outputs(at: Number, *, final: Boolean = False) -> None:
        """
        Appends a row to the summary files, and a group to the restart files if the cadence asks
        for one, after the schedule has advanced to `at`.
        """
        assert outputs is not None
        writing = tick()
        is_report, report_steps = locate_report(at)
        outputs.step(
            model=case.model,
            context=ScheduleContext(
                time=at,
                previous_time=previous_time,
                unit_system=case.model.unit_system,
                time_step=timer.step,
                previous_time_step=previous_time_step,
                step_size=timer.step_size,
                start_date=runspec.start_date,
                extra=outputs.get_extra(extra=schedule_extra),
                firings=firings,
            ),
            step=summary.steps,
            is_report=is_report,
            report_steps=report_steps,
            final=final,
        )
        write_restart_group(at, final=final, is_report=is_report, report_steps=report_steps)
        if outputs.rft_schedule is not None and (is_report or summary.steps == 0):
            write_rft(at)
        accepted_totals[OUTPUT] += tick() - writing

    def locate_report(at: Number) -> tuple[Boolean, Integer]:
        """
        Tells whether `at` is a time the case lands on, and how many such times are reached.
        """
        assert outputs is not None
        tolerance = timer.time_tolerance
        return (
            case.time_targets.snap(at, tolerance=tolerance) is not None,
            outputs.count_reports(targets=case.time_targets, time=at, tolerance=tolerance),
        )

    def write_rft(at: Number) -> None:
        """Appends the RFT of the wells that are due at the report step the run is at, `at`."""
        assert outputs is not None and case.model.wells is not None
        rows = outputs.find_rft_wells(
            wells=case.model.wells, time=at, tolerance=timer.time_tolerance
        )
        if rows:
            outputs.write_rft(
                reservoir=get_state_builder().build_reservoir(time=at, step=summary.steps),
                wells=case.model.wells,
                rows=rows,
                depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
                time=at,
                step=summary.steps,
            )

    def write_restart_group(
        at: Number, *, final: Boolean, is_report: Boolean, report_steps: Integer
    ) -> None:
        """
        Appends a group to the restart files if the cadence asks for one at the accepted step
        the run is at, `at`.
        """
        assert outputs is not None
        if not outputs.plan.writes_restart:
            return

        is_start = summary.steps == 0
        if (
            is_start
            or final
            or outputs.is_restart_due(time=at, is_report=is_report, report_steps=report_steps)
        ):
            with_wells = not is_start
            terms = solver_workspace.wells
            nonlocal restart_gatherer
            if restart_gatherer is None:
                restart_gatherer = RestartGatherer(case=case, workspace=solver_workspace)

            outputs.write_restart(
                reservoir=get_state_builder().build_reservoir(time=at, step=summary.steps),
                wells=case.model.wells if with_wells else None,
                well_workspace=simulation_workspace.wells if with_wells else None,
                time=at,
                step=summary.steps,
                report_steps=report_steps,
                connection_rates=(
                    get_connection_surface_rates(terms=terms)
                    if with_wells and terms is not None
                    else None
                ),
                details=restart_gatherer.gather(),
            )

    restart_gatherer: RestartGatherer | None = None
    recorder = MetricRecorder(metrics)
    run_info = RunInfo(
        simulation_time=timer.simulation_time * days_per_unit,
        n_cells=case.model.reservoir.n_cells,
        n_active_cells=solver_workspace.topology.active.row_to_cell.shape[0],
        components=tuple(phase.name.lower() for phase in solver_workspace.phase_system.components),
        runspec=attrs.evolve(runspec, newton_options=base_options),
        workspace_bytes=count_bytes(solver_workspace),
        metrics=metrics,
        title=case.title,
        dimensions=typing.cast(
            "tuple[Integer, Integer, Integer]",
            (
                None
                if case.model.reservoir.grid.dimensions is None
                else tuple(case.model.reservoir.grid.dimensions)
            ),
        ),
        deck_path=None if case.deck_path is None else str(case.deck_path),
        unit_system=case.model.unit_system.value,
        pressure_unit=PRESSURE_UNITS.get(case.model.unit_system, ""),
        n_wells=0
        if solver_workspace.wells is None
        else len(solver_workspace.wells.compiled.names),
        run_id=handle.id,
        load_messages=case.load_messages,
        report_times=tuple(
            float(at) * days_per_unit
            for at in merge_report_times(
                targets=case.time_targets,
                until=timer.simulation_time,
                tolerance=timer.time_tolerance,
            )
        ),
        well_groups=get_well_groups(case=case),
    )
    notify(observers, "on_run_start", run_info, summary=summary)
    if disabled_text:
        logger.info("Left out of this run: %s.", disabled_text)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(describe_threads())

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
        base_options.newton_tolerance,
        case.output_precision.value,
        simulation_time_days=run_info.simulation_time,
        n_cells=run_info.n_cells,
        n_active_cells=run_info.n_active_cells,
        n_wells=run_info.n_wells,
        unit_system=run_info.unit_system,
        workspace_bytes=run_info.workspace_bytes,
        output_precision=case.output_precision.value,
    )

    start_time = 0.0
    if restart is None and case.restart is not None:
        start_time = case.restart.time
        replay_schedule(
            schedule=case.schedule,
            model=case.model,
            until=start_time,
            unit_system=case.model.unit_system,
            start_date=runspec.start_date,
            extra=schedule_extra,
            firings=firings,
        )
        # The run goes on from here, as if it had advanced the schedule to this time
        previous_time = start_time
        solver_workspace.state.evaluated[0] = False
        solver_workspace.state.accepted_mass_valid[0] = False
        if limits_active(workspace=solver_workspace):
            # The state at the start is read with each ratio as the file has it, not at its
            # saturated value
            start_step_ceilings(workspace=solver_workspace)
        refresh_well_layout(
            workspace=solver_workspace,
            cell_center_depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
        )
        restore_run_state(
            start=case.restart,
            simulation_workspace=simulation_workspace,
            solver_workspace=solver_workspace,
            model=case.model,
        )
        summary.time = start_time

    # The time the caller keeps the run at the first yield is held time, not the run's own
    first_item: RunSummary | RunUpdate | None = None
    if restart is not None:
        pass
    elif yield_states is False:
        first_item = summary
    elif yield_states is True or (
        not callable(yield_states) and 0 in yield_states  # type: ignore[operator]
    ):
        yielded_step = 0
        first_item = RunUpdate(state=build_state(start_time), summary=summary)
    elif yield_steps:
        first_item = summary

    if first_item is not None:
        gave = clock.perf_counter()
        yield first_item
        held += clock.perf_counter() - gave
        summary.held_seconds = held

    if restart is not None:
        # The schedule is not replayed: what it did is in the arrays of the checkpoint
        refresh_well_layout(
            workspace=solver_workspace,
            cell_center_depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
        )
        stopped = False
    else:
        stopped = advance_schedule(start_time)
        # Files that are continued from a restart file hold the start already
        if outputs is not None and not outputs.continues_files:
            write_outputs(start_time)

    scheduled_stop = stopped
    interrupted = False
    loop_mark = tick()
    while not stopped and not handle.stop_requested and not timer.done():
        step_size = timer.propose_step_size()
        log_fields.update(
            step=summary.steps + 1, elapsed_time_days=timer.elapsed_time * days_per_unit
        )
        logs.set_log_fields(**log_fields)
        step_wall_started = clock.perf_counter()
        if solver_changes:
            apply_well_solve_changes(pending=solver_changes, terms=solver_workspace.wells)
            base_options, step_limits = apply_solver_changes(
                pending=solver_changes, options=base_options, step_limits=step_limits
            )

        # One check a step, and no reading of the wells unless the debug log wants them
        watching_wells = is_logging_changes() and solver_workspace.wells is not None
        statuses_before = (
            read_open_statuses(workspace=solver_workspace) if watching_wells else None
        )
        connections_before = (
            read_connection_statuses(workspace=solver_workspace) if watching_wells else None
        )
        step_started = tick()
        accepted_totals[CONTROL] += step_started - loop_mark
        cuts = 0
        wasted_nanoseconds = 0
        # The timer's relative balance limits can be retuned by the schedule between steps, so they
        # are read for every step, not for every attempt at it
        options = with_timer_balance_limits(
            options=base_options, timer=timer, pore_volume=total_pore_volume
        )
        # Set once cutting the step is seen not to bring its pressure change within the limit
        limit_lifted = False
        refused_change: Number | None = None
        stalled_cuts = 0
        while True:
            limit = None if limit_lifted else step_limits.maximum_pressure_change
            saturation_limit = step_limits.maximum_saturation_change
            result = solve_timestep(
                workspace=solver_workspace,
                time_step_size=step_size,
                time=timer.elapsed_time + step_size,
                newton_options=options,
                maximum_pressure_change=limit,
                maximum_saturation_change=saturation_limit,
                profile=attempt,
            )
            solved = tick()
            if run_profile is not None and attempt is not None:
                run_profile.add_attempt(profile=attempt, accepted=result.converged)

            if result.converged:
                break

            if attempt is not None:
                wasted_nanoseconds += sum(attempt[:NUMBER_OF_SOLVER_PHASES])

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
            # A change that comes with no time having passed, as when an aquifer or a well is
            # opened onto a large pressure difference, stays as the step is cut
            over_pressure = (
                result.reason is NewtonFailure.STEP_LIMIT
                and bool(limit)
                and result.maximum_pressure_change > limit  # type: ignore[operator]
            )
            if over_pressure:
                stalled = (
                    refused_change is not None
                    and result.maximum_pressure_change >= STALLED_CHANGE_FRACTION * refused_change
                )
                stalled_cuts = stalled_cuts + 1 if stalled else 0
                refused_change = result.maximum_pressure_change
                if stalled_cuts >= MAXIMUM_STALLED_CUTS:
                    limit_lifted = True
                    log_lifted_limit(step_size=step_size * days_per_unit, change=refused_change)
                    continue

            # The saturation change is only exact for a converged iterate, which is what a refused
            # step is
            refused = result.reason is NewtonFailure.STEP_LIMIT
            # The retry is cut by at least `backoff_factor`, whatever milder cut the timer suggests
            try:
                cut_size = timer.reject_step(
                    step_size,
                    newton_iterations=result.iterations,
                    maximum_pressure_change=result.maximum_pressure_change,
                    maximum_allowed_pressure_change=limit,
                    maximum_saturation_change=result.maximum_saturation_change
                    if refused
                    else None,
                    maximum_allowed_saturation_change=saturation_limit if refused else None,
                    aggressive=result.reason is NewtonFailure.NOT_FINITE,
                )
            except TimingError as exc:
                if over_pressure:
                    # There is no smaller step to try, and the solve itself was good
                    limit_lifted = True
                    log_lifted_limit(
                        step_size=step_size * days_per_unit,
                        change=result.maximum_pressure_change,
                    )
                    continue

                # The timer only knows the step was refused, not why
                raise TimingError(
                    f"{exc} The step was refused because of {reason}"
                    + (f": {result.detail}" if result.detail else ".")
                ) from exc

            step_size = timer.get_retry_size(
                failed_size=failed_size,
                proposed_size=min(cut_size, step_size * timer.backoff_factor),
            )
            cut_handled = tick()
            accepted_totals[CONTROL] += cut_handled - solved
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
                            get_worst_cell_of(workspace=solver_workspace, report=result.report)
                            if result.report
                            else None
                        ),
                    ),
                    summary=summary,
                )
                accepted_totals[OUTPUT] += tick() - cut_handled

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
            **get_relative_balances(
                result=result, workspace=solver_workspace, pore_volume=total_pore_volume
            ),
        )
        summary.steps += 1
        summary.newton_iterations += result.iterations
        # The last evaluation of the properties was of the state that was accepted
        case.model.fluid.pvt.warn_accepted_outside()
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
        accepted = tick()
        accepted_totals[CONTROL] += accepted - solved
        # The step's own time, its cut attempts included, and the run's time up to its end. They are
        # set before the observers are told, so that what they read is current.
        step_wall = clock.perf_counter() - step_wall_started
        summary.step_seconds += step_wall
        summary.wall_time = clock.perf_counter() - started - held

        step_report: StepReport | None = None
        if observers or metrics or callable(yield_states):
            states_before = accepted_totals[OUTPUT]
            step_report = attach_metrics(
                build_step_report(
                    workspace=solver_workspace,
                    result=result,
                    step=summary.steps,
                    time=timer.elapsed_time,
                    step_size=step_size,
                    cuts=cuts,
                    wall_time=step_wall,
                    run_time=summary.wall_time,
                    days_per_unit=days_per_unit,
                    profile=build_step_profile(
                        attempt=attempt, wasted_nanoseconds=wasted_nanoseconds
                    )
                    if attempt is not None
                    else None,
                ),
                recorder=recorder,
                info=run_info,
                build_state=lambda at=timer.elapsed_time: build_state(at),
            )
            notify(observers, "on_step_accepted", step_report, summary=summary)
            # The states a metric built are inside this interval, so they are not added twice
            accepted_totals[OUTPUT] = states_before + (tick() - accepted)

        if statuses_before is not None:
            statuses_solved = read_open_statuses(workspace=solver_workspace)
            assert statuses_solved is not None
            log_limit_changes(
                workspace=solver_workspace,
                before=statuses_before,
                after=statuses_solved,
                time=timer.elapsed_time * days_per_unit,
                time_unit="d",
            )
            connections_solved = read_connection_statuses(workspace=solver_workspace)
            assert connections_before is not None and connections_solved is not None
            log_connection_changes(
                workspace=solver_workspace,
                before=connections_before,
                after=connections_solved,
                grid=case.model.reservoir.grid,
                time=timer.elapsed_time * days_per_unit,
                time_unit="d",
            )

        scheduling = tick()
        stopped = advance_schedule(timer.elapsed_time)
        # Read once, so the end of the run is written for a stop that was asked for here and the
        # run stops at this step
        stop_asked = handle.stop_requested
        loop_mark = tick()
        accepted_totals[SCHEDULE] += loop_mark - scheduling
        if outputs is not None:
            write_outputs(timer.elapsed_time, final=stopped or stop_asked or timer.done())
            loop_mark = tick()

        if memory_guard is not None and memory_guard.is_due(step=summary.steps):
            memory_guard.check(summary=summary, time=timer.elapsed_time * days_per_unit)

        scheduled_stop = stopped
        stopped = stopped or stop_asked
        summary.stopped_by_schedule = scheduled_stop
        summary.wall_time = clock.perf_counter() - started - held
        summary.held_seconds = held
        if yield_states is False:
            gave = clock.perf_counter()
            yield summary
            held += clock.perf_counter() - gave
            loop_mark = tick()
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
            wanted = summary.steps in typing.cast("typing.Collection[int]", yield_states)

        if timer.done() or stopped or wanted:
            yielded_step = summary.steps
            gave = clock.perf_counter()
            building = accepted_totals[OUTPUT]
            yield RunUpdate(state=build_state(timer.elapsed_time), summary=summary)
            # Building the state is the run's work, and the time the caller keeps it is not
            held += (
                clock.perf_counter() - gave - (accepted_totals[OUTPUT] - building) * NANOSECONDS
            )
            loop_mark = tick()
        elif yield_steps:
            gave = clock.perf_counter()
            yield summary
            held += clock.perf_counter() - gave
            loop_mark = tick()
        else:
            loop_mark = tick()

    if (
        outputs is not None
        and summary.steps > 0
        and outputs.last_row_step == summary.steps
        and outputs.last_restart_step != summary.steps
    ):
        # A stop asked for between two steps ends the run at the step it asked after, which is
        # then the end of the run and gets its group, as the end of every run does
        ending = tick()
        is_report, report_steps = locate_report(timer.elapsed_time)
        write_restart_group(
            timer.elapsed_time,
            final=True,
            is_report=is_report,
            report_steps=report_steps,
        )
        accepted_totals[OUTPUT] += tick() - ending

    summary.stopped_by_schedule = scheduled_stop
    if not timer.done():
        # Only a run that ended early has a reason. A stop during the last step changes nothing
        summary.stop_reason = handle.reason if handle.stop_requested else end_reason

    summary.ledger = build_ledger(workspace=solver_workspace, initial_volumes=initial_volumes)
    summary.wall_time = clock.perf_counter() - started - held
    summary.held_seconds = held
    if yield_states is not False and yielded_step != summary.steps:
        # A stop can come between the checks that decide the last yield, so the final state is
        # yielded here if it has not gone out
        yield RunUpdate(state=build_state(timer.elapsed_time), summary=summary)


def get_well_groups(*, case: SimulationCase) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The groups of wells below the top one with their wells, of a case built from a deck."""
    model = case.source_model
    if model is None or model.wells is None or model.wells.groups is None:
        return ()
    names = dict.fromkeys(model.wells.wells[name].group for name in model.wells.wells)
    return tuple(
        (name, model.wells.get_wells_in_group(name)) for name in names if name and name != "FIELD"
    )


def get_worst_cell_of(*, workspace: SolverWorkspace, report: ConvergenceReport) -> Integer | None:
    """The grid cell with the largest convergence error of `report`, `None` if undefined."""
    component = int(np.argmax(report.cnv))
    row = report.worst_row[component]
    if row < 0:
        return None
    return typing.cast("Integer", workspace.topology.active.row_to_cell[row])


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
    run_time: Number,
    days_per_unit: Number,
    profile: StepProfile | None = None,
) -> StepReport:
    """
    What the observers are told about an accepted step.

    :param days_per_unit: Days in one unit of the model's time, which `time` and `step_size` are in.
    :param profile: Where the step's time went, `None` for none.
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
                control=get_control_label(
                    wells=terms.compiled, workspace=wells_workspace, row=row
                ),
                tubing_head_pressure=float(wells_workspace.thps[row]),
                is_open=is_well_open(wells=terms.compiled, row=row),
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
        run_time=run_time,
        wells=wells,
        profile=profile,
    )


def build_step_profile(
    *, attempt: typing.Sequence[Integer], wasted_nanoseconds: Integer
) -> StepProfile:
    """
    What a step report says of where the step's time went.

    :param attempt: The readings of the accepted attempt.
    :param wasted_nanoseconds: The time of the attempts that were cut before it, over the solver
        phases.
    :returns: The profile of the step.
    """
    return StepProfile(
        seconds=tuple(value * NANOSECONDS for value in attempt[:NUMBER_OF_SOLVER_PHASES]),
        wasted_seconds=wasted_nanoseconds * NANOSECONDS,
        linearizations=attempt[LINEARIZATIONS],
        linear_iterations=attempt[LINEAR_ITERATIONS],
    )


def with_timer_balance_limits(
    *, options: NewtonOptions, timer: Timer, pore_volume: Number
) -> NewtonOptions:
    """
    Tightens Newton's balance tolerance to the timer's balance limits, the absolute ones taken as
    a fraction of the pore volume of the model.

    Newton does not accept a step above its balance tolerance, so a step the timer would refuse
    for its balance never gets as far as the timer. The tolerance is therefore the smallest of
    Newton's own and every relative limit the timer has.

    :param options: The Newton options of the run.
    :param timer: The run's timer.
    :param pore_volume: The total pore volume of the model, which turns an absolute limit into the
        fraction Newton judges.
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
    limits.extend(
        limit / pore_volume
        for limit in (
            timer.maximum_total_absolute_mbe,
            timer.maximum_absolute_oil_mbe,
            timer.maximum_absolute_water_mbe,
            timer.maximum_absolute_gas_mbe,
        )
        if limit is not None and limit > 0.0 and pore_volume > 0.0
    )
    current = options.mass_balance_tolerance or options.newton_tolerance
    if not limits or min(limits) >= current:
        return options
    return options.update(mass_balance_tolerance=min(limits))


def get_relative_balances(
    *, result: NewtonResult, workspace: SolverWorkspace, pore_volume: Number
) -> dict[str, Number]:
    """
    The relative mass balance of the step as the timer takes it.

    :param result: The converged step's result.
    :param workspace: The solver workspace, for which components the system has.
    :param pore_volume: The total pore volume of the model, which turns a relative balance into
        its absolute form.
    :returns: `total_relative_mbe` (the norm Newton judges) and the relative balance of each
        component the system has, each with its absolute form (times the pore volume), as keyword arguments of `Timer.accept_step`. Empty without a
        report.
    """
    if result.report is None:
        return {}

    balance = result.report.mass_balance
    balances: dict[str, Number] = {
        "total_relative_mbe": balance.max(),
        "total_absolute_mbe": balance.max() * pore_volume,
    }
    components = workspace.phase_system.components
    for phase, name in (
        (FluidPhase.OIL, "oil"),
        (FluidPhase.WATER, "water"),
        (FluidPhase.GAS, "gas"),
    ):
        if phase in components:
            relative = balance[components.index(phase)]
            balances[f"relative_{name}_mbe"] = relative
            balances[f"absolute_{name}_mbe"] = relative * pore_volume
    return balances
