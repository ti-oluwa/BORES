"""
The main run loop of the fully implicit solver.

`run` is a generator: it yields the initial state, then a state after every `output_frequency`
accepted steps and after the last one, and returns a `RunSummary`. It owns the clock and the
schedule. The solver (`bores.solvers`) owns the step.
"""

import logging
import time as clock
import typing

import attrs
import numpy as np

from bores.blackoil.state import BlackOilModelState
from bores.constants import ConstantsContext
from bores.errors import StopSimulation
from bores.reservoir.workspace import load_reservoir_state
from bores.schedule.base import Firings
from bores.simulation.case import SimulationCase
from bores.simulation.options import NewtonOptions
from bores.solvers.newton import NewtonFailure
from bores.solvers.step import solve_timestep
from bores.solvers.wells import refresh_well_layout
from bores.solvers.workspace import build_solver_workspace
from bores.types import Integer, Number

__all__ = ["RunSummary", "run"]

logger = logging.getLogger(__name__)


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
    """Simulation time reached."""

    wall_time: Number = 0.0
    """Seconds spent in the loop."""

    stopped_by_schedule: bool = False
    """Whether an `EndRun` action ended the run."""


def run(
    case: SimulationCase, *, newton_options: NewtonOptions | None = None
) -> typing.Generator[BlackOilModelState, None, RunSummary]:
    """
    Runs `case` to the end of its timer, yielding states.

    The run's constants (`case.runspec.constants`) are in force while it runs, and the arrays of
    the states it yields have the case's precision (`case.dtype`). The solve itself is in double
    precision.

    :param case: The case. Its timer is advanced, so a case is run once.
    :param newton_options: Overrides `case.runspec.newton_options`.
    :returns: A generator of states, whose return value is the `RunSummary`.
    :raises SimulationError: If a step cannot be solved at the smallest step the timer allows.
    """
    with ConstantsContext(case.runspec.constants):
        summary = yield from _run(case, newton_options=newton_options)
    return summary  # noqa: B901


def _run(
    case: SimulationCase, *, newton_options: NewtonOptions | None
) -> typing.Generator[BlackOilModelState, None, RunSummary]:
    """The run loop of `run`, inside the run's constants."""
    runspec = case.runspec
    timer = runspec.timer
    assert timer is not None
    options = newton_options or runspec.newton_options
    case.sync_timer()
    logger.info(
        f"Array numerical precision: {np.dtype(case.dtype).name!r} for the states it yields, "
        "'float64' for the solve"
    )
    # The solve is in double precision whatever the case's precision: the workspace is built from
    # the case's arrays once, upcast, and nothing is rounded back between steps.
    simulation_workspace = case.build_workspace(dtype=np.float64)
    workspace = build_solver_workspace(case=case, simulation_workspace=simulation_workspace)
    summary = RunSummary()
    firings = Firings()
    started = clock.perf_counter()
    previous_time: Number | None = None

    def current_state(at: Number) -> BlackOilModelState:
        simulation = workspace.inputs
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
                dtype=case.dtype,
            ),
            wells=None,
            time=at,
        )

    def advance_schedule(at: Number) -> bool:
        nonlocal previous_time
        try:
            case.schedule.advance(
                case.model,
                time=at,
                previous_time=previous_time,
                unit_system=case.model.unit_system,
                time_step=timer.step,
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
        except StopSimulation:
            return True

        previous_time = at
        refresh_well_layout(
            workspace=workspace,
            cell_center_depths=case.model.reservoir.grid.cell_center_depths,  # type: ignore[attr-defined]
        )
        return False

    yield current_state(0.0)
    stopped = advance_schedule(0.0)
    while not stopped and not timer.done():
        step_size = timer.propose_step_size()
        while True:
            limit = runspec.step_limit_options.maximum_pressure_change
            result = solve_timestep(
                workspace=workspace,
                time_step_size=step_size,
                time=timer.elapsed_time + step_size,
                newton_options=options,
                maximum_pressure_change=limit,
            )
            if result.converged:
                break

            summary.rejections += 1
            reason = result.reason.name if result.reason is not None else "step limit"
            logger.info(f"Step of {step_size:g} rejected ({reason}); cutting it.")
            # The timer sizes the retry from its own history, which can exceed the step that
            # failed, so the retry is never longer than the usual cut of that step.
            step_size = min(
                timer.reject_step(
                    step_size,
                    newton_iterations=result.iterations,
                    maximum_pressure_change=result.maximum_pressure_change,
                    maximum_allowed_pressure_change=limit,
                    aggressive=result.reason is NewtonFailure.NOT_FINITE,
                ),
                step_size * timer.backoff_factor,
            )

        timer.accept_step(
            step_size,
            newton_iterations=result.iterations,
            maximum_pressure_change=result.maximum_pressure_change,
            maximum_allowed_pressure_change=limit,
        )
        summary.steps += 1
        summary.newton_iterations += result.iterations
        summary.time = timer.elapsed_time
        stopped = advance_schedule(timer.elapsed_time)
        if timer.done() or stopped or summary.steps % runspec.output_options.output_frequency == 0:
            yield current_state(timer.elapsed_time)

    summary.stopped_by_schedule = stopped
    summary.wall_time = clock.perf_counter() - started
    return summary  # noqa: B901
