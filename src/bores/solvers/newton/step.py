"""
One time step of the fully implicit solver: start, iterate, then commit or go back.

`solve_timestep` records the state the step starts from, runs the Newton loop and, if it
converged, commits what must move only once per accepted step (the aquifers). If it did not, the
unknowns and tags go back to where the step started, so that the caller can retry with a smaller
step. The caller owns the clock and the schedule.
"""

import time as clock

import numba
import numpy as np

from bores.profiling import NUMBER_OF_ENTRIES, STEP_BOUNDARY
from bores.reservoir.boundary.cache import commit_boundary_conditions
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import begin_step
from bores.solvers.assembly.flow_regions import accumulate_flow_between_regions
from bores.solvers.assembly.wells import (
    commit_injectivity_peaks,
    has_economic_limits,
    judge_connection_limits,
    judge_economic_limits,
    restore_wells_step_start,
    update_well_potentials,
)
from bores.solvers.newton.measures import largest_pressure_change, largest_saturation_change
from bores.solvers.newton.newton import NewtonFailure, NewtonResult, run_newton
from bores.solvers.unknowns.formulation import regime_flags_from_tag
from bores.solvers.unknowns.ratio_limits import commit_ratios, limits_active
from bores.solvers.unknowns.variables import extrapolate_variables
from bores.solvers.workspace import SolverWorkspace
from bores.threads import choose_thread_count
from bores.types import Boolean, Integer, Number
from bores.wells.runtime.workspace import accumulate_well_volumes

__all__ = ["advance_hysteresis", "restore_step_start", "solve_timestep"]

EXTRAPOLATION_PRESSURE_LIMIT = 0.1
"""The most of its pressure an extrapolated initial guess moves a cell by."""

EXTRAPOLATION_SATURATION_LIMIT = 0.05
"""The most an extrapolated initial guess moves a saturation by."""

EXTRAPOLATION_PRESENCE_SATURATION = 1e-6
"""An extrapolated initial guess leaves free gas above this saturation."""

EXTRAPOLATION_MAXIMUM_GROWTH = 3.0
"""A step more than this many times the last one starts from the previous values."""

ZERO_PROFILE = (0,) * NUMBER_OF_ENTRIES
"""A profile at zero, which a new attempt's profile is set to without allocating."""


def solve_timestep(
    *,
    workspace: SolverWorkspace,
    time_step_size: Number,
    time: Number,
    newton_options: NewtonOptions,
    maximum_pressure_change: Number | None = None,
    maximum_saturation_change: Number | None = None,
    profile: list[Integer] | None = None,
) -> NewtonResult:
    """
    Solves one step from `workspace.state` as it is now, to `time`.

    A system of at most `newton_options.serial_row_limit` rows runs its compiled kernels on one
    thread, since the cost of waking the others is more than a small kernel takes. A larger one
    runs on the physical cores (`bores.threads`) unless a thread count was chosen with
    `NUMBA_NUM_THREADS` or `numba.set_num_threads`. The caller's thread count is back when the step
    returns.

    :param workspace: The solver workspace, holding the accepted state of the previous step.
    :param time_step_size: The step size.
    :param time: The time at the end of the step.
    :param newton_options: The Newton settings.
    :param maximum_pressure_change: The most the pressure of a cell may change in the step, `None`
        or zero for no limit. A step that converges but moves further is refused.
    :param maximum_saturation_change: The most the saturation of any phase of a cell may change in
        the step, `None` or zero for no limit. A step that converges but moves further is refused.
    :param profile: Where the time of each phase and the counts of the attempt are written, a list
        as `bores.profiling.new_profile` makes it, set to zero first. `None` takes no reading.
    :returns: The Newton result. If it did not converge or was refused, the state is back at the
        step's start and `reason` says why.
    """
    if profile is not None:
        profile[:] = ZERO_PROFILE

    threads = numba.get_num_threads()
    wanted = (
        1
        if workspace.topology.active.row_to_cell.shape[0] <= newton_options.serial_row_limit
        else choose_thread_count(current=threads)
    )
    changed = wanted != threads
    if changed:
        numba.set_num_threads(wanted)
    try:
        return solve_step(
            workspace=workspace,
            time_step_size=time_step_size,
            time=time,
            newton_options=newton_options,
            maximum_pressure_change=maximum_pressure_change,
            maximum_saturation_change=maximum_saturation_change,
            profile=profile,
        )
    finally:
        if changed:
            numba.set_num_threads(threads)


def solve_step(
    *,
    workspace: SolverWorkspace,
    time_step_size: Number,
    time: Number,
    newton_options: NewtonOptions,
    maximum_pressure_change: Number | None = None,
    maximum_saturation_change: Number | None = None,
    profile: list[Integer] | None,
) -> NewtonResult:
    """
    Solves one step on however many threads numba has now. See `solve_timestep`.

    :param workspace: The solver workspace, holding the accepted state of the previous step.
    :param time_step_size: The step size.
    :param time: The time at the end of the step.
    :param newton_options: The Newton settings.
    :param maximum_pressure_change: The most the pressure of a cell may change in the step, `None`
        or zero for no limit. A step that converges but moves further is refused.
    :param maximum_saturation_change: The most the saturation of any phase of a cell may change in
        the step, `None` or zero for no limit. A step that converges but moves further is refused.
    :param profile: Where the time of each phase and the counts of the attempt are added, `None`
        for none.
    :returns: The Newton result. If it did not converge or was refused, the state is back at the
        step's start and `reason` says why.
    """
    started = clock.perf_counter_ns() if profile is not None else 0
    reusable = begin_step(workspace=workspace, time_step_size=time_step_size)
    # The first assembly is at the iterate that was just evaluated, so it does not evaluate it again
    workspace.state.properties_current[0] = reusable
    if newton_options.initial_guess == "extrapolated":
        extrapolate_initial_guess(workspace=workspace, time_step_size=time_step_size, time=time)

    if profile is not None:
        profile[STEP_BOUNDARY] += clock.perf_counter_ns() - started

    result = run_newton(
        workspace=workspace,
        time_step_size=time_step_size,
        time=time,
        newton_options=newton_options,
        profile=profile,
    )
    newton_ended = clock.perf_counter_ns() if profile is not None else 0
    result = _finish_step(
        workspace=workspace,
        result=result,
        time_step_size=time_step_size,
        time=time,
        maximum_pressure_change=maximum_pressure_change,
        maximum_saturation_change=maximum_saturation_change,
    )
    if newton_options.initial_guess == "extrapolated":
        record_earlier_step(
            workspace=workspace,
            converged=result.converged,
            time_step_size=time_step_size,
            time=time,
        )
    if profile is not None:
        profile[STEP_BOUNDARY] += clock.perf_counter_ns() - newton_ended
    return result


def extrapolate_initial_guess(
    *, workspace: SolverWorkspace, time_step_size: Number, time: Number
) -> None:
    """
    Moves the unknowns on by the change of the last step, where that step ended at the start of
    this one and this one is not much longer.

    :param workspace: The solver workspace, with `begin_step` called for this step.
    :param time_step_size: The step size.
    :param time: The time at the end of the step.
    """
    state = workspace.state
    ended, size = state.earlier_step
    start = time - time_step_size
    if (
        size <= 0.0
        or abs(ended - start) > 1e-9 * max(1.0, abs(start))
        or time_step_size > EXTRAPOLATION_MAXIMUM_GROWTH * size
    ):
        return

    system = workspace.phase_system
    extrapolate_variables(
        x=state.x,
        tag=state.tag,
        earlier_x=state.earlier_x,
        earlier_tag=state.earlier_tag,
        factor=time_step_size / size,
        water_column=system.water_column,
        switch_column=system.switch_column,
        maximum_pressure_change_relative=EXTRAPOLATION_PRESSURE_LIMIT,
        maximum_saturation_change=EXTRAPOLATION_SATURATION_LIMIT,
        presence_saturation=EXTRAPOLATION_PRESENCE_SATURATION,
        minimum_pressure=workspace.static.minimum_pressure,
    )
    # What was evaluated at the start of the step is not at this iterate
    state.properties_current[0] = False
    state.evaluated[0] = False


def record_earlier_step(
    *, workspace: SolverWorkspace, converged: Boolean, time_step_size: Number, time: Number
) -> None:
    """
    Keeps the start of an accepted step for the next one to extrapolate from, and forgets it after
    a refused one.

    :param workspace: The solver workspace, after the step was committed or rolled back.
    :param converged: Whether the step was accepted.
    :param time_step_size: The step size.
    :param time: The time at the end of the step.
    """
    state = workspace.state
    if not converged:
        state.earlier_step[1] = 0.0
        return

    np.copyto(state.earlier_x, state.step_start_x)
    np.copyto(state.earlier_tag, state.step_start_tag)
    state.earlier_step[0] = time
    state.earlier_step[1] = time_step_size


def _finish_step(
    *,
    workspace: SolverWorkspace,
    result: NewtonResult,
    time_step_size: Number,
    time: Number,
    maximum_pressure_change: Number | None,
    maximum_saturation_change: Number | None,
) -> NewtonResult:
    """
    Judges the loop's outcome against the step limits, then commits the step or goes back.

    :param workspace: The solver workspace, at the loop's last iterate.
    :param result: What the Newton loop returned.
    :param time_step_size: The step size.
    :param time: The time at the end of the step.
    :param maximum_pressure_change: The pressure limit of the step, `None` or zero for none.
    :param maximum_saturation_change: The saturation limit of the step, `None` or zero for none.
    :returns: `result` with the step's changes, and refused if a limit is exceeded. A step that
        is not converged is back at its start.
    """
    # The timer sizes the next step from how far pressure moved over this one, not from the
    # largest move of a single iteration
    change = largest_pressure_change(x=workspace.state.x, start_x=workspace.state.step_start_x)
    result = result._replace(maximum_pressure_change=change)
    saturation_change = step_saturation_change(workspace=workspace)
    result = result._replace(maximum_saturation_change=saturation_change)
    if result.converged:
        too_much_pressure = bool(maximum_pressure_change) and change > maximum_pressure_change  # type: ignore[operator]
        too_much_saturation = (
            bool(maximum_saturation_change) and saturation_change > maximum_saturation_change  # type: ignore[operator]
        )
        if too_much_pressure or too_much_saturation:
            result = result._replace(converged=False, reason=NewtonFailure.STEP_LIMIT)

    if not result.converged:
        restore_step_start(workspace=workspace)
        return result

    if limits_active(workspace=workspace):
        commit_ratios(workspace=workspace)

    if workspace.inputs.hysteresis is not None:
        # The mass at the converged unknowns, before the history moves on
        np.copyto(workspace.state.accepted_mass, workspace.properties.mass)
        np.copyto(workspace.state.accepted_x, workspace.state.x)
        workspace.state.accepted_mass_valid[0] = True

    advance_hysteresis(workspace=workspace)
    carry_closure_residual(workspace=workspace, time_step_size=time_step_size)
    if workspace.flow_regions is not None:
        accumulate_flow_between_regions(workspace=workspace, time_step_size=time_step_size)

    if workspace.wells is not None:
        accumulate_well_volumes(workspace=workspace.wells.workspace, step_size=time_step_size)
        # The potentials of the converged step are what the groups of the next one weigh their
        # members by
        if workspace.wells.compiled.group_controls is not None:
            update_well_potentials(terms=workspace.wells)

        # The limits are judged on the converged state only: inside an iteration an unconverged
        # pressure could shut a well for good. A well they shut is shut as a workover would, until
        # a schedule opens it again.
        # The last iteration solved the wells at this state, so they are solved again only to
        # judge the limits, and only if a well has one
        commit_injectivity_peaks(terms=workspace.wells)
        judge_connection_limits(terms=workspace.wells)
        if has_economic_limits(terms=workspace.wells):
            judge_economic_limits(workspace=workspace)

    boundary = workspace.boundary
    if boundary is not None:
        boundary.accumulated_inflow[:] += boundary.inflow * time_step_size
        # `assemble_boundary` of the last iteration left the cell pressures of the converged state
        commit_boundary_conditions(
            compiled=boundary.compiled,
            aquifer_workspace=boundary.aquifer_workspace,
            pressure=boundary.cell_pressures,
            time=time,
            phase_pressures=boundary.cell_phase_pressures,
        )
    return result


def carry_closure_residual(*, workspace: SolverWorkspace, time_step_size: Number) -> None:
    """
    Adds what the converged step's residual leaves, as a surface volume of each component, to the
    run's carried sum (`SolverWorkspace.closure_residual`).

    The residual is in rate form, scaled by the reference density of its component, so a row's
    residual times the step size over that scale is a mass, and over the surface density a volume.

    :param workspace: The solver workspace, assembled at the converged iterate.
    :param time_step_size: The step size.
    """
    carried = workspace.closure_residual
    if carried is None:
        return

    static = workspace.static
    residual = workspace.system.residual
    for phase, equation in enumerate(workspace.phase_system.component_row):
        if equation >= 0:
            volume = (
                (residual[:, equation] / static.surface_densities[:, phase]).sum()
                * time_step_size
                / static.inverse_reference_densities[equation]
            )
            carried[equation] += volume / (static.stb_to_volume_factor if phase in (0, 1) else 1.0)


def step_saturation_change(*, workspace: SolverWorkspace) -> Number:
    """
    The largest change of a phase saturation over the step, in any cell.

    Measured on the evaluated saturations against the step's start, not on the unknowns, which
    switch between gas saturation and dissolved ratios. It is exact for a converged iterate.

    :param workspace: The solver workspace, evaluated at the iterate to measure.
    :returns: The largest of the water, gas and oil changes (oil being what the other two leave).
    """
    inputs = workspace.inputs
    start = inputs.step_start_saturations
    if start is None:
        return 0.0
    return largest_saturation_change(
        water=np.ravel(inputs.reservoir.water_saturation),  # type: ignore[arg-type]
        gas=np.ravel(inputs.reservoir.gas_saturation),  # type: ignore[arg-type]
        start_water=np.ravel(start[0]),  # type: ignore[arg-type]
        start_gas=np.ravel(start[1]),  # type: ignore[arg-type]
    )


def advance_hysteresis(*, workspace: SolverWorkspace) -> None:
    """
    Moves the saturation history of every cell on to the accepted step, once.

    A phase imbibes while its saturation rises if it is the wetting phase of its pair and while it
    falls if it is not. Which it is comes from the saturation tables (`hysteresis_roles`).

    :param workspace: The solver workspace, evaluated at the converged state.
    """
    inputs = workspace.inputs
    previous = inputs.step_start_saturations
    if inputs.hysteresis is None or previous is None:
        return
    inputs.hysteresis.update(
        water_saturation=inputs.reservoir.water_saturation,  # type: ignore[arg-type]
        gas_saturation=inputs.reservoir.gas_saturation,  # type: ignore[arg-type]
        previous_water_saturation=previous[0],
        previous_gas_saturation=previous[1],
        water_imbibition_when_increasing=inputs.hysteresis_roles[0],
        gas_imbibition_when_increasing=inputs.hysteresis_roles[1],
    )


def restore_step_start(*, workspace: SolverWorkspace) -> None:
    """
    Puts the unknowns and tags back to what `begin_step` recorded, and the regime flags with them.

    :param workspace: The solver workspace.
    """
    restore_wells_step_start(terms=workspace.wells)
    state = workspace.state
    np.copyto(state.x, state.step_start_x)
    np.copyto(state.tag, state.step_start_tag)
    state.switch_count[:] = 0
    flags = workspace.regime_buffers
    regime_flags_from_tag(
        tag=state.tag,
        row_to_cell=workspace.topology.active.row_to_cell,
        out_oil_is_saturated=flags.oil_is_saturated,
        out_gas_is_saturated=flags.gas_is_saturated,
        out_water_is_saturated=flags.water_is_saturated,
    )
