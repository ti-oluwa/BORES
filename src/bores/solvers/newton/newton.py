"""
The Newton loop of one time step.

Each iteration assembles the residual and Jacobian at the current iterate (properties, interior
flow, boundaries, wells), measures convergence, and if it has not converged solves the linear
system and applies the update with the limits of `NewtonOptions`. The caller starts the step with
`begin_step` and keeps its own snapshot of `x` and the tags to go back to when the step fails.

An iterate is accepted when `CNV` is within `newton_tolerance` (or within `relaxed_newton_tolerance`
over a small part of the pore volume) and `MB` is within `mass_balance_tolerance` for every
component, and the last update switched no row. A residual that rings back and forth lowers the
relaxation of the update, and one that stops improving for `newton_stagnation_patience`
iterations fails the step.

References:
    Coats, K. H. (1982). Reservoir simulation: state of the art. Journal of Petroleum Technology
        34(8), 1633-1642.
    Appleyard, J. R., Cheshire, I. M. and Pollard, R. K. (1981). Special techniques for fully-
        implicit simulators. Proceedings of the European Symposium on Enhanced Oil Recovery,
        Bournemouth, 395-408 (to verify pages).
    Peaceman, D. W. (1977). Fundamentals of Numerical Reservoir Simulation. Elsevier, Amsterdam.

Method: fully implicit Newton-Raphson on the black-oil equations with the primary variables of
`unknowns/formulation.py`. The relaxation that is lowered when the residual rings back and forth,
and the stagnation test, are BORES's own safeguards, not from a paper. The update limits are in
`unknowns/variables.py`. The `CNV` and `MB` measures of `convergence.py` are the pore-volume-scaled
largest residual and the material balance error; they follow common practice for fully implicit
simulators and no single source is cited for them.
"""

import enum
import logging
import time as clock
import typing

import numpy as np

from bores.errors import SimulationError, WellConvergenceError
from bores.logs import log_event
from bores.profiling import (
    ASSEMBLY,
    CONVERGENCE,
    LINEARIZATIONS,
    NEWTON_ITERATIONS,
    SWITCHES,
    UPDATE,
    WELLS,
)
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_interior, release_misaligned_upwind
from bores.solvers.assembly.boundary import assemble_boundary
from bores.solvers.assembly.wells import couple_wells
from bores.solvers.linear.system import (
    LinearSolveMemory,
    compute_forcing_term,
    solve_linear_system,
)
from bores.solvers.newton.convergence import ConvergenceReport, compute_convergence
from bores.solvers.unknowns.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from bores.types import Boolean, Integer, Number

__all__ = ["NewtonFailure", "NewtonResult", "assemble_iterate", "run_newton"]

logger = logging.getLogger(__name__)


class NewtonFailure(enum.IntEnum):
    """Why a Newton loop did not converge."""

    MAX_ITERATIONS = 0
    """The maximum number of Newton iterations was reached."""

    NOT_FINITE = 1
    """An iterate or convergence measure became non-finite."""

    LINEAR_SOLVE = 2
    """The linear solve failed at an iterate."""

    STAGNATED = 3
    """Consecutive Newton updates were too small to make progress."""

    STEP_LIMIT = 4
    """It converged, but the step moved the pressure further than the step limit allows."""
    WELL_SOLVE = 5
    """A well's connection pressures and rates did not settle at an iterate."""


class NewtonResult(typing.NamedTuple):
    """What a Newton loop did."""

    converged: Boolean
    """Whether the residual met the tolerances."""

    iterations: Integer
    """Linear solves made."""

    reason: NewtonFailure | None
    """Why it failed, `None` if it converged."""

    report: ConvergenceReport | None
    """The measures at the last iterate, `None` if the first iterate's wells failed to settle."""

    maximum_pressure_change: Number
    """Largest pressure change of any iteration of the loop. `solve_timestep` replaces it with
    the largest change of any cell over the whole step."""

    maximum_saturation_change: Number
    """Largest saturation change of any iteration of the loop."""

    switches: Integer
    """Rows that switched variable over the loop."""

    detail: str | None = None
    """What the failure was, when it says more than `reason`: for `WELL_SOLVE`, which well did not
    settle and why."""


def assemble_iterate(
    *,
    workspace: SolverWorkspace,
    time_step_size: Number,
    time: Number,
    relax_wells: Boolean,
    profile: list[Integer] | None,
    started: Integer,
) -> Integer:
    """
    Assembles the residual and Jacobian at the current iterate, and times the assembly apart from
    the wells.

    It does what `assemble_system` does, with a reading of the clock between the cells' terms and
    the wells', which `assemble_system` does not take.

    :param workspace: The solver workspace. Its `system.residual` and `system.block_values` are
        overwritten.
    :param time_step_size: The step size.
    :param time: The time at the end of the step, which an aquifer reads.
    :param relax_wells: Whether the wells are solved to their relaxed tolerance.
    :param profile: The readings of the attempt, to which the time of both parts and the
        linearization are added. `None` takes no reading.
    :param started: The `time.perf_counter_ns()` reading at which the assembly began.
    :returns: The `time.perf_counter_ns()` reading at which it ended, 0 without a profile.
    """
    assemble_interior(workspace=workspace, time_step_size=time_step_size)
    if workspace.quiescent_source is not None:
        workspace.system.residual[:] -= workspace.quiescent_source

    if workspace.source_terms is not None:
        workspace.system.residual[:] -= workspace.source_terms

    assemble_boundary(workspace=workspace, time=time)
    if profile is None:
        couple_wells(workspace=workspace, relax_wells=relax_wells)
        return 0

    assembled = clock.perf_counter_ns()
    profile[ASSEMBLY] += assembled - started
    couple_wells(workspace=workspace, relax_wells=relax_wells)
    finished = clock.perf_counter_ns()
    profile[WELLS] += finished - assembled
    profile[LINEARIZATIONS] += 1
    return finished


def run_newton(
    *,
    workspace: SolverWorkspace,
    time_step_size: Number,
    time: Number,
    newton_options: NewtonOptions,
    profile: list[Integer] | None = None,
) -> NewtonResult:
    """
    Iterates Newton's method on the current step.

    :param workspace: The solver workspace, with `begin_step` called for this step.
    :param time_step_size: The step size.
    :param time: The time at the end of the step, which an aquifer reads.
    :param newton_options: Tolerance, iteration limit, update limits and stagnation settings.
    :param profile: Where the time of each phase and the counts of the loop are added, a list as
        `bores.profiling.new_profile` makes it. `None` takes no reading.
    :returns: How the loop ended. `workspace.state` holds the last iterate, converged or not.
    """
    tolerance = newton_options.newton_tolerance
    balance_tolerance = newton_options.mass_balance_tolerance or tolerance
    relaxed = newton_options.relaxed_newton_tolerance
    relaxed_fraction = newton_options.relaxed_pore_volume_fraction
    relaxation = 1.0
    previous: list[float] = []
    forcing = float(newton_options.maximum_forcing_term)
    stagnant = 0
    released = False
    iterations = 0
    switches = 0
    maximum_pressure_change = 0.0
    maximum_saturation_change = 0.0
    switched_last = 0
    limits_before: np.ndarray | None = None
    report: ConvergenceReport | None = None
    pore_volumes = workspace.static.reference_pore_volumes
    memory = LinearSolveMemory()
    mark = clock.perf_counter_ns() if profile is not None else 0

    def finish(
        converged: Boolean, reason: NewtonFailure | None, detail: str | None = None
    ) -> NewtonResult:
        if profile is not None:
            profile[CONVERGENCE] += clock.perf_counter_ns() - mark
        return NewtonResult(
            converged=converged,
            iterations=iterations,
            reason=reason,
            report=report,
            maximum_pressure_change=maximum_pressure_change,
            maximum_saturation_change=maximum_saturation_change,
            switches=switches,
            detail=detail,
        )

    # TODO(performance): the iterate that converges builds the Jacobian and the wells' derivatives
    # only to find that out. Assemble the residual alone first. Estimated 3-5% of a run, not
    # measured, and it needs residual-only kernels.
    for iteration in range(newton_options.maximum_newton_iterations + 1):
        try:
            mark = assemble_iterate(
                workspace=workspace,
                time_step_size=time_step_size,
                time=time,
                relax_wells=iteration >= newton_options.strict_well_newton_iterations,
                profile=profile,
                started=mark,
            )
        except WellConvergenceError as exc:
            log_event(
                logger,
                logging.WARNING,
                "well_not_settled",
                "A well did not settle: %s",
                exc,
                iteration=iteration,
            )
            return finish(False, NewtonFailure.WELL_SOLVE, detail=str(exc))

        report = compute_convergence(
            residual=workspace.system.residual,
            pore_volumes=pore_volumes,
            time_step_size=time_step_size,
            cnv_tolerance=tolerance,
        )
        if not report.finite:
            return finish(False, NewtonFailure.NOT_FINITE)

        worst = float(report.cnv.max())
        if logger.isEnabledFor(logging.DEBUG):
            worst_row = report.worst_row[int(report.cnv.argmax())]
            changed: tuple[str, ...] = ()
            terms = workspace.wells
            if terms is not None:
                limits = terms.workspace.active_limit_rows
                if limits_before is not None:
                    changed = tuple(
                        str(terms.compiled.names[row])
                        for row in np.flatnonzero(limits != limits_before)
                    )
                limits_before = limits.copy()
            log_event(
                logger,
                logging.DEBUG,
                "newton_iteration",
                "Newton iteration %d: worst CNV %.3e (tolerance %.1e), mass balance %.3e "
                "(tolerance %.1e), %d regime switch(es) in the last update.",
                iteration,
                worst,
                tolerance,
                float(report.mass_balance.max()),
                balance_tolerance,
                switched_last,
                iteration=iteration,
                worst_cnv=worst,
                mass_balance=float(report.mass_balance.max()),
                switches=switched_last,
                cnvs=tuple(report.cnv.tolist()),
                mass_balances=tuple(report.mass_balance.tolist()),
                cnv_tolerance=tolerance,
                mass_balance_tolerance=balance_tolerance,
                step_size=time_step_size,
                worst_cell=(
                    int(workspace.topology.active.row_to_cell[worst_row]) if worst_row >= 0 else -1
                ),
                changed_wells=changed,
            )

        cnv_met = worst <= tolerance or (
            relaxed is not None
            and worst <= relaxed
            and report.pore_volume_fraction_over.max() <= relaxed_fraction
        )
        if (
            cnv_met
            and iteration >= newton_options.minimum_newton_iterations
            and report.mass_balance.max() <= balance_tolerance
        ):
            # A regime switch keeps the cell's mass, and the residual above was assembled after
            # it, so a step whose last update switched cells can still have converged
            # A direction held against the potential of the converged state is freed, once, and
            # the iteration goes on with the true upwind
            if (
                released
                or iteration == newton_options.maximum_newton_iterations
                or not release_misaligned_upwind(workspace=workspace)
            ):
                return finish(True, None)
            released = True

        if iteration == newton_options.maximum_newton_iterations:
            return finish(False, NewtonFailure.MAX_ITERATIONS)

        if previous:
            if worst > previous[-1] * (
                1.0 - newton_options.newton_stagnation_improvement_threshold
            ):
                stagnant += 1
            else:
                stagnant = 0

            if _rings(previous, worst):
                relaxation = max(
                    relaxation - newton_options.relaxation_step, newton_options.minimum_relaxation
                )
            else:
                # An iteration that did not ring gives the full step back. A rise alone is not
                # damped: it is how an iterate leaves a regime change, and a shortened update
                # only prolongs it
                relaxation = 1.0

        if stagnant >= newton_options.newton_stagnation_patience:
            return finish(False, NewtonFailure.STAGNATED)
        previous.append(worst)

        # The residual measured and judged: what follows is the linear solve's
        if profile is not None:
            solving = clock.perf_counter_ns()
            profile[CONVERGENCE] += solving - mark
            mark = solving

        try:
            forcing = compute_forcing_term(
                newton_options=newton_options,
                current=worst,
                previous=previous[-2] if len(previous) > 1 else None,
                last_term=forcing,
            )
            solved = solve_linear_system(
                workspace=workspace,
                newton_options=newton_options,
                tolerance=forcing,
                memory=memory,
                profile=profile,
            )
        except SimulationError as exc:
            log_event(
                logger,
                logging.WARNING,
                "linear_solve_failed",
                "Linear solve failed: %s",
                exc,
                iteration=iteration,
            )
            # The time went to the linear solve, which counted it, not to the convergence check
            if profile is not None:
                mark = clock.perf_counter_ns()
            return finish(False, NewtonFailure.LINEAR_SOLVE)

        if logger.isEnabledFor(logging.DEBUG):
            log_event(
                logger,
                logging.DEBUG,
                "linear_solve",
                "Linear solve of iteration %d: %d Krylov iteration(s), relative residual %.2e "
                "(asked %.1e).",
                iteration,
                solved.iterations,
                solved.residual_norm,
                forcing,
                iteration=iteration,
                linear_iterations=solved.iterations,
                residual_norm=solved.residual_norm,
            )

        iterations += 1
        if profile is not None:
            profile[NEWTON_ITERATIONS] += 1

        update = update_variables(
            workspace=workspace,
            relaxation=relaxation,
            newton_options=newton_options,
        )
        if profile is not None:
            mark = clock.perf_counter_ns()
            profile[UPDATE] += mark - solved.finished
            profile[SWITCHES] += update.switches

        switched_last = update.switches
        memory.switched = update.switches
        switches += update.switches
        maximum_pressure_change = max(maximum_pressure_change, update.maximum_pressure_change)
        maximum_saturation_change = max(
            maximum_saturation_change, update.maximum_saturation_change
        )

    raise AssertionError("unreachable")  # pragma: no cover


def _rings(history: typing.Sequence[Number], latest: Number) -> Boolean:
    """Whether the residual went up and down again: the last value is near the one before last."""
    if len(history) < 2:
        return False
    tolerance = 0.1 * latest
    return abs(latest - history[-2]) < tolerance and abs(latest - history[-1]) > tolerance
