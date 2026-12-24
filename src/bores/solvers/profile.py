"""
The phases a solve is timed in and its counters, as indices into a preallocated list of integers.

A solve attempt writes its readings into one such list (`new_profile`), indexed by the constants
below: nanoseconds for a phase, a count for a counter. The run adds the list to a total with
`add_attempt`, so a total is one list of the same length however long the run is. Nothing is allocated, formatted or logged to
record a reading: a reading is a `time.perf_counter_ns()` call at a boundary between two phases,
and the nanoseconds between two readings are added to the phase that ended.
"""

import typing

from bores.types import Integer

__all__ = [
    "ASSEMBLY",
    "ATTEMPTS",
    "CONTROL",
    "CONVERGENCE",
    "LINEARIZATIONS",
    "LINEAR_ITERATIONS",
    "LINEAR_SETUP",
    "LINEAR_SOLVE",
    "NANOSECONDS",
    "NEWTON_ITERATIONS",
    "NUMBER_OF_ENTRIES",
    "NUMBER_OF_PHASES",
    "NUMBER_OF_SOLVER_PHASES",
    "OUTPUT",
    "SCHEDULE",
    "STEP_BOUNDARY",
    "SWITCHES",
    "UPDATE",
    "WELLS",
    "add_attempt",
    "new_profile",
]

ASSEMBLY = 0
"""Evaluating the properties of the cells at the iterate, and assembling the accumulation and flow
terms of the residual and Jacobian from them, with the boundary conditions and the quiescent
source. The evaluation of the properties is part of it, as it is not timed apart."""

WELLS = 1
"""Resolving the wells at the iterate and adding their terms to the residual and Jacobian."""

CONVERGENCE = 2
"""Measuring the residual against the tolerances, and judging the iteration (stagnation,
relaxation, the release of held upwind directions)."""

LINEAR_SETUP = 3
"""Building the block matrix of the linear system from the Jacobian, with its scaling. The
preconditioner is factored inside the compiled solve and is part of `LINEAR_SOLVE`."""

LINEAR_SOLVE = 4
"""Factoring the preconditioner and iterating the linear system to its tolerance, with the check of
the solution against the residual, and the unscaling of the solution."""

UPDATE = 5
"""Applying the solution of the linear system to the unknowns, with the limits on the update and
the switches of primary variable."""

STEP_BOUNDARY = 6
"""What a step does once outside its iterations: recording the state it starts from, evaluating the
start when needed, and committing the accepted state or restoring the step's start."""

NUMBER_OF_SOLVER_PHASES = 7
"""The phases the solver times, which are the first in the list. A step report carries these."""

CONTROL = 7
"""The run loop's decisions on a step: proposing its size, accepting or cutting it through the
timer, and keeping the totals."""

SCHEDULE = 8
"""Advancing the schedule: the actions and the summary vectors recorded after a step."""

OUTPUT = 9
"""Building the step report and the states, evaluating the metrics and telling the observers.
The time the caller holds the run between two yields is not the run's, so it is left out."""

NUMBER_OF_PHASES = 10
"""The phases that are timed. A run's wall time not in any is untimed."""

LINEARIZATIONS = NUMBER_OF_PHASES
"""Assemblies of the residual and Jacobian."""

NEWTON_ITERATIONS = NUMBER_OF_PHASES + 1
"""Newton iterations, each of which solved a linear system."""

LINEAR_ITERATIONS = NUMBER_OF_PHASES + 2
"""Iterations of the linear solvers (restart cycles of the restarted Krylov solvers)."""

SWITCHES = NUMBER_OF_PHASES + 3
"""Cells that changed their primary variable."""

ATTEMPTS = NUMBER_OF_PHASES + 4
"""Solve attempts: the accepted steps in `RunProfile.accepted`, the cut attempts in
`RunProfile.wasted`."""

NUMBER_OF_ENTRIES = NUMBER_OF_PHASES + 5
"""The length of a profile: the phases, then the counters."""

NANOSECONDS = 1e-9
"""Seconds in a nanosecond."""


def new_profile() -> list[Integer]:
    """
    A profile with every phase and counter at zero.

    :returns: A list of `NUMBER_OF_ENTRIES` zeros: the phases in nanoseconds, then the counters.
    """
    return [0] * NUMBER_OF_ENTRIES


def add_attempt(*, total: list[Integer], profile: typing.Sequence[Integer]) -> None:
    """
    Adds the profile of one solve attempt to a total.

    :param total: The sum so far, as `new_profile` makes it. It is added to in place.
    :param profile: The attempt's profile.
    """
    for index in range(NUMBER_OF_SOLVER_PHASES):
        total[index] += profile[index]
    for index in range(NUMBER_OF_PHASES, NUMBER_OF_ENTRIES):
        total[index] += profile[index]
    total[ATTEMPTS] += 1
