"""
The outcome codes of a linear solve and of the setup of a preconditioner, and what each one means.

Compiled code cannot raise inside a parallel loop, so a kernel returns one of the integer codes
below and the numbers that explain it. The Python side turns a code into a message
(`describe_failure`) and, when every attempt of a solve has failed, into one exception that lists
the attempts in order (`raise_linear_failure`).

This module imports only `numpy` and `bores.errors`, so every kernel module can import it.
"""

import typing

import numpy as np

from bores.errors import BORESError, SimulationError, SolverError
from bores.types import Integer, Number

__all__ = [
    "FAILURES",
    "FIRST_FAILURE_CODE",
    "STATUS_DTYPE",
    "Attempt",
    "Failure",
    "describe_failure",
    "raise_linear_failure",
]

NOT_ATTEMPTED = 0
"""A solver or preconditioner that was not tried."""

CONVERGED = 1
"""A solve that reached its tolerance."""

FIRST_FAILURE_CODE = 10
"""The lowest code that is a failure. Every code below it is an outcome."""

ITERATION_LIMIT = 10
"""The iteration limit was reached before the residual met the target."""

STAGNATED = 11
"""The residual did not halve over a whole window of iterations."""

RESIDUAL_MISMATCH = 12
"""The residual the method tracked met the target, but the residual of the system did not."""

BREAKDOWN = 20
"""A scalar of the method vanished, and the restarts allowed were used up."""

NON_FINITE_VECTOR = 21
"""A vector of the solve, or a norm of it, is not finite."""

NON_FINITE_MATRIX = 30
"""An entry of the matrix is not finite."""

NON_FINITE_RHS = 31
"""An entry of the right-hand side is not finite."""

SINGULAR_BLOCK = 40
"""A diagonal block of the matrix cannot be inverted."""

INVALID_PRESSURE_DIAGONAL = 41
"""The diagonal of the pressure matrix is zero or not finite."""

SINGULAR_COARSE_SYSTEM = 42
"""The coarsest level of the multigrid hierarchy cannot be factored."""

SINGULAR_MATRIX = 50
"""The direct solve found the matrix singular."""

UNEXPECTED_FAILURE = 90
"""A kernel or setup raised where it should not have."""

STATUS_DTYPE = np.int16
"""The type of a status code."""

NOTICE_SINGULAR_BLOCK_REPLACED = 1
"""Notice bit: a diagonal block that cannot be inverted was replaced by the identity."""

NOTICE_PRESSURE_WEIGHT_REPLACED = 2
"""Notice bit: a cell whose pressure weights cannot be found was given weight one."""

NOTICE_COMPLEXITY_LIMIT = 4
"""Notice bit: smoothing stopped on the coarse levels because the operator complexity passed its
limit."""

NOTICE_COARSE_NOT_FACTORED = 8
"""Notice bit: the coarsest level is above the size that is factored, and is swept instead."""

NOTICE_RESTARTED = 16
"""Notice bit: a Krylov method restarted after a breakdown."""

NOTICE_RESIDUAL_REPLACED = 32
"""Notice bit: a Krylov method replaced its tracked residual by the true one."""

DETAIL_COLUMNS = 4
"""How many numbers a failure keeps about itself."""

DETAIL_ITERATIONS = 0
"""Detail column: the iterations made."""

DETAIL_RESIDUAL = 1
"""Detail column: the relative residual reached."""

DETAIL_TARGET = 2
"""Detail column: the relative residual aimed at."""

DETAIL_ROW = 3
"""Detail column: the row or block row at fault, `-1` for none."""

MAXIMUM_LISTED_ATTEMPTS = 12
"""How many attempts the message of a failed solve names."""


class Failure(typing.NamedTuple):
    """What a failure code means: the exception it is raised as, and its message."""

    name: str
    """The code's name, for a list of attempts."""

    exception: type[BORESError]
    """The exception class it is raised as."""

    template: str
    """The message, with the names of the details it is filled with in braces."""


FAILURES: typing.Mapping[int, Failure] = {
    ITERATION_LIMIT: Failure(
        name="ITERATION_LIMIT",
        exception=SolverError,
        template=(
            "did not reach a relative residual of {target:.3g} in {iterations} iterations "
            "(it was {residual:.3g})"
        ),
    ),
    STAGNATED: Failure(
        name="STAGNATED",
        exception=SolverError,
        template=(
            "stopped making progress after {iterations} iterations at a relative residual of "
            "{residual:.3g}, against a target of {target:.3g}"
        ),
    ),
    RESIDUAL_MISMATCH: Failure(
        name="RESIDUAL_MISMATCH",
        exception=SolverError,
        template=(
            "reported convergence, but the residual of the system is {residual:.3g}, against a "
            "target of {target:.3g}"
        ),
    ),
    BREAKDOWN: Failure(
        name="BREAKDOWN",
        exception=SolverError,
        template="broke down after {iterations} iterations and its restarts were used up",
    ),
    NON_FINITE_VECTOR: Failure(
        name="NON_FINITE_VECTOR",
        exception=SolverError,
        template="produced a value that is not finite after {iterations} iterations",
    ),
    NON_FINITE_MATRIX: Failure(
        name="NON_FINITE_MATRIX",
        exception=SolverError,
        template="found an entry of the matrix that is not finite (block row {row})",
    ),
    NON_FINITE_RHS: Failure(
        name="NON_FINITE_RHS",
        exception=SolverError,
        template="found an entry of the right-hand side that is not finite (row {row})",
    ),
    SINGULAR_BLOCK: Failure(
        name="SINGULAR_BLOCK",
        exception=SolverError,
        template="found a diagonal block that cannot be inverted (block row {row})",
    ),
    INVALID_PRESSURE_DIAGONAL: Failure(
        name="INVALID_PRESSURE_DIAGONAL",
        exception=SolverError,
        template="found a pressure matrix whose diagonal is zero or not finite (row {row})",
    ),
    SINGULAR_COARSE_SYSTEM: Failure(
        name="SINGULAR_COARSE_SYSTEM",
        exception=SolverError,
        template="could not factor the coarsest level of the multigrid hierarchy",
    ),
    SINGULAR_MATRIX: Failure(
        name="SINGULAR_MATRIX",
        exception=SolverError,
        template="found the matrix singular",
    ),
    UNEXPECTED_FAILURE: Failure(
        name="UNEXPECTED_FAILURE",
        exception=SolverError,
        template="failed unexpectedly",
    ),
}
"""The meaning of each failure code."""


class Attempt(typing.NamedTuple):
    """One link of the chain of a solve: a solver with a preconditioner, and how it ended."""

    solver: str
    """The solver's name."""

    preconditioner: str | None
    """The preconditioner's name, `None` for the direct solve."""

    code: Integer
    """The status code the attempt ended with."""

    iterations: Integer = 0
    """The iterations it made."""

    residual: Number = float("nan")
    """The relative residual it reached."""

    target: Number = float("nan")
    """The relative residual it aimed at."""

    row: Integer = -1
    """The row at fault, `-1` for none."""


def describe_failure(
    *,
    code: Integer,
    iterations: Integer = 0,
    residual: Number = float("nan"),
    target: Number = float("nan"),
    row: Integer = -1,
) -> str:
    """
    Writes what a failure code means, with the numbers the failure kept.

    :param code: A failure code of `FAILURES`.
    :param iterations: The iterations made.
    :param residual: The relative residual reached.
    :param target: The relative residual aimed at.
    :param row: The row at fault, `-1` for none.
    :returns: The text, without a subject, starting with a verb.
    """
    failure = FAILURES.get(int(code))
    if failure is None:
        return f"ended with the unknown code {int(code)}"
    return failure.template.format(
        iterations=int(iterations), residual=residual, target=target, row=int(row)
    )


def raise_linear_failure(*, attempts: typing.Sequence[Attempt], size: Integer) -> typing.NoReturn:
    """
    Raises the error of a solve whose every attempt failed, listing the attempts in order.

    :param attempts: The attempts made, in order.
    :param size: The number of unknowns of the system.
    :raises SimulationError: Always.
    """
    lines = []
    for attempt in attempts[:MAXIMUM_LISTED_ATTEMPTS]:
        name = (
            attempt.solver
            if attempt.preconditioner is None
            else (f"{attempt.solver} with {attempt.preconditioner}")
        )
        lines.append(
            f"{name} "
            + describe_failure(
                code=attempt.code,
                iterations=attempt.iterations,
                residual=attempt.residual,
                target=attempt.target,
                row=attempt.row,
            )
        )
    more = len(attempts) - MAXIMUM_LISTED_ATTEMPTS
    if more > 0:
        lines.append(f"and {more} more attempts")
    detail = "; ".join(lines) if lines else "no solver was tried"
    raise SimulationError(f"The linear solve of {int(size)} unknowns failed: {detail}.")
