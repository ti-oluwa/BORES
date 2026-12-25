"""The solvers of a linear system."""

import logging
import typing
import warnings

import numpy as np
import numpy.typing as npt
from scipy.sparse import (  # type: ignore[import-untyped]
    bsr_array,
    bsr_matrix,
    csr_array,
    csr_matrix,
)
from scipy.sparse.linalg import (  # type: ignore[import-untyped]
    LinearOperator,
    MatrixRankWarning,
    bicgstab,
    gcrotmk,
    gmres,
    lgmres,
    spsolve,
)

from bores.errors import PreconditionerError, SolverError, ValidationError
from bores.solvers.linear.legacy_preconditioners import (
    build_preconditioner,
    get_square_matrix_shape,
)
from bores.types import Integer, Number, PreconditionerStr, SolverStr

logger = logging.getLogger(__name__)

RESIDUAL_VERIFICATION_FACTOR = 10.0
"""
How much larger than the requested tolerance the true residual `||b - A·x||` of an
iterative solution may be before the solution is rejected. Iterative solvers decide
convergence from internal estimates, which can differ from the true residual, so every
solution reported as converged is checked against the true residual.
"""


SOLVER_NAMES = ("direct", "bicgstab", "gmres", "lgmres", "gcrotmk")
"""The solvers `solve_system` runs, tried in the order given."""


def solve_direct(*, matrix: csr_array | csr_matrix, rhs: npt.NDArray) -> tuple[npt.NDArray, int]:
    """
    Solves the system with a sparse LU.

    :param matrix: The coefficient matrix.
    :param rhs: The right-hand side.
    :returns: The solution and a status, non-zero if the matrix is singular or the solution is
        not finite (a singular matrix gives NaN values, not an exception).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            x = spsolve(matrix.tocsc(), rhs)
        except (MatrixRankWarning, RuntimeError):
            return np.full(np.shape(rhs), np.nan, dtype=np.result_type(rhs, np.float32)), 1

    if not np.all(np.isfinite(x)):
        return x, 1  # type: ignore[return-value]
    return x, 0  # type: ignore[return-value]


def run_solver(
    *,
    name: str,
    matrix: csr_array | csr_matrix,
    rhs: npt.NDArray,
    preconditioner: LinearOperator | None,
    rtol: Number,
    atol: Number,
    maximum_iterations: Integer,
) -> tuple[npt.NDArray, int]:
    """
    Runs one solver of SciPy.

    :param name: One of `SOLVER_NAMES`.
    :param matrix: The coefficient matrix.
    :param rhs: The right-hand side.
    :param preconditioner: The preconditioner, `None` for none. `"direct"` ignores it.
    :param rtol: The relative tolerance.
    :param atol: The absolute tolerance.
    :param maximum_iterations: The iteration limit. `"gmres"`, `"lgmres"` and `"gcrotmk"` count
        restart cycles, each of which performs many inner iterations.
    :returns: The solution and SciPy's status: 0 for converged, positive for not converged,
        negative for a breakdown.
    :raises ValidationError: If the solver is unknown.
    """
    if name == "direct":
        return solve_direct(matrix=matrix, rhs=rhs)
    if name == "bicgstab":
        return bicgstab(  # type: ignore[no-any-return]
            matrix, rhs, M=preconditioner, rtol=rtol, atol=atol, maxiter=int(maximum_iterations)
        )
    if name == "gmres":
        return gmres(  # type: ignore[no-any-return]
            matrix,
            rhs,
            M=preconditioner,  # type: ignore[arg-type]
            rtol=rtol,
            atol=atol,
            maxiter=int(maximum_iterations),
        )
    if name == "lgmres":
        return lgmres(  # type: ignore[no-any-return]
            matrix,
            rhs,
            M=preconditioner,
            rtol=rtol,
            atol=atol,
            maxiter=int(maximum_iterations),
            inner_m=50,
            outer_k=5,
        )
    if name == "gcrotmk":
        return gcrotmk(  # type: ignore[no-any-return]
            matrix,
            rhs,
            M=preconditioner,
            rtol=rtol,
            atol=atol,
            maxiter=int(maximum_iterations),
        )
    raise ValidationError(f"Unknown solver: {name!r}. The solvers are {list(SOLVER_NAMES)}.")


def check_solver_names(solver: SolverStr | typing.Sequence[SolverStr]) -> tuple[str, ...]:
    """
    Returns the solver names of a setting after checking them.

    :param solver: A name or an ordered sequence of names.
    :returns: The names, in the order to try them.
    :raises ValidationError: If a name is unknown, the sequence is empty or it is a set.
    """
    if isinstance(solver, str):
        names: tuple[str, ...] = (solver,)
    elif isinstance(solver, (set, frozenset)):
        raise ValidationError(
            "`solver` must be an ordered sequence, since solvers are tried in order. "
            "Use a list or tuple instead of a set."
        )
    else:
        names = tuple(solver)
        if not names:
            raise ValidationError("`solver` must contain at least one solver.")
    for name in names:
        if name not in SOLVER_NAMES:
            raise ValidationError(
                f"Unknown solver: {name!r}. The solvers are {list(SOLVER_NAMES)}."
            )
    return names


def solve_system(
    matrix: csr_array | csr_matrix,
    rhs: npt.NDArray,
    *,
    maximum_iterations: Integer,
    rtol: Number,
    atol: Number,
    solver: SolverStr | typing.Sequence[SolverStr],
    preconditioner: PreconditionerStr | LinearOperator | None,
    block_size: Integer = 1,
    blocked: bsr_array | bsr_matrix | None = None,
    fallback_to_direct: bool = False,
) -> npt.NDArray:
    """
    Solves the linear system `matrix @ x = rhs` with a solver or a sequence of them, falling back
    to a direct solve.

    A solver is accepted only if it reports convergence, its solution is finite, and the
    true residual `||rhs - matrix @ x||` is within `RESIDUAL_VERIFICATION_FACTOR` times the
    requested tolerance `max(rtol * ||rhs||, atol)`. Otherwise the next solver is tried. The
    preconditioner is built once and shared by all iterative solvers in the sequence.

    :param matrix: Coefficient matrix in CSR format.
    :param rhs: Right-hand side vector.
    :param maximum_iterations: Iteration limit passed to each solver (restart cycles for
        `"gmres"`, `"lgmres"` and `"gcrotmk"`).
    :param rtol: Relative tolerance for convergence.
    :param atol: Absolute tolerance for convergence.
    :param solver: A solver name or an ordered sequence of them (`SOLVER_NAMES`).
    :param preconditioner: A name (`"block_ilu"`, `"block_jacobi"`, `"cpr"`, `"amg"` or
        `"ilu"`), a ready `LinearOperator`, or `None` for none. The `"direct"` solver ignores it.
    :param block_size: The unknowns per cell, for the block preconditioners.
    :param blocked: The matrix in block form, if already in hand, for `"block_ilu"`.
    :param fallback_to_direct: Whether to fall back to a direct solve if all iterative solvers
        fail. Not suitable for large systems, for time and memory.
    :returns: The solution.
    :raises ValidationError: If the inputs are inconsistent or a name is unknown.
    :raises PreconditionerError: If the preconditioner cannot be built.
    :raises SolverError: If every solver fails to produce an acceptable solution.
    """
    names = check_solver_names(solver)
    rhs = np.asarray(rhs)
    number_of_equations = get_square_matrix_shape(matrix)[0]
    if rhs.shape != (number_of_equations,):
        raise ValidationError(
            f"Right-hand side has shape {rhs.shape}, expected {(number_of_equations,)}."
        )
    if not np.all(np.isfinite(rhs)):
        raise ValidationError("Right-hand side contains non-finite values.")

    operator = None
    if any(name != "direct" for name in names):
        try:
            operator = build_preconditioner(
                name=preconditioner, matrix=matrix, block_size=block_size, blocked=blocked
            )
        except ValidationError:
            raise
        except Exception as exc:
            if not fallback_to_direct:
                raise PreconditionerError(f"Error building preconditioner: {exc}") from exc
            logger.warning(f"The preconditioner could not be built ({exc}); solving directly.")
            names = ("direct",)

    rhs_norm = np.linalg.norm(rhs)
    accepted_residual = max(rtol * rhs_norm, atol) * RESIDUAL_VERIFICATION_FACTOR
    for name in names:
        x, info = run_solver(
            name=name,
            matrix=matrix,
            rhs=rhs,
            preconditioner=operator,
            rtol=rtol,
            atol=atol,
            maximum_iterations=maximum_iterations,
        )
        if info > 0:
            logger.warning(
                f"Solver {name!r} did not converge within {maximum_iterations} iterations. Info: {info}"
            )
            continue
        if info < 0:
            logger.warning(f"Solver {name!r} broke down or received illegal input. Info: {info}")
            continue
        if not np.all(np.isfinite(x)):
            logger.warning(f"Solver {name!r} returned a non-finite solution.")
            continue

        residual_norm = np.linalg.norm(rhs - matrix @ x)
        if residual_norm > accepted_residual:
            logger.warning(
                f"Solver {name!r} reported convergence but its true residual "
                f"{residual_norm:.3e} exceeds the accepted residual {accepted_residual:.3e}."
            )
            continue
        return np.ascontiguousarray(x)

    if not fallback_to_direct or all(name == "direct" for name in names):
        raise SolverError("All solvers failed to produce an acceptable solution.")

    logger.info("Falling back to direct solver (spsolve).")
    if number_of_equations > 100000:
        logger.warning(
            f"Direct solver on large system ({number_of_equations:,} DOFs) may be slow and consume excessive "
            f"memory. Consider improving iterative solver settings or preconditioner."
        )

    x, info = solve_direct(matrix=matrix, rhs=rhs)
    if info != 0:
        logger.error("Direct solver failed: the matrix is singular or the solution is not finite.")
        raise SolverError("All iterative solvers and direct solver failed to solve the system.")
    return np.ascontiguousarray(x)
