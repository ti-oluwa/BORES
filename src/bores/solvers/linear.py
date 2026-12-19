"""
The linear system of a Newton iteration, `J dx = -R`, and a direct solve of it.

`J` is the block Jacobian in `LinearSystem.block_values` on the pattern of `Topology.pattern`. This
module builds it as a scipy block sparse matrix and solves it with a sparse LU factorization. That
is exact, and it is the reference every iterative solver (CPR with AMG, block ILU(0) with GMRES,
Phase 3.1 proper) is compared with. It fills in badly on large three-dimensional models.

What the blocks leave out (the other cells of a well, the bottom-hole pressure response of a rate
control, an aquifer's coupling between its cells) is not in the matrix either, so a Newton step
from this solve is the step of that Jacobian.
"""

import typing

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

from bores.errors import SimulationError
from bores.solvers.workspace import SolverWorkspace
from bores.types import Integer

__all__ = ["LinearSolveResult", "build_jacobian_matrix", "solve_direct"]


class LinearSolveResult(typing.NamedTuple):
    """What a solve of `J dx = -R` reports."""

    residual_norm: float
    """`|J dx + R|` relative to `|R|`, zero for a zero right-hand side."""

    iterations: Integer
    """Krylov iterations, 0 for a direct solve."""


def build_jacobian_matrix(*, workspace: SolverWorkspace) -> sparse.bsr_array:
    """
    Builds the block Jacobian as a scipy block sparse row matrix, sharing no memory with the
    workspace.

    :param workspace: The solver workspace, assembled.
    :returns: The `(n_rows * n_variables)` square matrix.
    """
    pattern = workspace.topology.pattern
    blocks = workspace.system.block_values
    size = blocks.shape[1]
    n = workspace.state.x.shape[0] * size
    return sparse.bsr_array(
        (blocks.copy(), pattern.indices.copy(), pattern.indptr.copy()), shape=(n, n)
    )


def solve_direct(*, workspace: SolverWorkspace) -> LinearSolveResult:
    """
    Solves `J dx = -R` by sparse LU and writes `dx` to `workspace.system.update`.

    :param workspace: The solver workspace, assembled.
    :returns: The relative residual of the solve.
    :raises SimulationError: If the matrix is singular or the solution is not finite.
    """
    system = workspace.system
    matrix = build_jacobian_matrix(workspace=workspace).tocsc()
    rhs = -system.residual.ravel()
    try:
        solution = sparse_linalg.splu(matrix).solve(rhs)
    except RuntimeError as exc:
        raise SimulationError("The Jacobian is singular.") from exc
    if not np.all(np.isfinite(solution)):
        raise SimulationError("The linear solve returned a value that is not finite.")
    system.update[:] = solution.reshape(system.update.shape)
    norm = np.linalg.norm(rhs)
    residual = np.linalg.norm(matrix @ solution - rhs)
    return LinearSolveResult(residual_norm=residual / norm if norm > 0.0 else 0.0, iterations=0)  # type: ignore[arg-type]
