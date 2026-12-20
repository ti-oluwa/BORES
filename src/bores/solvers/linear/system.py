"""
The linear system of a Newton iteration, `J dx = -R`, and its solve.

`J` is the block Jacobian in `LinearSystem.block_values` on the pattern of `Topology.pattern`. This
module builds it as a scipy sparse matrix, with the entries the block pattern has no place for
(how a well's cells depend on each other through its bottom-hole pressure and its rates), and
solves it with a solver of the registry in `bores.solvers.linear.registry`. `"direct"` is a sparse
LU: exact, and what every iterative solver is compared with. It fills in badly on large
three-dimensional models. An aquifer's coupling between its cells is still left out.
"""

import functools
import typing

import numpy as np
import scipy.sparse as sparse

from bores.errors import SimulationError, SolverError
from bores.simulation.options import NewtonOptions
from bores.solvers.linear.registry import (
    make_cpr_preconditioner,
    scale_linear_system,
    solve_linear_system,
)
from bores.solvers.wells import get_cross_entries
from bores.solvers.workspace import SolverWorkspace
from bores.types import Integer, Number

__all__ = [
    "LinearSolveResult",
    "build_coupling_matrix",
    "build_jacobian_matrix",
    "solve_linear",
]


class LinearSolveResult(typing.NamedTuple):
    """What a solve of `J dx = -R` reports."""

    residual_norm: Number
    """`|J dx + R|` relative to `|R|`, zero for a zero right-hand side."""

    iterations: Integer
    """Krylov iterations, 0 for a direct solve and for a solver that does not report them."""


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


def build_coupling_matrix(*, workspace: SolverWorkspace) -> sparse.csr_array | None:
    """
    Builds what the block pattern has no place for: how the equations of a well's cells depend on
    the unknowns of its other cells.

    :param workspace: The solver workspace, assembled.
    :returns: The `(n_rows * n_variables)` square matrix, or `None` if there is nothing to add.
    """
    terms = workspace.wells
    if terms is None:
        return None

    rows, columns, values = get_cross_entries(terms=terms)
    if values.size == 0:
        return None
    n = workspace.state.x.size
    return sparse.coo_array((values, (rows, columns)), shape=(n, n)).tocsr()


def solve_linear(
    *, workspace: SolverWorkspace, newton_options: NewtonOptions
) -> LinearSolveResult:
    """
    Solves `J dx = -R` with the solver the options name, into `system.update`.

    The solver is any of the registry (`"direct"` is a sparse LU), run on the Jacobian with the
    wells' cross entries and, if iterative, preconditioned by `newton_options.linear_preconditioner` (CPR is built for the block size of
    the system). If all of them fail and `fallback_to_direct` is set, the iteration is solved
    directly.

    :param workspace: The solver workspace, assembled.
    :param newton_options: The Newton settings, which carry the linear solver settings.
    :returns: The relative residual and the number of Krylov iterations of the solve.
    :raises SimulationError: If the system cannot be solved.
    """
    system = workspace.system
    matrix = build_jacobian_matrix(workspace=workspace).tocsr()
    coupling = build_coupling_matrix(workspace=workspace)
    if coupling is not None:
        matrix = matrix + coupling

    matrix = sparse.csr_array(matrix)
    rhs = -system.residual.ravel()
    preconditioner = newton_options.linear_preconditioner
    if preconditioner == "cpr":
        preconditioner = functools.partial(  # type: ignore[assignment]
            make_cpr_preconditioner, n_variables_per_cell=system.update.shape[1]
        )

    solver = newton_options.linear_solver
    if isinstance(solver, str) and solver == "auto":
        solver = (
            "direct"
            if matrix.shape[0] <= newton_options.direct_solve_row_limit
            else ("bicgstab", "gmres")
        )

    system_matrix, system_rhs, column_scale = matrix, rhs, None
    if newton_options.linear_scaling is not None:
        system_matrix, system_rhs, column_scale = scale_linear_system(
            matrix, rhs, methods=newton_options.linear_scaling
        )
    try:
        solution, _ = solve_linear_system(
            system_matrix,
            system_rhs,
            maximum_iterations=int(newton_options.maximum_linear_iterations),
            rtol=float(newton_options.linear_tolerance),
            atol=float(newton_options.linear_tolerance * np.linalg.norm(system_rhs)),
            solver=solver,
            preconditioner=preconditioner,
            fallback_to_direct=bool(newton_options.fallback_to_direct),
        )
    except SolverError as exc:
        raise SimulationError(f"The iterative linear solve failed: {exc}") from exc

    if column_scale is not None:
        solution = solution * column_scale
    if not np.all(np.isfinite(solution)):
        raise SimulationError("The linear solve returned a value that is not finite.")

    system.update[:] = solution.reshape(system.update.shape)
    norm = np.linalg.norm(rhs)
    residual = np.linalg.norm(matrix @ solution - rhs)
    return LinearSolveResult(residual_norm=residual / norm if norm > 0.0 else 0.0, iterations=0)  # type: ignore[arg-type]
