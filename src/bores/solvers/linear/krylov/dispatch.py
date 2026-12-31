"""
The Krylov solvers of the compiled path, behind one entry point.

A solver writes its solution into a vector of the workspace and returns a status code, the
iterations made, the true relative residual it ended with and notice bits. Nothing in a kernel
raises: a breakdown, a value that is not finite and a method that makes no progress are codes, which
the caller turns into the next attempt of its chain.

References:
    van der Vorst, H. A. (1992). Bi-CGSTAB: a fast and smoothly converging variant of Bi-CG for the
        solution of nonsymmetric linear systems. SIAM Journal on Scientific and Statistical
        Computing 13(2), 631-644.
    Saad, Y. and Schultz, M. H. (1986). GMRES: a generalized minimal residual algorithm for solving
        nonsymmetric linear systems. SIAM Journal on Scientific and Statistical Computing 7(3),
        856-869.

The solvers are `solve_bicgstab` (van der Vorst, 1992) and `solve_gmres` (Saad and Schultz, 1986),
both right-preconditioned; the restart length of GMRES and the breakdown and stagnation handling
are set in their own modules.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.solvers.linear.border import Border
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.solvers.bicgstab import (
    BiCGSTABParameters,
    get_bicgstab_parameters,
    solve_bicgstab,
)
from bores.solvers.linear.solvers.gmres import (
    GMRESParameters,
    get_gmres_parameters,
    solve_gmres,
)
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Integer, Number

__all__ = ["DEFAULT_PARAMETERS", "KrylovResult", "krylov_solve"]

DEFAULT_PARAMETERS: typing.Mapping[str, BiCGSTABParameters | GMRESParameters] = {
    "bicgstab": get_bicgstab_parameters(),
    "gmres": get_gmres_parameters(),
}
"""The parameters of each solver made with the constants of its module."""


class KrylovResult(typing.NamedTuple):
    """What a Krylov solve returns."""

    solution: npt.NDArray[np.float64]
    """The solution, in a vector of the workspace that the next solve overwrites."""

    code: Integer
    """`CONVERGED`, or a failure code of `status`."""

    iterations: Integer
    """The BiCGSTAB iterations made, or the GMRES steps over all its cycles."""

    residual: Number
    """`|b - A x|` relative to `|b|`, computed from the solution, `NaN` if it could not be."""

    notices: Integer
    """The notice bits of `status` the solve set."""


def krylov_solve(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray[np.float64],
    solver: str,
    tolerance: Number,
    maximum_iterations: Integer,
    parameters: BiCGSTABParameters | GMRESParameters,
) -> KrylovResult:
    """
    Solves a system with a Krylov solver and a set-up preconditioner, in the workspace's arrays.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side, `n_unknowns` float64 values.
    :param solver: `"bicgstab"` or `"gmres"`.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most BiCGSTAB iterations to make, or the most GMRES restart
        cycles, each of at most `restart` steps, so a GMRES solve makes at most
        `maximum_iterations * restart` steps.
    :param parameters: The tunables of the solver, `BiCGSTABParameters` or `GMRESParameters`
        to match `solver`.
    :returns: The solution, in a vector of the workspace, and how the solve ended.
    """
    n = workspace.n_unknowns
    solution = workspace.get_vector("solution")
    if solver == "bicgstab":
        code, iterations, residual, notices = solve_bicgstab(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="bicgstab_vectors", shape=(9, n)),  # type: ignore[arg-type]
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
            parameters=parameters,  # type: ignore[arg-type]
        )
    else:
        gmres_parameters = parameters
        restart = gmres_parameters.restart  # type: ignore[attr-defined]
        step_limit = int(maximum_iterations) * int(restart)
        code, iterations, residual, notices = solve_gmres(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="gmres_vectors", shape=(3, n)),  # type: ignore[arg-type]
            basis=workspace.get_array(name="gmres_basis", shape=(restart + 1, n)),  # type: ignore[arg-type]
            hessenberg=workspace.get_array(name="gmres_hessenberg", shape=(restart + 1, restart)),
            rotations=workspace.get_array(name="gmres_rotations", shape=(4, restart + 1)),
            tolerance=float(tolerance),
            maximum_iterations=step_limit,
            parameters=gmres_parameters,  # type: ignore[arg-type]
        )
    return KrylovResult(
        solution=solution,
        code=int(code),
        iterations=int(iterations),
        residual=float(residual),
        notices=int(notices),
    )
