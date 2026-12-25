"""
The Krylov solvers of the compiled path, behind one entry point.

A solver writes its solution into a vector of the workspace and returns a status code, the
iterations made, the true relative residual it ended with and notice bits. Nothing in a kernel
raises: a breakdown, a value that is not finite and a method that makes no progress are codes, which
the caller turns into the next attempt of its chain.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.solvers.linear.border import Border
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.solvers.bicgstab import solve_bicgstab
from bores.solvers.linear.solvers.gmres import GMRES_RESTART, solve_gmres
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Integer, Number

__all__ = ["KrylovResult", "solve_with_krylov"]


class KrylovResult(typing.NamedTuple):
    """What a Krylov solve returns."""

    solution: npt.NDArray[np.float64]
    """The solution, in a vector of the workspace that the next solve overwrites."""

    code: Integer
    """`CONVERGED`, or a failure code of `status`."""

    iterations: Integer
    """The BiCGSTAB iterations or GMRES steps made."""

    residual: Number
    """`|b - A x|` relative to `|b|`, computed from the solution, `NaN` if it could not be."""

    notices: Integer
    """The notice bits of `status` the solve set."""


def solve_with_krylov(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray[np.float64],
    solver: str,
    tolerance: Number,
    maximum_iterations: Integer,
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
    :param maximum_iterations: The most iterations (BiCGSTAB) or steps (GMRES) to make.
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
            work=workspace.get_array(name="bicgstab_vectors", shape=(9, n)),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
        )
    else:
        code, iterations, residual, notices = solve_gmres(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="gmres_vectors", shape=(3, n)),
            basis=workspace.get_array(name="gmres_basis", shape=(GMRES_RESTART + 1, n)),
            hessenberg=workspace.get_array(
                name="gmres_hessenberg", shape=(GMRES_RESTART + 1, GMRES_RESTART)
            ),
            rotations=workspace.get_array(name="gmres_rotations", shape=(4, GMRES_RESTART + 1)),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
        )
    return KrylovResult(
        solution=solution,
        code=int(code),
        iterations=int(iterations),
        residual=float(residual),
        notices=int(notices),
    )
