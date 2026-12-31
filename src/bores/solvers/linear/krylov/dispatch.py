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
    Saad, Y. (1993). A flexible inner-outer preconditioned GMRES algorithm. SIAM Journal on
        Scientific Computing 14(2), 461-469.
    de Sturler, E. (1999). Truncation strategies for optimal Krylov subspace methods. SIAM Journal
        on Numerical Analysis 36(3), 864-889.
    van Gijzen, M. B. and Sonneveld, P. (2011). Algorithm 913: an elegant IDR(s) variant that
        efficiently exploits biorthogonality properties. ACM Transactions on Mathematical Software
        38(1), 5:1-5:19.

The solvers, all right-preconditioned, are `solve_bicgstab` (van der Vorst, 1992), `solve_gmres`
(Saad and Schultz, 1986), `solve_fgmres` (Saad, 1993), `solve_gcrot` (de Sturler, 1999) and
`solve_idrs` (van Gijzen and Sonneveld, 2011). The restart lengths and the breakdown and
stagnation handling are set in their own modules.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.border import Border
from bores.solvers.linear.krylov.bicgstab import (
    BiCGSTABParameters,
    get_bicgstab_parameters,
    solve_bicgstab,
)
from bores.solvers.linear.krylov.fgmres import (
    FGMRESParameters,
    get_fgmres_parameters,
    solve_fgmres,
)
from bores.solvers.linear.krylov.gcrot import (
    GCROTParameters,
    get_gcrot_parameters,
    solve_gcrot,
)
from bores.solvers.linear.krylov.gmres import (
    GMRESParameters,
    get_gmres_parameters,
    solve_gmres,
)
from bores.solvers.linear.krylov.idrs import (
    IDRSParameters,
    build_shadow_vectors,
    get_idrs_parameters,
    solve_idrs,
)
from bores.solvers.linear.krylov.matvec import COMPRESSED_BASIS_TOLERANCE
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Boolean, Integer, Number

__all__ = ["DEFAULT_PARAMETERS", "KrylovResult", "krylov_solve"]

SolverParameters = (
    BiCGSTABParameters | FGMRESParameters | GCROTParameters | GMRESParameters | IDRSParameters
)
"""The parameters of any Krylov solver."""

DEFAULT_PARAMETERS: typing.Mapping[str, SolverParameters] = {
    "bicgstab": get_bicgstab_parameters(),
    "fgmres": get_fgmres_parameters(),
    "gcrot": get_gcrot_parameters(),
    "gmres": get_gmres_parameters(),
    "idrs": get_idrs_parameters(),
}
"""The parameters of each solver made with the constants of its module."""


class KrylovResult(typing.NamedTuple):
    """What a Krylov solve returns."""

    solution: npt.NDArray[np.float64]
    """The solution, in a vector of the workspace that the next solve overwrites."""

    code: Integer
    """`CONVERGED`, or a failure code of `status`."""

    iterations: Integer
    """The iterations made. A BiCGSTAB iteration holds two products and two preconditioner
    applications. A step of GMRES, FGMRES or GCROT, over all the cycles, and an iteration of
    IDR(s) hold one of each."""

    residual: Number
    """`|b - A x|` relative to `|b|`, computed from the solution, `NaN` if it could not be."""

    notices: Integer
    """The notice bits of `status` the solve set."""

    products: Integer = 0
    """The products of the system with a vector the solve made: those of the iterations, of each
    true residual and of bringing kept pairs up to date."""

    applications: Integer = 0
    """The preconditioner applications the solve made: those of the iterations and, for GMRES, the
    one that ends each cycle."""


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
    parameters: SolverParameters,
    recycled: Boolean = False,
) -> KrylovResult:
    """
    Solves a system with a Krylov solver and a set-up preconditioner, in the workspace's arrays.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side, `n_unknowns` float64 values.
    :param solver: A key of `DEFAULT_PARAMETERS`.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most BiCGSTAB iterations to make (twice as many IDR(s)
        iterations, which hold one product each), or the most GMRES, FGMRES or GCROT restart
        cycles, each of at most `restart` steps, so such a solve makes at most
        `maximum_iterations * restart` steps.
    :param parameters: The tunables of the solver, of the class that matches `solver`.
    :param recycled: Whether `"gcrot"` starts from the pairs its last solve on this workspace
        kept. The other solvers do not read it.
    :returns: The solution, in a vector of the workspace, and how the solve ended.
    """
    n = workspace.n_unknowns
    products_before, applications_before = matrix.counts
    solution = workspace.get_vector("solution")
    basis_dtype = np.float32 if tolerance >= COMPRESSED_BASIS_TOLERANCE else np.float64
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
    elif solver == "fgmres":
        restart = parameters.restart  # type: ignore[union-attr]
        code, iterations, residual, notices = solve_fgmres(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="fgmres_vectors", shape=(3, n)),  # type: ignore[arg-type]
            basis=workspace.get_array(
                name="fgmres_basis",
                shape=(restart + 1, n),  # type: ignore[arg-type]
                dtype=basis_dtype,
            ),
            preconditioned=workspace.get_array(
                name="fgmres_preconditioned",
                shape=(restart, n),  # type: ignore[arg-type]
                dtype=basis_dtype,
            ),
            hessenberg=workspace.get_array(name="fgmres_hessenberg", shape=(restart + 1, restart)),
            rotations=workspace.get_array(name="fgmres_rotations", shape=(4, restart + 1)),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations) * int(restart),
            parameters=parameters,  # type: ignore[arg-type]
        )
    elif solver == "gcrot":
        restart = int(parameters.restart)  # type: ignore[union-attr]
        recycle = int(parameters.recycle)  # type: ignore[union-attr]
        code, iterations, residual, notices = solve_gcrot(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="gcrot_vectors", shape=(6, n)),  # type: ignore[arg-type]
            basis=workspace.get_array(
                name="gcrot_basis",
                shape=(restart + 1, n),  # type: ignore[arg-type]
                dtype=basis_dtype,
            ),
            preconditioned=workspace.get_array(
                name="gcrot_preconditioned",
                shape=(restart, n),  # type: ignore[arg-type]
                dtype=basis_dtype,
            ),
            products=workspace.get_array(name="gcrot_products", shape=(recycle, n)),  # type: ignore[arg-type]
            directions=workspace.get_array(name="gcrot_directions", shape=(recycle, n)),  # type: ignore[arg-type]
            projections=workspace.get_array(name="gcrot_projections", shape=(recycle, restart)),
            hessenberg=workspace.get_array(name="gcrot_hessenberg", shape=(restart + 1, restart)),
            rotations=workspace.get_array(name="gcrot_rotations", shape=(5, restart + 1)),
            state=workspace.get_array(name="gcrot_state", shape=(2,), dtype=np.int64),
            recycled=bool(recycled),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations) * restart,
            parameters=parameters,  # type: ignore[arg-type]
        )
    elif solver == "idrs":
        shadows = int(parameters.shadows)  # type: ignore[union-attr]
        known = workspace.arrays.get("idrs_shadows")
        shadow = workspace.get_array(name="idrs_shadows", shape=(shadows, n))  # type: ignore[arg-type]
        if shadow is not known:
            build_shadow_vectors(out=shadow)

        code, iterations, residual, notices = solve_idrs(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="idrs_vectors", shape=(4, n)),  # type: ignore[arg-type]
            shadows=shadow,  # type: ignore[arg-type]
            images=workspace.get_array(name="idrs_images", shape=(shadows, n)),  # type: ignore[arg-type]
            directions=workspace.get_array(name="idrs_directions", shape=(shadows, n)),  # type: ignore[arg-type]
            small=workspace.get_array(name="idrs_small", shape=(shadows + 2, shadows)),
            tolerance=float(tolerance),
            maximum_iterations=2 * int(maximum_iterations),
            parameters=parameters,  # type: ignore[arg-type]
        )
    elif solver == "gmres":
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
            basis=workspace.get_array(
                name="gmres_basis",
                shape=(restart + 1, n),  # type: ignore[arg-type]
                dtype=basis_dtype,
            ),
            hessenberg=workspace.get_array(name="gmres_hessenberg", shape=(restart + 1, restart)),
            rotations=workspace.get_array(name="gmres_rotations", shape=(4, restart + 1)),
            tolerance=float(tolerance),
            maximum_iterations=step_limit,
            parameters=gmres_parameters,  # type: ignore[arg-type]
        )
    else:
        raise ValidationError(
            f"There is no Krylov solver {solver!r}: they are {sorted(DEFAULT_PARAMETERS)}."
        )
    return KrylovResult(
        solution=solution,
        code=int(code),
        iterations=int(iterations),
        residual=float(residual),
        notices=int(notices),
        products=int(matrix.counts[0] - products_before),
        applications=int(matrix.counts[1] - applications_before),
    )
