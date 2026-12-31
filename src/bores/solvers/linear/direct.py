"""
The direct solve: a sparse LU of the whole system. It is the only module of the linear solver that
uses SciPy's sparse solvers.

Method: the sparse direct solver of SciPy (`spsolve`), used only when every Krylov attempt fails
and the system is small.
"""

import numpy as np
import numpy.typing as npt
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

from bores.errors import SolverError

__all__ = ["sparse_solve"]


def sparse_solve(
    *, matrix: sparse.csr_array | sparse.bsr_array, rhs: npt.NDArray
) -> npt.NDArray[np.float64]:
    """
    Solves a sparse system by LU.

    :param matrix: The square matrix.
    :param rhs: The right-hand side.
    :returns: The solution.
    :raises SolverError: If the matrix is singular or the solution is not finite.
    """
    csc = sparse.csc_array(matrix.tocsc())
    csc.eliminate_zeros()
    try:
        solution = sparse_linalg.spsolve(csc, rhs)
    except RuntimeError as exc:
        raise SolverError(f"The direct solve failed: {exc}") from exc
    solution = np.asarray(solution, dtype=np.float64)
    if not np.all(np.isfinite(solution)):
        raise SolverError(
            "The direct solve gave a value that is not finite: the matrix is singular."
        )
    return solution
