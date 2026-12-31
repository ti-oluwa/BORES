"""
The operations every Krylov solver is made of: dot products, the product of the system with a vector
and its true residual.
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear.border import Border, add_low_rank_product
from bores.solvers.linear.dense import multiply_blocks
from bores.solvers.linear.workspace import MatrixData
from bores.types import Number

__all__ = [
    "COMPRESSED_BASIS_TOLERANCE",
    "MAXIMUM_REPLACEMENTS",
    "STAGNATION_WINDOW",
    "apply_system",
    "compute_true_residual",
    "dot",
]

COMPRESSED_BASIS_TOLERANCE = 1e-6
"""The tightest relative tolerance for which the Krylov bases of the GMRES family are stored in
single precision. They are most of what these solvers hold, and only their directions need to be
good: the preconditioner, the matrix product, the orthogonalization sums and the residual that
decides convergence stay in double precision (compressed basis GMRES: Aliaga, Anzt, Gruetzmacher,
Quintana-Orti & Tomas, 2023, Compressed basis GMRES on high-performance graphics processing units,
International Journal of High Performance Computing Applications 37(2), 82-100). One cycle of such
a basis cannot reduce the residual by much more than single precision allows, so a tighter
tolerance keeps the bases in double precision, which needs fewer iterations there."""

MAXIMUM_REPLACEMENTS = 2
"""The most times a solve replaces the residual it tracks by the true one and goes on, after the
tracked one met the target and the true one did not."""

STAGNATION_WINDOW = 50
"""The iterations over which the residual must at least halve for a solve to be making progress."""


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def dot(a: npt.NDArray, b: npt.NDArray) -> Number:
    """
    The dot product of two vectors, added in index order.

    :param a: The first vector.
    :param b: The second vector.
    :returns: The sum of the products.
    """
    total = 0.0
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_system(
    block: tuple, matrix: MatrixData, border: Border, x: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes the product of the system with `x`: the blocks, and the low-rank term on top.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param border: The low-rank term, empty for none.
    :param x: The vector.
    :param out: The product, written.
    """
    matrix.counts[0] += 1
    multiply_blocks(
        block=block,
        indptr=matrix.indptr,
        indices=matrix.indices,
        values=matrix.values,
        x=x,
        out=out,
        ranges=matrix.ranges,
    )
    add_low_rank_product(border=border, x=x, out=out)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_true_residual(
    block: tuple,
    matrix: MatrixData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
) -> Number:
    """
    Writes `rhs - A x` into `out`.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The vector.
    :param out: The residual, written.
    :returns: Its norm.
    """
    apply_system(block=block, matrix=matrix, border=border, x=x, out=out)
    for i in range(out.shape[0]):
        out[i] = rhs[i] - out[i]
    return np.sqrt(dot(a=out, b=out))
