"""A BiCGSTAB solve with block ILU(0) written as one compiled function, for small systems."""

import numba
import numpy as np
import numpy.typing as npt
from scipy.sparse import bsr_array, bsr_matrix

from bores.solvers.linear.registry import factorize_block_ilu0_3x3, solve_block_ilu0_3x3
from bores.types import Integer, Number


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_blocks_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes the product of a block sparse row matrix of 3x3 blocks and `x` into `out`.

    :param indptr: Shape `(n_block_rows + 1,)` row pointers.
    :param indices: Shape `(n_blocks,)` block columns.
    :param data: Shape `(n_blocks, 3, 3)` the blocks.
    :param x: Shape `(3 * n_block_rows,)` the vector.
    :param out: Shape `(3 * n_block_rows,)` the product, written.
    """
    for row in range(indptr.shape[0] - 1):
        first = 0.0
        second = 0.0
        third = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            column = 3 * indices[entry]
            u = x[column]
            v = x[column + 1]
            w = x[column + 2]
            first += data[entry, 0, 0] * u + data[entry, 0, 1] * v + data[entry, 0, 2] * w
            second += data[entry, 1, 0] * u + data[entry, 1, 1] * v + data[entry, 1, 2] * w
            third += data[entry, 2, 0] * u + data[entry, 2, 1] * v + data[entry, 2, 2] * w
        out[3 * row] = first
        out[3 * row + 1] = second
        out[3 * row + 2] = third


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_bicgstab_block_ilu_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    rhs: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
) -> tuple[npt.NDArray, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned BiCGSTAB with the block ILU(0) of `A`, for a matrix
    of 3x3 blocks.

    :param indptr: Row pointers of `A` as blocks, columns sorted within a row.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`, left unchanged.
    :param rhs: Shape `(3 * n_block_rows,)` right-hand side.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :returns: The solution and the iterations made, or `-1` iterations if the method broke down,
        went non-finite or did not reach the tolerance.
    """
    n = rhs.shape[0]
    factors = data.copy()
    inverses = np.zeros((n // 3, 3, 3))
    factorize_block_ilu0_3x3(
        indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses
    )

    x = np.zeros(n)
    r = rhs.copy()
    shadow = r.copy()
    p = np.zeros(n)
    v = np.zeros(n)
    y = np.empty(n)
    z = np.empty(n)
    t = np.empty(n)
    rho = 1.0
    alpha = 1.0
    omega = 1.0
    target = tolerance * np.sqrt((rhs * rhs).sum())
    if not np.isfinite(target):
        return x, -1
    if np.sqrt((r * r).sum()) <= target:
        return x, 0

    for iteration in range(maximum_iterations):
        new_rho = (shadow * r).sum()
        if new_rho == 0.0 or omega == 0.0 or not np.isfinite(new_rho):
            return x, -1

        beta = new_rho / rho * alpha / omega
        rho = new_rho
        for i in range(n):
            p[i] = r[i] + beta * (p[i] - omega * v[i])

        solve_block_ilu0_3x3(
            indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses, rhs=p, out=y
        )
        multiply_blocks_3x3(indptr=indptr, indices=indices, data=data, x=y, out=v)
        denominator = (shadow * v).sum()
        if denominator == 0.0 or not np.isfinite(denominator):
            return x, -1

        alpha = rho / denominator
        for i in range(n):
            r[i] -= alpha * v[i]

        solve_block_ilu0_3x3(
            indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses, rhs=r, out=z
        )
        multiply_blocks_3x3(indptr=indptr, indices=indices, data=data, x=z, out=t)
        t_dot_t = (t * t).sum()
        if t_dot_t == 0.0 or not np.isfinite(t_dot_t):
            return x, -1

        omega = (t * r).sum() / t_dot_t
        for i in range(n):
            x[i] += alpha * y[i] + omega * z[i]
            r[i] -= omega * t[i]

        norm = np.sqrt((r * r).sum())
        if not np.isfinite(norm):
            return x, -1
        if norm <= target:
            return x, iteration + 1
    return x, -1


def solve_small_system(
    *,
    blocked: bsr_array | bsr_matrix,
    rhs: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
) -> npt.NDArray | None:
    """
    Solves a system of 3x3 blocks with the compiled BiCGSTAB and block ILU(0).

    :param blocked: The matrix as blocks of three. Its column indices are sorted in place.
    :param rhs: Shape `(blocked.shape[0],)` right-hand side.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :returns: The solution, or `None` if the solve broke down or did not converge, which the caller
        should then solve another way.
    """
    blocked.sort_indices()
    solution, iterations = solve_bicgstab_block_ilu_3x3(
        indptr=blocked.indptr.astype(np.int64),
        indices=blocked.indices.astype(np.int64),
        data=np.ascontiguousarray(blocked.data, dtype=np.float64),
        rhs=np.ascontiguousarray(rhs, dtype=np.float64),
        tolerance=float(tolerance),
        maximum_iterations=int(maximum_iterations),
    )
    if iterations < 0 or not np.all(np.isfinite(solution)):
        return None
    return solution
