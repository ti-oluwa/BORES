"""Compiled kernels on the small dense blocks of a block sparse matrix."""

import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt

from bores.types import Boolean


@numba.njit(cache=True, error_model="numpy")
def gather_diagonal_blocks(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    block_size: int,
    blocks: npt.NDArray,
) -> None:
    """Adds the entries of a CSR matrix that lie inside its diagonal blocks to `blocks`."""
    for row in range(indptr.shape[0] - 1):
        block_index = row // block_size
        first_column = block_index * block_size
        for position in range(indptr[row], indptr[row + 1]):
            column = indices[position]
            if first_column <= column < first_column + block_size:
                blocks[block_index, row - first_column, column - first_column] += data[position]


@numba.njit(cache=True, parallel=True, error_model="numpy")
def invert_small_blocks(
    blocks: npt.NDArray,
    inverses: npt.NDArray,
    failed: npt.NDArray,
) -> None:
    """
    Inverts each small dense block by Gauss-Jordan elimination with partial pivoting.

    A block is marked in `failed` when a pivot is not larger than the floating point
    round-off of the block, which includes blocks with non-finite entries, and when its
    inverse is not finite. The inverse of a failed block is not meaningful.
    """
    number_of_blocks, size, _ = blocks.shape
    unit_roundoff = 2.220446049250313e-16
    for block_index in numba.prange(number_of_blocks):
        work = np.zeros((size, 2 * size))
        largest = 0.0
        for i in range(size):
            for j in range(size):
                work[i, j] = blocks[block_index, i, j]
                magnitude = abs(work[i, j])
                if magnitude > largest:
                    largest = magnitude
            work[i, size + i] = 1.0
        tolerance = unit_roundoff * size * largest

        valid = True
        for column in range(size):
            pivot_row = column
            pivot_magnitude = abs(work[column, column])
            for row in range(column + 1, size):
                if abs(work[row, column]) > pivot_magnitude:
                    pivot_row = row
                    pivot_magnitude = abs(work[row, column])
            if not pivot_magnitude > tolerance:
                valid = False
                break

            if pivot_row != column:
                for j in range(2 * size):
                    swapped = work[column, j]
                    work[column, j] = work[pivot_row, j]
                    work[pivot_row, j] = swapped

            pivot = work[column, column]
            for j in range(2 * size):
                work[column, j] /= pivot
            for row in range(size):
                if row != column:
                    factor = work[row, column]
                    for j in range(2 * size):
                        work[row, j] -= factor * work[column, j]

        if valid:
            for i in range(size):
                for j in range(size):
                    inverses[block_index, i, j] = work[i, size + j]
                    if not np.isfinite(work[i, size + j]):
                        valid = False
        failed[block_index] = not valid


@numba.njit(cache=True, parallel=True, error_model="numpy")
def multiply_block_diagonal(
    inverses: npt.NDArray,
    vector: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """Multiplies `vector` by a block diagonal matrix, treating entries past its end as zero."""
    number_of_blocks, size, _ = inverses.shape
    n = vector.shape[0]
    for block_index in numba.prange(number_of_blocks):
        first = block_index * size
        for i in range(size):
            row = first + i
            if row >= n:
                continue
            total = 0.0
            for j in range(size):
                column = first + j
                if column >= n:
                    continue
                total += inverses[block_index, i, j] * vector[column]
            out[row] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_small_block(block: npt.NDArray, out: npt.NDArray) -> None:
    """Writes the inverse of a small square `block` into `out` by Gauss-Jordan with pivoting."""
    n = block.shape[0]
    work = block.copy()
    for i in range(n):
        for j in range(n):
            out[i, j] = 1.0 if i == j else 0.0

    for column in range(n):
        pivot = column
        for row in range(column + 1, n):
            if abs(work[row, column]) > abs(work[pivot, column]):
                pivot = row

        if work[pivot, column] == 0.0:
            work[column, column] = 1.0  # a singular block: fall back to its identity
            pivot = column
        if pivot != column:
            for j in range(n):
                work[column, j], work[pivot, j] = work[pivot, j], work[column, j]
                out[column, j], out[pivot, j] = out[pivot, j], out[column, j]

        scale = 1.0 / work[column, column]
        for j in range(n):
            work[column, j] *= scale
            out[column, j] *= scale

        for row in range(n):
            if row != column:
                factor = work[row, column]
                if factor != 0.0:
                    for j in range(n):
                        work[row, j] -= factor * work[column, j]
                        out[row, j] -= factor * out[column, j]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_block_ilu0(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    diagonal_inverse: npt.NDArray,
) -> None:
    """
    Factors a block sparse row matrix in place into its block ILU(0): no fill outside the pattern.

    On return the blocks left of the diagonal hold `L_ik = A_ik U_kk^-1` (unit lower factor), those
    right of it hold `U`, and `diagonal_inverse` holds the inverse of every `U_ii`.

    :param indptr: Shape `(n_block_rows + 1,)` row pointers, columns sorted within a row.
    :param indices: Shape `(n_blocks,)` block columns.
    :param data: Shape `(n_blocks, b, b)` the blocks, overwritten.
    :param diagonal_inverse: Shape `(n_block_rows, b, b)` output.
    """
    n_rows = indptr.shape[0] - 1
    size = data.shape[1]
    position = np.full(n_rows, -1, dtype=np.int64)
    product = np.empty((size, size), dtype=data.dtype)
    for row in range(n_rows):
        for entry in range(indptr[row], indptr[row + 1]):
            position[indices[entry]] = entry

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break

            # L_ik = A_ik U_kk^-1
            for a in range(size):
                for d in range(size):
                    total = 0.0
                    for m in range(size):
                        total += data[entry, a, m] * diagonal_inverse[k, m, d]
                    product[a, d] = total

            for a in range(size):
                for d in range(size):
                    data[entry, a, d] = product[a, d]

            for upper in range(indptr[k], indptr[k + 1]):
                j = indices[upper]
                if j <= k:
                    continue

                target = position[j]
                if target < 0:
                    continue

                for a in range(size):
                    for d in range(size):
                        total = 0.0
                        for m in range(size):
                            total += data[entry, a, m] * data[upper, m, d]
                        data[target, a, d] -= total

        if position[row] >= 0:
            invert_small_block(data[position[row]], diagonal_inverse[row])

        for entry in range(indptr[row], indptr[row + 1]):
            position[indices[entry]] = -1


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_block_ilu0(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    diagonal_inverse: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Applies `(L U)^-1` of `factorize_block_ilu0` to `rhs`: a forward then a backward sweep.

    :param indptr: Row pointers of the factored matrix.
    :param indices: Block columns of the factored matrix.
    :param data: The factored blocks.
    :param diagonal_inverse: The inverse of every `U_ii`.
    :param rhs: Shape `(n_block_rows * b,)` right-hand side.
    :param out: Shape `(n_block_rows * b,)` solution, written.
    """
    n_rows = indptr.shape[0] - 1
    size = data.shape[1]
    scratch = np.empty(size, dtype=out.dtype)
    for row in range(n_rows):
        for a in range(size):
            out[row * size + a] = rhs[row * size + a]

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break

            for a in range(size):
                total = 0.0
                for m in range(size):
                    total += data[entry, a, m] * out[k * size + m]
                out[row * size + a] -= total

    for row in range(n_rows - 1, -1, -1):
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            j = indices[entry]
            if j <= row:
                break
            for a in range(size):
                total = 0.0
                for m in range(size):
                    total += data[entry, a, m] * out[j * size + m]
                out[row * size + a] -= total

        for a in range(size):
            total = 0.0
            for m in range(size):
                total += diagonal_inverse[row, a, m] * out[row * size + m]
            scratch[a] = total

        for a in range(size):
            out[row * size + a] = scratch[a]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_block_ilu0_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    diagonal_inverse: npt.NDArray,
) -> None:
    """
    `factorize_block_ilu0` for 3x3 blocks, with the products written out so that the compiler
    can unroll them. It adds in the same order, so it gives the same factors bit for bit.

    :param indptr: Shape `(n_block_rows + 1,)` row pointers, columns sorted within a row.
    :param indices: Shape `(n_blocks,)` block columns.
    :param data: Shape `(n_blocks, 3, 3)` the blocks, overwritten.
    :param diagonal_inverse: Shape `(n_block_rows, 3, 3)` output.
    """
    n_rows = indptr.shape[0] - 1
    position = np.full(n_rows, -1, dtype=np.int64)
    for row in range(n_rows):
        for entry in range(indptr[row], indptr[row + 1]):
            position[indices[entry]] = entry

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break

            # L_ik = A_ik U_kk^-1
            for a in range(3):
                x = data[entry, a, 0]
                y = data[entry, a, 1]
                z = data[entry, a, 2]
                for d in range(3):
                    data[entry, a, d] = (
                        0.0
                        + x * diagonal_inverse[k, 0, d]
                        + y * diagonal_inverse[k, 1, d]
                        + z * diagonal_inverse[k, 2, d]
                    )

            for upper in range(indptr[k], indptr[k + 1]):
                j = indices[upper]
                if j <= k:
                    continue

                target = position[j]
                if target < 0:
                    continue

                for a in range(3):
                    x = data[entry, a, 0]
                    y = data[entry, a, 1]
                    z = data[entry, a, 2]
                    for d in range(3):
                        data[target, a, d] -= (
                            0.0
                            + x * data[upper, 0, d]
                            + y * data[upper, 1, d]
                            + z * data[upper, 2, d]
                        )

        if position[row] >= 0:
            invert_small_block(data[position[row]], diagonal_inverse[row])

        for entry in range(indptr[row], indptr[row + 1]):
            position[indices[entry]] = -1


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_block_ilu0_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    diagonal_inverse: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    `solve_block_ilu0` for 3x3 blocks, with the products written out so that the compiler can
    unroll them. It adds in the same order, so it gives the same solution bit for bit.

    :param indptr: Row pointers of the factored matrix.
    :param indices: Block columns of the factored matrix.
    :param data: The factored blocks.
    :param diagonal_inverse: The inverse of every `U_ii`.
    :param rhs: Shape `(n_block_rows * 3,)` right-hand side.
    :param out: Shape `(n_block_rows * 3,)` solution, written.
    """
    n_rows = indptr.shape[0] - 1
    for row in range(n_rows):
        offset = 3 * row
        first = rhs[offset]
        second = rhs[offset + 1]
        third = rhs[offset + 2]
        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break

            x = out[3 * k]
            y = out[3 * k + 1]
            z = out[3 * k + 2]
            first -= 0.0 + data[entry, 0, 0] * x + data[entry, 0, 1] * y + data[entry, 0, 2] * z
            second -= 0.0 + data[entry, 1, 0] * x + data[entry, 1, 1] * y + data[entry, 1, 2] * z
            third -= 0.0 + data[entry, 2, 0] * x + data[entry, 2, 1] * y + data[entry, 2, 2] * z

        out[offset] = first
        out[offset + 1] = second
        out[offset + 2] = third

    for row in range(n_rows - 1, -1, -1):
        offset = 3 * row
        first = out[offset]
        second = out[offset + 1]
        third = out[offset + 2]
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            j = indices[entry]
            if j <= row:
                break

            x = out[3 * j]
            y = out[3 * j + 1]
            z = out[3 * j + 2]
            first -= 0.0 + data[entry, 0, 0] * x + data[entry, 0, 1] * y + data[entry, 0, 2] * z
            second -= 0.0 + data[entry, 1, 0] * x + data[entry, 1, 1] * y + data[entry, 1, 2] * z
            third -= 0.0 + data[entry, 2, 0] * x + data[entry, 2, 1] * y + data[entry, 2, 2] * z

        for a in range(3):
            out[offset + a] = (
                0.0
                + diagonal_inverse[row, a, 0] * first
                + diagonal_inverse[row, a, 1] * second
                + diagonal_inverse[row, a, 2] * third
            )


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


PARALLEL_BLOCK_ROWS = 20000
"""The block rows from which a product is split over the numba threads, below which the cost of
waking them is more than the product takes."""


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def multiply_blocks_3x3_parallel(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """`multiply_blocks_3x3` with the rows split over the numba threads, bit for bit the same."""
    for row in numba.prange(indptr.shape[0] - 1):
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
def multiply_blocks(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    parallel: Boolean,
) -> None:
    """Writes the product of a matrix of 3x3 blocks and `x` into `out`, on all the numba threads
    if `parallel`."""
    if parallel:
        multiply_blocks_3x3_parallel(indptr, indices, data, x, out)
    else:
        multiply_blocks_3x3(indptr, indices, data, x, out)
