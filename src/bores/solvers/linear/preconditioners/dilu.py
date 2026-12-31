"""
Block DILU: the incomplete factorization that changes only the diagonal blocks, and the forward and
backward sweeps that apply it.

With `L` and `U` the strict lower and upper blocks of the matrix, the preconditioner is
`(D + L) D^-1 (D + U)`, where `D` is the block diagonal that makes the diagonal of that product the
matrix's own. Only the inverses of `D` are kept: the sweeps read the other blocks from the matrix,
so it holds no copy of them, unlike ILU(0). Where no two neighbours of a row are neighbours of each
other, as on a structured grid with face connections alone, it is ILU(0).

The rows are cut into domains as for ILU(0): a coupling to a row of another domain is dropped, so
the domains run in parallel.

References:
    Pommerell, C. (1992). Solution of large unsymmetric systems of linear equations. PhD thesis,
        ETH Zurich (the D-ILU preconditioner).
    Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed., section 10.3.4. SIAM.
"""

import numba
import numpy.typing as npt

from bores.solvers.linear.dense import invert_block
from bores.types import Integer

__all__ = ["apply_dilu", "factorize_dilu"]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_dilu_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    pivot_block: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> Integer:
    """
    Finds the inverted diagonal blocks of the rows `start` to `stop`, as a matrix of their own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, written for the rows of the range.
    :param pivot_block: Shape `(2, b, b)`, work space: the diagonal block and a product.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    :returns: The first row whose diagonal block could not be inverted, `-1` if none.
    """
    size = len(block)
    first = -1
    for row in range(start, stop):
        diagonal = diagonal_slots[row]
        for a in range(size):
            for c in range(size):
                pivot_block[0, a, c] = values[diagonal, a, c]

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break
            if k < start:
                continue

            # The block that couples row `k` back to this row, by bisection of row `k`
            low = indptr[k]
            high = indptr[k + 1]
            while low < high:
                middle = (low + high) // 2
                if indices[middle] < row:
                    low = middle + 1
                else:
                    high = middle

            if low >= indptr[k + 1] or indices[low] != row:
                continue

            for a in range(size):
                for c in range(size):
                    total = 0.0
                    for m in range(size):
                        total += values[entry, a, m] * inverses[k, m, c]
                    pivot_block[1, a, c] = total

            for a in range(size):
                for c in range(size):
                    total = 0.0
                    for m in range(size):
                        total += pivot_block[1, a, m] * values[low, m, c]
                    pivot_block[0, a, c] -= total

        failed = invert_block(
            block=block,
            source=pivot_block,
            source_index=0,
            out=inverses,
            out_index=row,
            pivots=scratch,
        )
        if failed != 0 and first < 0:
            first = row
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def factorize_dilu(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    pivot_blocks: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
    failures: npt.NDArray,
) -> None:
    """
    Finds the inverted diagonal blocks of a block matrix, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, written.
    :param pivot_blocks: Shape `(n_domains, 2, b, b)`, work space.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count. One domain runs on the
        calling thread.
    :param failures: Shape `(n_domains,)`, written with the first row of the domain whose diagonal
        block could not be inverted, `-1` if none. Such a block is replaced by the identity.
    """
    if domains.shape[0] == 2:
        failures[0] = factorize_dilu_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            pivot_block=pivot_blocks[0],
            scratch=scratch[0],
            start=domains[0],
            stop=domains[1],
        )
        return

    for q in numba.prange(domains.shape[0] - 1):
        failures[q] = factorize_dilu_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            pivot_block=pivot_blocks[q],
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_dilu_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Applies the factorization to the rows `start` to `stop`: `(D + L) y = rhs` forward, then
    `(I + D^-1 U) x = y` backward.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks of the matrix.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks.
    :param rhs: The vector.
    :param out: The result, written for the rows of the range. It may not be `rhs`.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            scratch[a] = rhs[base + a]

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break
            if k < start:
                continue

            column_base = k * size
            for a in range(size):
                total = 0.0
                for c in range(size):
                    total += values[entry, a, c] * out[column_base + c]
                scratch[a] -= total

        for a in range(size):
            total = 0.0
            for c in range(size):
                total += inverses[row, a, c] * scratch[c]
            out[base + a] = total

    for row in range(stop - 1, start - 1, -1):
        base = row * size
        for a in range(size):
            scratch[a] = 0.0

        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            k = indices[entry]
            if k <= row:
                break
            if k >= stop:
                continue

            column_base = k * size
            for a in range(size):
                total = 0.0
                for c in range(size):
                    total += values[entry, a, c] * out[column_base + c]
                scratch[a] += total

        for a in range(size):
            total = 0.0
            for c in range(size):
                total += inverses[row, a, c] * scratch[c]
            out[base + a] -= total


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def apply_dilu(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
) -> None:
    """
    Writes `M^-1 rhs` into `out`, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks of the matrix.
    :param inverses: Shape `(n_rows, b, b)`, from `factorize_dilu`.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count.
    """
    if domains.shape[0] == 2:
        sweep_dilu_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            inverses=inverses,
            rhs=rhs,
            out=out,
            scratch=scratch[0],
            start=domains[0],
            stop=domains[1],
        )
        return

    for q in numba.prange(domains.shape[0] - 1):
        sweep_dilu_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            inverses=inverses,
            rhs=rhs,
            out=out,
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )
