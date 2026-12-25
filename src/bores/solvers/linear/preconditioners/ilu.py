"""
Block ILU(0): the incomplete factorization of a block matrix that keeps the matrix's own pattern, and
the forward and backward sweeps that apply it.

The rows are cut into domains. Each domain is factored and swept on its own, and a coupling to a row
of another domain is dropped, so the domains run in parallel and a result does not depend on the
number of threads, only on the cut. One domain is plain ILU(0).
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear.dense import invert_block
from bores.types import Integer

__all__ = [
    "apply_ilu0",
    "build_single_domain",
    "factorize_ilu0",
]


def build_single_domain(*, n_rows: Integer) -> npt.NDArray[np.int32]:
    """
    The domains of a matrix that is not split.

    :param n_rows: The block rows.
    :returns: `[0, n_rows]`.
    """
    return np.array([0, int(n_rows)], dtype=np.int32)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_in_place(
    block: tuple,
    factors: npt.NDArray,
    entry: Integer,
    inverses: npt.NDArray,
    row: Integer,
    scratch: npt.NDArray,
) -> None:
    """
    Replaces `factors[entry]` by `factors[entry] @ inverses[row]`.

    :param block: The block size tag.
    :param factors: Shape `(n_blocks, b, b)`.
    :param entry: The block to replace.
    :param inverses: Shape `(n_rows, b, b)`.
    :param row: The inverse to multiply by.
    :param scratch: A work vector of `b` values.
    """
    size = len(block)
    for a in range(size):
        for c in range(size):
            total = 0.0
            for m in range(size):
                total += factors[entry, a, m] * inverses[row, m, c]
            scratch[c] = total

        for c in range(size):
            factors[entry, a, c] = scratch[c]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def subtract_product(
    block: tuple, factors: npt.NDArray, target: Integer, left: Integer, right: Integer
) -> None:
    """
    Subtracts `factors[left] @ factors[right]` from `factors[target]`. The three are different
    blocks.

    :param block: The block size tag.
    :param factors: Shape `(n_blocks, b, b)`.
    :param target: The block to change.
    :param left: The left factor.
    :param right: The right factor.
    """
    size = len(block)
    for a in range(size):
        for c in range(size):
            total = factors[target, a, c]
            for m in range(size):
                total -= factors[left, a, m] * factors[right, m, c]
            factors[target, a, c] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    markers: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> Integer:
    """
    Factors the rows `start` to `stop` as a matrix of their own: couplings to other rows are left
    out.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written for the rows of the range: the blocks of `L`
        below the diagonal and of `U` above it.
    :param inverses: Shape `(n_rows, b, b)`, written for the rows of the range: the inverse of each
        diagonal block of `U`.
    :param markers: Shape `(n_rows,)`, work space, written at the columns of the range.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    :returns: The first row whose diagonal block could not be inverted, `-1` if none.
    """
    first = -1
    for row in range(start, stop):
        row_start = indptr[row]
        row_stop = indptr[row + 1]
        for entry in range(row_start, row_stop):
            factors[entry] = values[entry]
            column = indices[entry]
            if column >= start and column < stop:
                markers[column] = entry

        for entry in range(row_start, row_stop):
            k = indices[entry]
            if k >= row:
                break
            if k < start:
                continue

            multiply_in_place(
                block=block,
                factors=factors,
                entry=entry,
                inverses=inverses,
                row=k,
                scratch=scratch,
            )
            for upper in range(indptr[k + 1] - 1, indptr[k] - 1, -1):
                j = indices[upper]
                if j <= k:
                    break
                if j >= stop:
                    continue

                target = markers[j]
                if target < row_start or target >= row_stop or indices[target] != j:
                    continue
                subtract_product(
                    block=block,
                    factors=factors,
                    target=target,  # type: ignore[arg-type]
                    left=entry,
                    right=upper,
                )

        failed = invert_block(
            block=block,
            source=factors,
            source_index=diagonal_slots[row],
            out=inverses,
            out_index=row,
            pivots=scratch,
        )
        if failed != 0 and first < 0:
            first = row
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def factorize_ilu0(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    markers: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
    failures: npt.NDArray,
) -> None:
    """
    Factors a block matrix, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written.
    :param inverses: Shape `(n_rows, b, b)`, written: the inverse of each diagonal block of `U`.
    :param markers: Shape `(n_rows,)`, work space.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count.
    :param failures: Shape `(n_domains,)`, written with the first row of the domain whose diagonal
        block could not be inverted, `-1` if none. Such a block is replaced by the identity.
    """
    for q in numba.prange(domains.shape[0] - 1):
        failures[q] = factorize_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            diagonal_slots=diagonal_slots,
            factors=factors,
            inverses=inverses,
            markers=markers,
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Applies the factorization of the rows `start` to `stop`: a forward sweep with `L`, then a
    backward sweep with `U`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks of `U`.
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
            out[base + a] = rhs[base + a]

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break
            if k < start:
                continue

            column_base = k * size
            for a in range(size):
                total = out[base + a]
                for c in range(size):
                    total -= factors[entry, a, c] * out[column_base + c]
                out[base + a] = total

    for row in range(stop - 1, start - 1, -1):
        base = row * size
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            k = indices[entry]
            if k <= row:
                break
            if k >= stop:
                continue

            column_base = k * size
            for a in range(size):
                total = out[base + a]
                for c in range(size):
                    total -= factors[entry, a, c] * out[column_base + c]
                out[base + a] = total

        for a in range(size):
            total = 0.0
            for c in range(size):
                total += inverses[row, a, c] * out[base + c]
            scratch[a] = total

        for a in range(size):
            out[base + a] = scratch[a]


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def apply_ilu0(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
) -> None:
    """
    Applies the factorization, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks of `U`.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count.
    """
    for q in numba.prange(domains.shape[0] - 1):
        sweep_range(
            block=block,
            indptr=indptr,
            indices=indices,
            factors=factors,
            inverses=inverses,
            rhs=rhs,
            out=out,
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )
