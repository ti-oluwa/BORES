"""
A sparse LU factorization without pivoting of a pressure matrix, for the pressure stage of CPR where
the factors stay small.

The order of the rows and the pattern of the factors are found once for a pattern of the matrix
(`analyze_pattern`). A setup fills the values (`factorize`), and an application makes two triangular
solves (`solve_factors`). Nothing but the analysis allocates.

References:
    George, A. and Liu, J. W. H. (1989). The evolution of the minimum degree ordering algorithm.
        SIAM Review 31(1), 1-19.
    Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM, chapters 4 and 6.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt
from scipy import sparse  # type: ignore[import-untyped]
from scipy.sparse.linalg import spilu  # type: ignore[import-untyped]

from bores.types import Boolean, Integer

__all__ = [
    "EMPTY_FACTORS",
    "SparseFactors",
    "analyze_pattern",
    "factorize",
    "solve_factors",
]

PIVOT_TOLERANCE = 1e-12
"""A pivot smaller than this fraction of the largest entry of its row is refused."""


class SparseFactors(typing.NamedTuple):
    """The factors `L U` of a reordered matrix, in one compressed row structure."""

    order: npt.NDArray[np.int64]
    """Shape `(n,)`. The row of the matrix that is each row of the factors. Empty for none."""

    indptr: npt.NDArray[np.int32]
    """Row pointers of the factors."""

    indices: npt.NDArray[np.int32]
    """Columns of the factors, ascending within a row."""

    diagonal: npt.NDArray[np.int32]
    """The position of each row's diagonal entry."""

    slots: npt.NDArray[np.int64]
    """Shape `(n_entries,)`. Where each entry of the matrix goes in the factors."""

    values: npt.NDArray[np.float64]
    """The factors: `L` below the diagonal with a unit diagonal, `U` above it, and the inverse of
    `U`'s diagonal on the diagonal."""

    work: npt.NDArray[np.float64]
    """Shape `(n,)`. Work space."""


def make_empty_factors() -> SparseFactors:
    """:returns: Factors of nothing, which say that a pressure matrix is not solved directly."""
    return SparseFactors(
        order=np.zeros(0, dtype=np.int64),
        indptr=np.zeros(1, dtype=np.int32),
        indices=np.zeros(0, dtype=np.int32),
        diagonal=np.zeros(0, dtype=np.int32),
        slots=np.zeros(0, dtype=np.int64),
        values=np.zeros(0, dtype=np.float64),
        work=np.zeros(0, dtype=np.float64),
    )


EMPTY_FACTORS = make_empty_factors()
"""Factors of nothing."""


@numba.njit(cache=True)
def find_fill(
    indptr: npt.NDArray, indices: npt.NDArray, limit: Integer
) -> tuple[npt.NDArray, Integer]:
    """
    Finds the columns right of the diagonal of every row of the factors of a matrix with a
    symmetric pattern, which are those below the diagonal of the columns.

    :param indptr: Row pointers of the reordered matrix.
    :param indices: Its columns.
    :param limit: The floating point operations of a factorization above which to stop.
    :returns: The columns of each row, and the operations, which is above `limit` if it stopped.
    """
    n = indptr.shape[0] - 1
    upper = [np.empty(0, np.int32) for _ in range(n)]
    marked = np.full(n, -1, np.int64)
    found = np.empty(n, np.int32)
    first = np.full(n, -1, np.int64)
    following = np.full(n, -1, np.int64)
    operations = 0
    for row in range(n):
        count = 0
        marked[row] = row
        for entry in range(indptr[row], indptr[row + 1]):
            column = indices[entry]
            if column > row and marked[column] != row:
                marked[column] = row
                found[count] = column
                count += 1

        # The rows whose first column right of the diagonal is this one pass theirs on
        child = first[row]
        while child >= 0:
            for column in upper[child]:
                if column > row and marked[column] != row:
                    marked[column] = row
                    found[count] = column
                    count += 1
            child = following[child]

        upper[row] = np.sort(found[:count])  # type: ignore[arg-type]
        operations += 2 * count * count + count
        if operations > limit:
            return np.empty(0, np.int32), operations

        if count > 0:
            parent = upper[row][0]
            following[row] = first[parent]
            first[parent] = row

    sizes = np.zeros(n + 1, np.int64)
    for row in range(n):
        sizes[row + 1] = sizes[row] + upper[row].shape[0]

    columns = np.empty(n + 1 + sizes[n], np.int32)
    for row in range(n):
        columns[row] = upper[row].shape[0]
        columns[n + 1 + sizes[row] : n + 1 + sizes[row + 1]] = upper[row]
    return columns, operations


@numba.njit(cache=True)
def build_structure(
    n: Integer, columns: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """
    Joins the upper columns of each row with their mirror below the diagonal.

    :param n: Rows.
    :param columns: What `find_fill` returns.
    :returns: Row pointers, columns ascending within a row, and the diagonal positions.
    """
    counts = columns[:n]
    indptr = np.zeros(n + 1, np.int32)
    for row in range(n):
        indptr[row + 1] += 1 + counts[row]

    start = n + 1
    for row in range(n):
        for position in range(start, start + counts[row]):
            indptr[columns[position] + 1] += 1
        start += counts[row]

    for row in range(n):
        indptr[row + 1] += indptr[row]

    indices = np.empty(indptr[n], np.int32)
    diagonal = np.empty(n, np.int32)
    filled = indptr[:n].copy()
    # The entries below the diagonal of a row arrive in the ascending order of their columns
    start = n + 1
    for row in range(n):
        for position in range(start, start + counts[row]):
            other = columns[position]
            indices[filled[other]] = row
            filled[other] += 1
        start += counts[row]

    start = n + 1
    for row in range(n):
        diagonal[row] = filled[row]
        indices[filled[row]] = row
        filled[row] += 1
        for position in range(start, start + counts[row]):
            indices[filled[row]] = columns[position]
            filled[row] += 1
        start += counts[row]
    return indptr, indices, diagonal


def analyze_pattern(
    *, indptr: npt.NDArray, indices: npt.NDArray, maximum_operations: Integer
) -> SparseFactors:
    """
    Orders a pattern for little fill (minimum degree) and makes the pattern of its factors.

    :param indptr: Row pointers of the matrix.
    :param indices: Its columns.
    :param maximum_operations: The floating point operations of one factorization above which the
        matrix is not worth factorizing.
    :returns: Factors ready for `factorize`, or `EMPTY_FACTORS` where it is not worth it.
    """
    n = int(indptr.shape[0]) - 1
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    columns = np.asarray(indices, dtype=np.int64)
    # A matrix with the pattern and a dominant diagonal, for the ordering routine to take
    pattern = sparse.csc_matrix((np.where(rows == columns, 100.0, -1.0), (rows, columns)), (n, n))
    pattern = (pattern + pattern.T).tocsc()
    # For each column of the reordered matrix, the column of `pattern` it is. The ordering comes
    # from the pattern alone, so an incomplete factorization that keeps almost nothing gives the
    # same one as a complete factorization for a small part of its cost.
    order = np.argsort(
        spilu(
            pattern,
            drop_tol=1.0,
            fill_factor=1.0,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        ).perm_c
    ).astype(np.int64)

    reordered = pattern.tocsr()[order][:, order].tocsr()  # type: ignore[call-arg]
    reordered.sort_indices()
    found, operations = find_fill(
        reordered.indptr.astype(np.int32),
        reordered.indices.astype(np.int32),
        int(maximum_operations),
    )
    if operations > maximum_operations:
        return EMPTY_FACTORS

    factor_indptr, factor_indices, diagonal = build_structure(n, found)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n, dtype=np.int64)
    keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(factor_indptr)) * n + factor_indices
    return SparseFactors(
        order=order,
        indptr=factor_indptr,
        indices=factor_indices,
        diagonal=diagonal,
        slots=np.searchsorted(keys, inverse[rows] * n + inverse[columns]).astype(np.int64),
        values=np.zeros(factor_indices.shape[0], dtype=np.float64),
        work=np.zeros(n, dtype=np.float64),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize(factors: SparseFactors, values: npt.NDArray) -> Boolean:
    """
    Factorizes a matrix of the pattern that was analyzed, row by row without pivoting.

    :param factors: The factors, whose values are written.
    :param values: Shape `(n_entries,)`, the entries of the matrix in the order of its pattern.
    :returns: `False` if a pivot is zero, not finite or too small for its row.
    """
    indptr = factors.indptr
    indices = factors.indices
    diagonal = factors.diagonal
    filled = factors.values
    work = factors.work
    n = factors.order.shape[0]
    filled[:] = 0.0
    for entry in range(factors.slots.shape[0]):
        filled[factors.slots[entry]] += values[entry]

    for row in range(n):
        largest = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            work[indices[entry]] = filled[entry]
            largest = max(largest, abs(filled[entry]))

        for entry in range(indptr[row], diagonal[row]):
            column = indices[entry]
            factor = work[column] * filled[diagonal[column]]
            work[column] = factor
            if factor != 0.0:
                for upper in range(diagonal[column] + 1, indptr[column + 1]):
                    work[indices[upper]] -= factor * filled[upper]

        for entry in range(indptr[row], indptr[row + 1]):
            filled[entry] = work[indices[entry]]

        pivot = filled[diagonal[row]]
        if not (abs(pivot) > PIVOT_TOLERANCE * largest) or not np.isfinite(pivot):
            return False
        filled[diagonal[row]] = 1.0 / pivot
    return True


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_factors(factors: SparseFactors, rhs: npt.NDArray, out: npt.NDArray) -> None:
    """
    Solves `A x = rhs` with the factors of `A`.

    :param factors: The factors.
    :param rhs: The vector, of which the first `n` entries are read.
    :param out: The solution, of which the first `n` entries are written. It may be `rhs`.
    """
    order = factors.order
    indptr = factors.indptr
    indices = factors.indices
    diagonal = factors.diagonal
    values = factors.values
    work = factors.work
    n = order.shape[0]
    for row in range(n):
        total = rhs[order[row]]
        for entry in range(indptr[row], diagonal[row]):
            total -= values[entry] * work[indices[entry]]
        work[row] = total

    for row in range(n - 1, -1, -1):
        total = work[row]
        for entry in range(diagonal[row] + 1, indptr[row + 1]):
            total -= values[entry] * work[indices[entry]]
        work[row] = total * values[diagonal[row]]

    for row in range(n):
        out[order[row]] = work[row]
