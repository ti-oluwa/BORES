"""
Compiled kernels on matrices of small dense blocks: the product of a block matrix with a vector, the
inverse of a block, the inverted diagonal and the block Jacobi preconditioner.

A model has one or more unknowns per cell, any number. Each kernel takes a `block` tag as
its first argument: a tuple whose length is the block size (`get_block_tag`). The length is part of
the argument's type, so each size is compiled apart from one source, and the loops over a block's
rows and columns have a known trip count.

A matrix is held as block rows: `indptr` and `indices` (int32, columns sorted within a row) and
`values` of shape `(n_blocks, b, b)`. A vector holds the `b` unknowns of a block row together.
Rows are cut into fixed ranges (`build_row_ranges`) that a loop runs over in parallel: each row is
written by one range, from inputs that do not change, so a result does not depend on the number of
threads.
"""

import functools

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.types import Integer

__all__ = [
    "MAXIMUM_RANGES",
    "MINIMUM_PARALLEL_ROWS",
    "MINIMUM_ROWS_PER_RANGE",
    "WRITTEN_OUT_SIZES",
    "build_row_ranges",
    "compute_residual",
    "get_block_tag",
    "invert_block",
    "invert_block_gauss_jordan",
    "multiply_blocks",
]

WRITTEN_OUT_SIZES: tuple[int, ...] = (1, 2)
"""The unknowns per cell whose block inverse is written out as a formula. Any other size is
inverted by Gauss-Jordan elimination with partial pivoting (`invert_block_gauss_jordan`)."""

MAXIMUM_RANGES = 16
"""The most row ranges a loop is cut into."""

MINIMUM_PARALLEL_ROWS = 20_000
"""The fewest block rows a matrix has to be cut into more than one range. Below it a loop over the
ranges is one range, which runs on the calling thread: waking the other threads costs more than
the loop saves."""

MINIMUM_ROWS_PER_RANGE = 512
"""The fewest block rows a range holds, so a system just over `MINIMUM_PARALLEL_ROWS` is not cut
into more ranges than it has work for."""


@functools.cache
def get_block_tag(*, size: Integer) -> tuple[float, ...]:
    """
    The tag that makes a kernel for a block size.

    :param size: The unknowns per cell, one or more.
    :returns: A tuple of `size` floats.
    :raises ValidationError: If the size is not a whole number of at least one.
    """
    if int(size) != size or size < 1:
        raise ValidationError(f"A block has one or more unknowns per cell, not {size}.")
    return (0.0,) * int(size)


def build_row_ranges(
    *, indptr: npt.NDArray, maximum_ranges: Integer = MAXIMUM_RANGES
) -> npt.NDArray:
    """
    Cuts the block rows into contiguous ranges of about equal work, from the matrix and nothing
    else, so the cut is the same on any number of threads.

    :param indptr: The row pointers of the blocks.
    :param maximum_ranges: The most ranges.
    :returns: The `(ranges + 1,)` int32 row numbers where the ranges start, then the row count.
        A matrix of fewer than `MINIMUM_PARALLEL_ROWS` rows is one range.
    """
    n = int(indptr.shape[0]) - 1
    count = max(1, min(int(maximum_ranges), n // MINIMUM_ROWS_PER_RANGE))
    if count == 1 or n < MINIMUM_PARALLEL_ROWS:
        return np.array([0, n], dtype=np.int32)

    work = indptr[1:].astype(np.int64) + np.arange(1, n + 1, dtype=np.int64)
    targets = work[-1] * np.arange(1, count, dtype=np.int64) // count
    inner = np.searchsorted(work, targets, side="left").astype(np.int32) + 1
    bounds = np.concatenate([[0], inner, [n]]).astype(np.int32)
    return np.unique(np.clip(bounds, 0, n)).astype(np.int32)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_block_gauss_jordan(
    block: tuple,
    source: npt.NDArray,
    source_index: Integer,
    out: npt.NDArray,
    out_index: Integer,
    pivots: npt.NDArray,
) -> Integer:
    """
    Inverts one block of any size by Gauss-Jordan elimination with partial pivoting, in place in
    `out`, with the pivots kept in a buffer the caller supplies. It is for the sizes that have no
    written out formula.

    :param block: The block size tag. Its length is known when the kernel is compiled, so the loops
        over a block are unrolled for the size.
    :param source: Shape `(n, b, b)`, the blocks.
    :param source_index: The block to invert.
    :param out: Shape `(m, b, b)`, where the inverse is written.
    :param out_index: Where.
    :param pivots: At least `b` numbers of work space, whose values are left undefined.
    :returns: `0`, or `1` if the block is singular or its inverse is not finite, in which case
        `out[out_index]` holds the identity.
    """
    n = len(block)
    for i in range(n):
        for j in range(n):
            out[out_index, i, j] = source[source_index, i, j]

    failed = False
    for k in range(n):
        pivot = k
        largest = abs(out[out_index, k, k])
        for r in range(k + 1, n):
            if abs(out[out_index, r, k]) > largest:
                largest = abs(out[out_index, r, k])
                pivot = r

        if largest == 0.0 or not np.isfinite(largest):
            failed = True
            break

        pivots[k] = pivot
        if pivot != k:
            for j in range(n):
                swap = out[out_index, k, j]
                out[out_index, k, j] = out[out_index, pivot, j]
                out[out_index, pivot, j] = swap

        scale = 1.0 / out[out_index, k, k]
        out[out_index, k, k] = 1.0
        for j in range(n):
            out[out_index, k, j] *= scale

        for r in range(n):
            if r != k:
                factor = out[out_index, r, k]
                out[out_index, r, k] = 0.0
                for j in range(n):
                    out[out_index, r, j] -= factor * out[out_index, k, j]

    if not failed:
        for k in range(n - 1, -1, -1):
            chosen = int(pivots[k])
            if chosen != k:
                for i in range(n):
                    swap = out[out_index, i, k]
                    out[out_index, i, k] = out[out_index, i, chosen]
                    out[out_index, i, chosen] = swap
        total = 0.0
        for i in range(n):
            total += out[out_index, i, i]
        failed = not np.isfinite(total)

    if failed:
        for i in range(n):
            for j in range(n):
                out[out_index, i, j] = 1.0 if i == j else 0.0
        return 1
    return 0


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_block(
    block: tuple,
    source: npt.NDArray,
    source_index: Integer,
    out: npt.NDArray,
    out_index: Integer,
    pivots: npt.NDArray,
) -> Integer:
    """
    Inverts one block, `out[out_index] = source[source_index]^-1`.

    :param block: The block size tag.
    :param source: Shape `(n, b, b)`, the blocks.
    :param source_index: The block to invert.
    :param out: Shape `(m, b, b)`, where the inverse is written.
    :param out_index: Where.
    :param pivots: At least `b` numbers of work space for the sizes above two, which are inverted
        by elimination; unused for the others.
    :returns: `0`, or `1` if the block is singular or its inverse is not finite, in which case
        `out[out_index]` holds the identity.
    """
    size = len(block)
    if size == 1:
        a = source[source_index, 0, 0]
        if a == 0.0 or not np.isfinite(a):
            out[out_index, 0, 0] = 1.0
            return 1
        out[out_index, 0, 0] = 1.0 / a
        return 0

    if size == 2:
        a = source[source_index, 0, 0]
        b = source[source_index, 0, 1]
        c = source[source_index, 1, 0]
        d = source[source_index, 1, 1]
        det = a * d - b * c
        if det == 0.0 or not np.isfinite(det):
            out[out_index, 0, 0] = 1.0
            out[out_index, 0, 1] = 0.0
            out[out_index, 1, 0] = 0.0
            out[out_index, 1, 1] = 1.0
            return 1
        scale = 1.0 / det
        out[out_index, 0, 0] = d * scale
        out[out_index, 0, 1] = -b * scale
        out[out_index, 1, 0] = -c * scale
        out[out_index, 1, 1] = a * scale
        if not (np.isfinite(out[out_index, 0, 0]) and np.isfinite(out[out_index, 1, 1])):
            out[out_index, 0, 0] = 1.0
            out[out_index, 0, 1] = 0.0
            out[out_index, 1, 0] = 0.0
            out[out_index, 1, 1] = 1.0
            return 1
        return 0

    return invert_block_gauss_jordan(
        block=block,
        source=source,
        source_index=source_index,
        out=out,
        out_index=out_index,
        pivots=pivots,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Writes the block rows `start` to `stop` of the product of the matrix with `x` into `out`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param x: The vector.
    :param out: The product, written for the rows of the range only.
    :param start: The first block row.
    :param stop: One past the last block row.
    """
    size = len(block)
    if size == 3:
        for row in range(start, stop):
            f0 = 0.0
            f1 = 0.0
            f2 = 0.0
            for entry in range(indptr[row], indptr[row + 1]):
                column_base = 3 * indices[entry]
                u = x[column_base]
                v = x[column_base + 1]
                w = x[column_base + 2]
                f0 += values[entry, 0, 0] * u + values[entry, 0, 1] * v + values[entry, 0, 2] * w
                f1 += values[entry, 1, 0] * u + values[entry, 1, 1] * v + values[entry, 1, 2] * w
                f2 += values[entry, 2, 0] * u + values[entry, 2, 1] * v + values[entry, 2, 2] * w
            base = 3 * row
            out[base] = f0
            out[base + 1] = f1
            out[base + 2] = f2
        return

    for row in range(start, stop):
        base = row * size
        for a in range(size):
            out[base + a] = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            column_base = indices[entry] * size
            for a in range(size):
                total = values[entry, a, 0] * x[column_base]
                for c in range(1, size):
                    total += values[entry, a, c] * x[column_base + c]
                out[base + a] += total


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def multiply_blocks(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    ranges: npt.NDArray,
) -> None:
    """
    Writes the product of a block matrix with a vector into `out`, one range of rows to a thread.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param x: The vector, of `b` values for each block row.
    :param out: The product, written.
    :param ranges: The row ranges (`build_row_ranges`). One range runs on the calling thread.
    """
    if ranges.shape[0] == 2:
        multiply_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            x=x,
            out=out,
            start=ranges[0],
            stop=ranges[1],
        )
        return

    for q in numba.prange(ranges.shape[0] - 1):
        multiply_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            x=x,
            out=out,
            start=ranges[q],
            stop=ranges[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_residual_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Writes `rhs - A x` into `out` for the block rows `start` to `stop`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param rhs: The right-hand side.
    :param x: The vector.
    :param out: The residual, written for the rows of the range only.
    :param start: The first block row.
    :param stop: One past the last block row.
    """
    size = len(block)
    multiply_range(
        block=block,
        indptr=indptr,
        indices=indices,
        values=values,
        x=x,
        out=out,
        start=start,
        stop=stop,
    )
    for k in range(start * size, stop * size):
        out[k] = rhs[k] - out[k]


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def compute_residual(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    ranges: npt.NDArray,
) -> None:
    """
    Writes `rhs - A x` into `out`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param rhs: The right-hand side.
    :param x: The vector.
    :param out: The residual, written.
    :param ranges: The row ranges. One range runs on the calling thread.
    """
    if ranges.shape[0] == 2:
        compute_residual_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            rhs=rhs,
            x=x,
            out=out,
            start=ranges[0],
            stop=ranges[1],
        )
        return

    for q in numba.prange(ranges.shape[0] - 1):
        compute_residual_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            rhs=rhs,
            x=x,
            out=out,
            start=ranges[q],
            stop=ranges[q + 1],
        )
