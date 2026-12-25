"""
Compiled kernels on matrices of small dense blocks: the product of a block matrix with a vector, the
inverse of a block, the inverted diagonal and the block Jacobi preconditioner.

A model has one, two or three unknowns per cell (`BLOCK_SIZES`). Each kernel takes a `block` tag as
its first argument: a tuple whose length is the block size (`get_block_tag`). The length is part of
the argument's type, so each size is compiled apart from one source, and the loops over a block's
rows and columns have a known trip count.

A matrix is held as block rows: `indptr` and `indices` (int32, columns sorted within a row) and
`values` of shape `(n_blocks, b, b)`. A vector holds the `b` unknowns of a block row together.
Rows are cut into fixed ranges (`build_row_ranges`) that a loop runs over in parallel: each row is
written by one range, from inputs that do not change, so a result does not depend on the number of
threads.
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.types import Integer

__all__ = [
    "BLOCK_SIZES",
    "MAXIMUM_RANGES",
    "MINIMUM_ROWS_PER_RANGE",
    "build_row_ranges",
    "compute_residual",
    "get_block_tag",
    "invert_block",
    "invert_diagonals",
    "multiply_blocks",
    "multiply_by_inverse_diagonals",
]

BLOCK_SIZES: tuple[int, ...] = (1, 2, 3)
"""The unknowns per cell the kernels are made for."""

BLOCK_TAGS: dict[int, tuple[float, ...]] = {
    1: (0.0,),
    2: (0.0, 0.0),
    3: (0.0, 0.0, 0.0),
}
"""The tag of each block size: a tuple of that length, which gives a kernel its block size."""

MAXIMUM_RANGES = 16
"""The most row ranges a loop is cut into."""

MINIMUM_ROWS_PER_RANGE = 512
"""The fewest block rows a range holds, so a small system is one range and no loop is split."""


def get_block_tag(*, size: Integer) -> tuple[float, ...]:
    """
    The tag that makes a kernel for a block size.

    :param size: The unknowns per cell.
    :returns: A tuple of `size` floats.
    :raises ValidationError: If the size is not one of `BLOCK_SIZES`.
    """
    tag = BLOCK_TAGS.get(int(size))
    if tag is None:
        raise ValidationError(
            f"A system of {size} unknowns per cell is not supported: the sizes are {BLOCK_SIZES}."
        )
    return tag


def build_row_ranges(
    *, indptr: npt.NDArray, maximum_ranges: Integer = MAXIMUM_RANGES
) -> npt.NDArray:
    """
    Cuts the block rows into contiguous ranges of about equal work, from the matrix and nothing
    else, so the cut is the same on any number of threads.

    :param indptr: The row pointers of the blocks.
    :param maximum_ranges: The most ranges.
    :returns: The `(ranges + 1,)` int32 row numbers where the ranges start, then the row count.
    """
    n = int(indptr.shape[0]) - 1
    count = max(1, min(int(maximum_ranges), n // MINIMUM_ROWS_PER_RANGE))
    if count == 1:
        return np.array([0, n], dtype=np.int32)

    work = indptr[1:].astype(np.int64) + np.arange(1, n + 1, dtype=np.int64)
    targets = work[-1] * np.arange(1, count, dtype=np.int64) // count
    inner = np.searchsorted(work, targets, side="left").astype(np.int32) + 1
    bounds = np.concatenate([[0], inner, [n]]).astype(np.int32)
    return np.unique(np.clip(bounds, 0, n)).astype(np.int32)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_block(
    block: tuple,
    source: npt.NDArray,
    source_index: Integer,
    out: npt.NDArray,
    out_index: Integer,
) -> Integer:
    """
    Inverts one block, `out[out_index] = source[source_index]^-1`.

    :param block: The block size tag.
    :param source: Shape `(n, b, b)`, the blocks.
    :param source_index: The block to invert.
    :param out: Shape `(m, b, b)`, where the inverse is written.
    :param out_index: Where.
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

    a = source[source_index, 0, 0]
    b = source[source_index, 0, 1]
    c = source[source_index, 0, 2]
    d = source[source_index, 1, 0]
    e = source[source_index, 1, 1]
    f = source[source_index, 1, 2]
    g = source[source_index, 2, 0]
    h = source[source_index, 2, 1]
    i = source[source_index, 2, 2]
    cofactor_a = e * i - f * h
    cofactor_b = f * g - d * i
    cofactor_c = d * h - e * g
    det = a * cofactor_a + b * cofactor_b + c * cofactor_c
    if det == 0.0 or not np.isfinite(det):
        for row in range(3):
            for column in range(3):
                out[out_index, row, column] = 1.0 if row == column else 0.0
        return 1
    scale = 1.0 / det
    out[out_index, 0, 0] = cofactor_a * scale
    out[out_index, 0, 1] = (c * h - b * i) * scale
    out[out_index, 0, 2] = (b * f - c * e) * scale
    out[out_index, 1, 0] = cofactor_b * scale
    out[out_index, 1, 1] = (a * i - c * g) * scale
    out[out_index, 1, 2] = (c * d - a * f) * scale
    out[out_index, 2, 0] = cofactor_c * scale
    out[out_index, 2, 1] = (b * g - a * h) * scale
    out[out_index, 2, 2] = (a * e - b * d) * scale
    if not np.isfinite(out[out_index, 0, 0] + out[out_index, 1, 1] + out[out_index, 2, 2]):
        for row in range(3):
            for column in range(3):
                out[out_index, row, column] = 1.0 if row == column else 0.0
        return 1
    return 0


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
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            out[base + a] = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            column_base = indices[entry] * size
            for a in range(size):
                total = out[base + a]
                for c in range(size):
                    total += values[entry, a, c] * x[column_base + c]
                out[base + a] = total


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
    :param ranges: The row ranges (`build_row_ranges`).
    """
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
    :param ranges: The row ranges.
    """
    size = len(block)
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
        for k in range(ranges[q] * size, ranges[q + 1] * size):
            out[k] = rhs[k] - out[k]


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def invert_diagonals(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    ranges: npt.NDArray,
    failures: npt.NDArray,
) -> None:
    """
    Inverts the diagonal block of every row. A block that cannot be inverted gets the identity.

    :param block: The block size tag.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverses, written.
    :param ranges: The row ranges.
    :param failures: Shape `(n_ranges,)`, written with the first row of the range whose block was
        singular, `-1` if none.
    """
    for q in numba.prange(ranges.shape[0] - 1):
        failures[q] = invert_range(
            block=block,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            start=ranges[q],
            stop=ranges[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_range(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> Integer:
    """
    Inverts the diagonal blocks of the rows `start` to `stop`.

    :param block: The block size tag.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverses, written.
    :param start: The first row.
    :param stop: One past the last row.
    :returns: The first row whose block was singular, `-1` if none.
    """
    first = -1
    for row in range(start, stop):
        failed = invert_block(
            block=block,
            source=values,
            source_index=diagonal_slots[row],
            out=inverses,
            out_index=row,
        )
        if failed != 0 and first < 0:
            first = row
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def multiply_by_inverse_diagonals(
    block: tuple,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    ranges: npt.NDArray,
) -> None:
    """
    Writes `D^-1 rhs`, the block Jacobi preconditioner, into `out`.

    :param block: The block size tag.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    :param ranges: The row ranges.
    """
    size = len(block)
    for q in numba.prange(ranges.shape[0] - 1):
        for row in range(ranges[q], ranges[q + 1]):
            base = row * size
            for a in range(size):
                total = 0.0
                for c in range(size):
                    total += inverses[row, a, c] * rhs[base + c]
                out[base + a] = total
