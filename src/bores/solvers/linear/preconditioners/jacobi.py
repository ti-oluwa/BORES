"""
Block Jacobi: the inverse of every cell's diagonal block, as a preconditioner and as the diagonal
the multigrid smoothers and CPR read.
"""

import numba
import numpy.typing as npt

from bores.solvers.linear.dense import invert_block
from bores.types import Integer

__all__ = ["invert_diagonals", "multiply_by_inverse_diagonals"]


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def invert_diagonals(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    ranges: npt.NDArray,
    failures: npt.NDArray,
    pivots: npt.NDArray,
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
    :param pivots: Shape `(n_ranges, b)`, work space.
    """
    for q in numba.prange(ranges.shape[0] - 1):
        failures[q] = invert_range(
            block=block,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            start=ranges[q],
            stop=ranges[q + 1],
            pivots=pivots[q],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_range(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    start: Integer,
    stop: Integer,
    pivots: npt.NDArray,
) -> Integer:
    """
    Inverts the diagonal blocks of the rows `start` to `stop`.

    :param block: The block size tag.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverses, written.
    :param start: The first row.
    :param stop: One past the last row.
    :param pivots: Shape `(b,)`, work space.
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
            pivots=pivots,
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
