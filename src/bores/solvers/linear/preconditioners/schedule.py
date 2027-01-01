"""
The order in which threads sweep the rows of a triangular factorization without changing its result.

The rows are cut into chunks of consecutive rows. A chunk waits for the chunks before it that it
couples to, in a forward sweep, and for those after it, in a backward sweep, so every row reads the
values it would read on one thread. Threads take chunks in the order of their depth in the graph
these waits make, which keeps every wait on a chunk that some thread already has.

References:
    Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed., section 11.6 (level
        scheduling of the triangular sweeps). SIAM.

Variant: BORES schedules chunks of consecutive rows, not single rows, and a thread waits for the
chunks its own chunk needs rather than for a whole level to end.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear.atomics import STRIDE
from bores.types import Integer

__all__ = ["EMPTY_SCHEDULE", "SweepSchedule", "build_sweep_schedule"]


class SweepSchedule(typing.NamedTuple):
    """The chunks of one pattern and what each waits for, with the counters a sweep uses."""

    cut: npt.NDArray[np.int64]
    """The first row of each chunk, then the row count."""

    forward_order: npt.NDArray[np.int64]
    """The chunks in the order a forward sweep hands them out."""

    backward_order: npt.NDArray[np.int64]
    """The chunks in the order a backward sweep hands them out."""

    lower_indptr: npt.NDArray[np.int64]
    """Where the chunks each chunk waits for in a forward sweep start in `lower`."""

    lower: npt.NDArray[np.int64]
    """The chunks before a chunk that it couples to, chunk after chunk."""

    upper_indptr: npt.NDArray[np.int64]
    """Where the chunks each chunk waits for in a backward sweep start in `upper`."""

    upper: npt.NDArray[np.int64]
    """The chunks after a chunk that it couples to, chunk after chunk."""

    forward_done: npt.NDArray[np.int64]
    """Shape `(n_chunks * STRIDE,)`. The last sweep each chunk was swept forward in."""

    backward_done: npt.NDArray[np.int64]
    """Shape `(n_chunks * STRIDE,)`. The last sweep each chunk was swept backward in."""

    counters: npt.NDArray[np.int64]
    """The number of the sweep, and how many chunks have been handed out in each direction, each
    `STRIDE` entries apart."""

    scratch: npt.NDArray[np.float64]
    """Shape `(n_threads, b)`. A work vector for each thread numba can run."""

    failures: npt.NDArray[np.int64]
    """Shape `(n_threads,)`. The first row each thread could not factor, `-1` if none."""

    threads: int
    """The threads the chunks are shared between, `1` or less for none."""


EMPTY_SCHEDULE = SweepSchedule(
    **{name: np.zeros(0, dtype=np.int64) for name in SweepSchedule._fields}
    | {"scratch": np.zeros((0, 0)), "threads": 1}  # type: ignore[arg-type]
)
"""No schedule: the sweeps run on one thread."""


def order_by_depth(
    *, indptr: npt.NDArray, waits: npt.NDArray, chunks: range
) -> npt.NDArray[np.int64]:
    """The chunks sorted by how long the longest chain of waits before each is."""
    depth = np.zeros(len(chunks), dtype=np.int64)
    for chunk in chunks:
        before = waits[indptr[chunk] : indptr[chunk + 1]]
        if before.shape[0]:
            depth[chunk] = depth[before].max() + 1
    return np.argsort(depth, kind="stable").astype(np.int64)


def build_sweep_schedule(
    *,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    size: Integer,
    chunk_rows: Integer,
    threads: Integer,
) -> SweepSchedule:
    """
    Cuts the rows of a pattern into chunks and finds what each waits for.

    A chunk ends after `chunk_rows` rows, or earlier, past half that, at a row that does not
    couple to the one before it, where a line of cells ends.

    :param indptr: Row pointers of the matrix.
    :param indices: Its columns.
    :param size: The rows of a block.
    :param chunk_rows: The most rows of a chunk.
    :param threads: The threads the chunks are shared between.
    :returns: The schedule.
    """
    n_rows = int(indptr.shape[0]) - 1
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    columns = np.asarray(indices, dtype=np.int64)
    linked = np.zeros(n_rows, dtype=bool)
    linked[rows[columns == rows - 1]] = True

    longest = max(int(chunk_rows), 1)
    shortest = max(longest // 2, 1)
    starts = [0]
    for row, coupled in enumerate(linked.tolist()):
        length = row - starts[-1]
        if length >= longest or (length >= shortest and not coupled):
            starts.append(row)

    cut = np.array([*starts, n_rows], dtype=np.int64)
    count = cut.shape[0] - 1
    chunk_of = np.repeat(np.arange(count, dtype=np.int64), np.diff(cut))
    own = chunk_of[rows]
    other = chunk_of[columns]
    apart = own != other
    later = np.maximum(own, other)[apart]
    earlier = np.minimum(own, other)[apart]

    # A coupling in either direction makes the later chunk wait for the earlier one going forward,
    # and the earlier for the later going backward, so no row is changed before it has been read
    lower_keys = np.unique(later * count + earlier)
    upper_keys = np.unique(earlier * count + later)
    lower_indptr = np.searchsorted(lower_keys, np.arange(count + 1) * count).astype(np.int64)
    upper_indptr = np.searchsorted(upper_keys, np.arange(count + 1) * count).astype(np.int64)
    lower = lower_keys % count
    upper = upper_keys % count
    return SweepSchedule(
        cut=cut,
        forward_order=order_by_depth(indptr=lower_indptr, waits=lower, chunks=range(count)),
        backward_order=order_by_depth(
            indptr=upper_indptr, waits=upper, chunks=range(count - 1, -1, -1)
        ),
        lower_indptr=lower_indptr,
        lower=lower,
        upper_indptr=upper_indptr,
        upper=upper,
        forward_done=np.zeros(count * STRIDE, dtype=np.int64),
        backward_done=np.zeros(count * STRIDE, dtype=np.int64),
        counters=np.zeros(3 * STRIDE, dtype=np.int64),
        scratch=np.zeros((numba.config.NUMBA_NUM_THREADS, int(size))),  # type: ignore[attr-defined]
        failures=np.zeros(numba.config.NUMBA_NUM_THREADS, dtype=np.int64),  # type: ignore[attr-defined]
        threads=min(max(int(threads), 1), numba.config.NUMBA_NUM_THREADS),  # type: ignore[attr-defined]
    )
