"""
The memory of the linear solves of a run: the matrix pattern in the form the kernels read, the work
vectors and every array the preconditioners fill. It is made for a pattern, kept while the pattern
is the same, and made again when it changes, so a solve allocates nothing once the pattern is
settled.
"""

import typing

import attrs
import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.dense import build_row_ranges, get_block_tag
from bores.solvers.linear.preconditioners.amg import AmgData, build_empty_amg_data
from bores.solvers.linear.preconditioners.schedule import SweepSchedule
from bores.solvers.linear.preconditioners.sparse_lu import SparseFactors
from bores.types import Boolean, Integer

__all__ = ["LinearWorkspace", "MatrixData", "build_linear_workspace", "start_threads"]


def start_threads() -> Integer:
    """
    Starts the numba threading layer, if it is not started yet.

    A compiled serial kernel that is loaded from the cache before any parallel kernel has run can
    crash the process when it is the first thing that uses the threads, so a workspace starts them
    when it is made.

    :returns: The number of threads numba uses.
    """
    return numba.get_num_threads()


class MatrixData(typing.NamedTuple):
    """A block matrix as the kernels read it."""

    indptr: npt.NDArray[np.int32]
    """Row pointers of the blocks."""

    indices: npt.NDArray[np.int32]
    """Block columns, sorted within a row."""

    values: npt.NDArray[np.float64]
    """Shape `(n_blocks, b, b)`. The blocks."""

    diagonal_slots: npt.NDArray[np.int32]
    """The position of each row's diagonal block."""

    ranges: npt.NDArray[np.int32]
    """The block rows where each range of a parallel loop starts."""

    counts: npt.NDArray[np.int64]
    """Shape `(2,)`. The products of the system with a vector and the preconditioner applications
    the kernels have made with this workspace. Each adds to it and none sets it, so a caller takes
    the difference over the work it measures."""


@attrs.define(slots=True, eq=False)
class LinearWorkspace:
    """
    The arrays of the linear solves of one block pattern, kept for as long as the pattern is.

    It is the Python-side holder of arrays that are made when first asked for and made again when
    their shape changes, so it is a class and not a tuple. No kernel receives it: they receive the
    tuples made from it (`MatrixData`, `PreconditionerData`, the hierarchies) and its arrays.
    """

    size: Integer
    """The unknowns per cell, which is the size of a block."""

    block: tuple[float, ...]
    """The tag that makes the kernels for `size` (`get_block_tag`)."""

    indptr: npt.NDArray[np.int32]
    """Shape `(n_rows + 1,)`. The row pointers of the blocks."""

    indices: npt.NDArray[np.int32]
    """Shape `(n_blocks,)`. The block columns, sorted within a row."""

    diagonal_slots: npt.NDArray[np.int32]
    """Shape `(n_rows,)`. The position of each row's diagonal block."""

    ranges: npt.NDArray[np.int32]
    """Shape `(n_ranges + 1,)`. The block rows where each range of a parallel loop starts."""

    inverses: npt.NDArray[np.float64]
    """Shape `(n_rows, size, size)`. The inverted diagonal blocks."""

    failures: npt.NDArray[np.int32]
    """Shape `(n_ranges,)`. The first row of each range whose diagonal block was singular."""

    vectors: dict[str, npt.NDArray[np.float64]] = attrs.field(factory=dict)
    """The work vectors, `(n_rows * size,)` each, made when a name is first asked for."""

    arrays: dict[str, npt.NDArray] = attrs.field(factory=dict)
    """The other arrays the preconditioners fill, made when a name is first asked for."""

    hierarchies: dict[str, AmgData] = attrs.field(factory=dict)
    """The multigrid hierarchies, by the preconditioner that keeps each. They are made for the
    pattern and kept with it."""

    empty_amg: AmgData = attrs.field(factory=build_empty_amg_data)
    """The hierarchy of a preconditioner that has none."""

    factors: dict[Integer, SparseFactors] = attrs.field(factory=dict)
    """The factors of the pressure matrix of CPR, by the limit of operations they were made for."""

    exact_limit: Integer = 0
    """The key in `factors` of the ones the last setup of CPR solves the pressure equations with,
    `0` where it uses the multigrid."""

    sweep_schedule: SweepSchedule | None = None
    """The chunks the ILU(0) sweeps of this pattern run on several threads by, made when first
    needed."""

    @property
    def n_rows(self) -> Integer:
        """The block rows."""
        return int(self.indptr.shape[0]) - 1

    @property
    def n_unknowns(self) -> Integer:
        """The unknowns: `size` for each block row."""
        return self.n_rows * self.size

    def matches(self, *, indptr: npt.NDArray, indices: npt.NDArray) -> Boolean:
        """
        Whether a matrix has the pattern this workspace was made for.

        :param indptr: The row pointers of the matrix.
        :param indices: The block columns of the matrix.
        :returns: `True` if the pattern is the same.
        """
        if indptr is self.indptr and indices is self.indices:
            return True
        return (
            indptr.shape == self.indptr.shape
            and indices.shape == self.indices.shape
            and bool(np.array_equal(indptr, self.indptr))
            and bool(np.array_equal(indices, self.indices))
        )

    def get_matrix(self, *, values: npt.NDArray[np.float64]) -> MatrixData:
        """
        The matrix of this pattern with the given blocks.

        :param values: Shape `(n_blocks, size, size)` float64, C-contiguous.
        :returns: The arrays the kernels read.
        """
        return MatrixData(
            indptr=self.indptr,
            indices=self.indices,
            values=values,
            diagonal_slots=self.diagonal_slots,
            ranges=self.ranges,
            counts=self.get_array(name="counts", shape=(2,), dtype=np.int64),  # type: ignore[arg-type]
        )

    def get_array(
        self, *, name: str, shape: tuple[int, ...], dtype: npt.DTypeLike = np.float64
    ) -> npt.NDArray:
        """
        An array a preconditioner fills, made on the first request and the same array every time
        after, as long as the shape is the same.

        :param name: What the array is called by the preconditioner that uses it.
        :param shape: Its shape.
        :param dtype: Its type.
        :returns: A zero-filled array on the first request, with whatever the last use left in it
            after.
        """
        array = self.arrays.get(name)
        if array is None or array.shape != shape or array.dtype != np.dtype(dtype):
            array = np.zeros(shape, dtype=dtype)
            self.arrays[name] = array
        return array

    def get_vector(self, name: str) -> npt.NDArray[np.float64]:
        """
        A work vector, made on the first request and the same array every time after.

        :param name: What the vector is called by the solver that uses it.
        :returns: A float64 array of `n_unknowns` values, with whatever the last use left in it.
        """
        vector = self.vectors.get(name)
        if vector is None:
            vector = np.zeros(self.n_unknowns, dtype=np.float64)
            self.vectors[name] = vector
        return vector


def find_diagonal_slots(
    *, indptr: npt.NDArray[np.int32], indices: npt.NDArray[np.int32]
) -> npt.NDArray[np.int32]:
    """
    Finds the diagonal block of every row.

    :param indptr: The row pointers.
    :param indices: The block columns.
    :returns: The position of each row's diagonal block.
    :raises ValidationError: If a row has no diagonal block.
    """
    n_rows = int(indptr.shape[0]) - 1
    rows = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(indptr))
    slots = np.flatnonzero(indices == rows).astype(np.int32)
    if slots.shape[0] != n_rows:
        raise ValidationError(
            f"The block pattern of the linear system has {slots.shape[0]} diagonal blocks for "
            f"{n_rows} rows: every row needs exactly one."
        )
    return slots


def build_linear_workspace(
    *, indptr: npt.NDArray, indices: npt.NDArray, size: Integer
) -> LinearWorkspace:
    """
    Makes the workspace of a block pattern.

    :param indptr: The row pointers of the blocks.
    :param indices: The block columns, sorted within a row.
    :param size: The unknowns per cell.
    :returns: The workspace, with its arrays allocated.
    :raises ValidationError: If the size is not supported or a row has no diagonal block.
    """
    start_threads()
    block = get_block_tag(size=size)
    kept_indptr = np.ascontiguousarray(indptr, dtype=np.int32).copy()
    kept_indices = np.ascontiguousarray(indices, dtype=np.int32).copy()
    n_rows = int(kept_indptr.shape[0]) - 1
    ranges = build_row_ranges(indptr=kept_indptr)
    return LinearWorkspace(
        size=int(size),
        block=block,
        indptr=kept_indptr,
        indices=kept_indices,
        diagonal_slots=find_diagonal_slots(indptr=kept_indptr, indices=kept_indices),
        ranges=ranges,
        inverses=np.zeros((n_rows, int(size), int(size)), dtype=np.float64),
        failures=np.full(ranges.shape[0] - 1, -1, dtype=np.int32),
    )
