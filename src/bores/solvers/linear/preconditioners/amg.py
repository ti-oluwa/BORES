"""
Algebraic multigrid by aggregation, for the pressure stage of CPR and as a preconditioner of its own.

A hierarchy is built from the pattern of a matrix and the strength of its couplings: rows are paired
with their strongest negative coupling, twice for each level, so about four to five rows make an
aggregate. The aggregates, the pattern of every level and the place in a coarse level that each fine
entry adds to are made once for a pattern. A refresh then only adds the fine values into the coarse
ones (the Galerkin product of an unsmoothed aggregation is a sum), inverts the diagonals and, if the
coarsest level is small, inverts it. A cycle is one forward Gauss-Seidel sweep down from zero and one
backward sweep up, which makes it a fixed linear operator.

A level holds blocks of `b` by `b` values: one for the pressure stage of CPR, the model's block size
when the hierarchy is a preconditioner of the coupled system. Every kernel takes the `block` tag of
`bores.solvers.linear.dense` for that size.

All levels are held in flat arrays: a row of level `l` has the global index `row_offsets[l] + local`,
and its entries are global too, so a sweep reads one `indptr` and one `indices`.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.dense import invert_block
from bores.types import Integer, Number

__all__ = [
    "AMG_SMOOTHERS",
    "COARSE_SWEEPS",
    "DENSE_COARSE_LIMIT",
    "JACOBI_DAMPING",
    "MAXIMUM_LEVELS",
    "SMOOTHER_GAUSS_SEIDEL",
    "SMOOTHER_JACOBI",
    "STALL_RATIO",
    "AmgData",
    "AmgLevels",
    "apply_vcycle",
    "build_amg_data",
    "build_empty_amg_data",
    "build_levels",
    "refresh_hierarchy",
]

SMOOTHER_GAUSS_SEIDEL = 0
"""The smoother kind of forward Gauss-Seidel down and backward Gauss-Seidel up."""

SMOOTHER_JACOBI = 1
"""The smoother kind of damped Jacobi, which runs on all threads."""

AMG_SMOOTHERS: typing.Mapping[str, int] = {
    "gauss_seidel": SMOOTHER_GAUSS_SEIDEL,
    "jacobi": SMOOTHER_JACOBI,
}
"""The smoother kind of each smoother name this module supports."""

JACOBI_DAMPING = 2.0 / 3.0
"""The factor a damped Jacobi sweep multiplies the inverted diagonal by."""

JACOBI_CHUNK_ROWS = 1024
"""The rows of one chunk of a Jacobi sweep. Chunks are cut by row number only, so a sweep is the same
on any number of threads."""

MAXIMUM_LEVELS = 20
"""The most levels a hierarchy has."""

STALL_RATIO = 0.8
"""A level that keeps more than this fraction of its rows after two pairing passes is not coarsened:
the hierarchy ends above it."""

DENSE_COARSE_LIMIT = 400
"""The most unknowns of the coarsest level that are factored. A larger one is swept instead."""

COARSE_SWEEPS = 4
"""The symmetric Gauss-Seidel sweeps that solve a coarsest level that is not factored."""

DEFAULT_STRENGTH_THRESHOLD = 0.25
"""The fraction of a row's strongest negative coupling that a coupling must reach to pair rows."""

PAIRING_PASSES = 2
"""The pairing passes of one level."""


class AmgLevels(typing.NamedTuple):
    """The structure of a hierarchy, before its arrays are allocated."""

    indptrs: list[npt.NDArray[np.int32]]
    """The row pointers of each level."""

    indices: list[npt.NDArray[np.int32]]
    """The columns of each level, local to the level."""

    slots: list[npt.NDArray[np.int32]]
    """For each level but the last, the entry of the next level each entry adds to."""

    aggregates: list[npt.NDArray[np.int32]]
    """For each level but the last, the row of the next level each row belongs to."""


class AmgData(typing.NamedTuple):
    """A hierarchy as the kernels read it."""

    row_offsets: npt.NDArray[np.int64]
    """Shape `(levels + 1,)`. The global index of the first row of each level."""

    entry_offsets: npt.NDArray[np.int64]
    """Shape `(levels + 1,)`. The global index of the first entry of each level."""

    indptr: npt.NDArray[np.int32]
    """Shape `(rows + 1,)`. Global row pointers."""

    indices: npt.NDArray[np.int32]
    """Shape `(entries,)`. Global columns, sorted within a row."""

    diagonal: npt.NDArray[np.int32]
    """Shape `(rows,)`. The global entry of each row's diagonal block."""

    slots: npt.NDArray[np.int32]
    """For each entry of the levels above the coarsest, the global entry it adds to."""

    aggregates: npt.NDArray[np.int32]
    """For each row of the levels above the coarsest, the global row it belongs to."""

    values: npt.NDArray[np.float64]
    """Shape `(entries, b, b)`. The blocks of every level."""

    inverses: npt.NDArray[np.float64]
    """Shape `(rows, b, b)`. The inverted diagonal blocks of every level."""

    coarse_inverse: npt.NDArray[np.float64]
    """Shape `(c, c)`. The inverse of the coarsest level as a dense matrix, `c` its unknowns, or
    `(0, 0)` when it is swept."""

    solution: npt.NDArray[np.float64]
    """Shape `(rows * b,)`. The solution of every level."""

    rhs: npt.NDArray[np.float64]
    """Shape `(rows * b,)`. The right-hand side of every level."""

    scratch: npt.NDArray[np.float64]
    """Shape `(rows * b,)`. Work space of the Jacobi smoother."""

    smoother: Integer
    """The smoother kind."""


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def pair_rows(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    strengths: npt.NDArray,
    threshold: Number,
    aggregates: npt.NDArray,
) -> Integer:
    """
    Pairs rows in order, each free row with the free neighbour it is most strongly and negatively
    coupled to, if that coupling is at least `threshold` of its strongest. A row whose strong
    neighbours are all taken joins the aggregate of its strongest one, and a row with no negative
    coupling is an aggregate of its own.

    :param indptr: Row pointers.
    :param indices: Columns.
    :param strengths: The coupling of each entry: negative for a coupling that attracts.
    :param threshold: The fraction of the strongest coupling a partner must reach.
    :param aggregates: The aggregate of each row, written.
    :returns: The number of aggregates.
    """
    n = indptr.shape[0] - 1
    for row in range(n):
        aggregates[row] = -1
    count = 0
    for row in range(n):
        if aggregates[row] >= 0:
            continue
        best = -1
        best_value = 0.0
        strongest = 0.0
        strongest_column = -1
        for entry in range(indptr[row], indptr[row + 1]):
            column = indices[entry]
            if column == row:
                continue
            value = -strengths[entry]
            if value > strongest:
                strongest = value
                strongest_column = column
            if aggregates[column] < 0 and value > best_value:
                best_value = value
                best = column

        if best >= 0 and best_value >= threshold * strongest:
            aggregates[row] = count
            aggregates[best] = count
            count += 1
        elif strongest_column >= 0:
            aggregates[row] = aggregates[strongest_column]
            if aggregates[row] < 0:
                aggregates[row] = count
                aggregates[strongest_column] = count
                count += 1
        else:
            aggregates[row] = count
            count += 1
    return count


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def build_coarse_pattern(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    aggregates: npt.NDArray,
    count: Integer,
    slots: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Makes the pattern of the coarse matrix of an aggregation, with sorted columns, and records the
    entry of it each fine entry adds to.

    :param indptr: Row pointers of the fine matrix.
    :param indices: Columns of the fine matrix.
    :param aggregates: The aggregate of each fine row.
    :param count: The number of aggregates.
    :param slots: The coarse entry of each fine entry, written.
    :returns: The row pointers and columns of the coarse matrix.
    """
    n = indptr.shape[0] - 1
    starts = np.zeros(count + 1, dtype=np.int32)
    for row in range(n):
        starts[aggregates[row] + 1] += 1
    for c in range(count):
        starts[c + 1] += starts[c]

    members = np.empty(n, dtype=np.int32)
    fill = starts[:-1].copy()
    for row in range(n):
        members[fill[aggregates[row]]] = row
        fill[aggregates[row]] += 1

    coarse_indptr = np.zeros(count + 1, dtype=np.int32)
    marks = np.full(count, -1, dtype=np.int32)
    coarse_indices = np.empty(indptr[n], dtype=np.int32)
    total = 0
    for c in range(count):
        first = total
        for m in range(starts[c], starts[c + 1]):
            row = members[m]
            for entry in range(indptr[row], indptr[row + 1]):
                column = aggregates[indices[entry]]
                if marks[column] < first:
                    marks[column] = total
                    coarse_indices[total] = column
                    total += 1

        coarse_indices[first:total] = np.sort(coarse_indices[first:total])
        for q in range(first, total):
            marks[coarse_indices[q]] = q

        for m in range(starts[c], starts[c + 1]):
            row = members[m]
            for entry in range(indptr[row], indptr[row + 1]):
                slots[entry] = marks[aggregates[indices[entry]]]
        coarse_indptr[c + 1] = total
    return coarse_indptr, coarse_indices[:total].copy()


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sum_into_slots(values: npt.NDArray, slots: npt.NDArray, out: npt.NDArray) -> None:
    """
    Adds each fine value to the coarse entry it belongs to.

    :param values: The fine values.
    :param slots: The coarse entry of each fine entry.
    :param out: The coarse values, written.
    """
    for k in range(out.shape[0]):
        out[k] = 0.0
    for e in range(slots.shape[0]):
        out[slots[e]] += values[e]


def build_levels(
    *,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    strengths: npt.NDArray,
    threshold: Number = DEFAULT_STRENGTH_THRESHOLD,
    maximum_coarse_rows: Integer = 100,
) -> AmgLevels:
    """
    Builds the levels of a hierarchy by pairwise aggregation, on one thread.

    :param indptr: The row pointers of the finest level.
    :param indices: Its columns, sorted within a row.
    :param strengths: The coupling of each entry, negative for one that attracts.
    :param threshold: The fraction of a row's strongest coupling a partner must reach.
    :param maximum_coarse_rows: The rows at or below which a level is the coarsest.
    :returns: The structure of every level.
    """
    levels = AmgLevels(indptrs=[], indices=[], slots=[], aggregates=[])
    current_indptr = np.ascontiguousarray(indptr, dtype=np.int32)
    current_indices = np.ascontiguousarray(indices, dtype=np.int32)
    current_strengths = np.ascontiguousarray(strengths, dtype=np.float64)

    while True:
        rows = int(current_indptr.shape[0]) - 1
        if rows <= maximum_coarse_rows or len(levels.slots) >= MAXIMUM_LEVELS - 1:
            break

        aggregate = np.arange(rows, dtype=np.int32)
        slot = np.arange(int(current_indptr[-1]), dtype=np.int32)
        coarse_indptr, coarse_indices, coarse_strengths = (
            current_indptr,
            current_indices,
            current_strengths,
        )
        count = rows
        for _ in range(PAIRING_PASSES):
            step_aggregate = np.empty(coarse_indptr.shape[0] - 1, dtype=np.int32)
            new_count = pair_rows(
                indptr=coarse_indptr,
                indices=coarse_indices,
                strengths=coarse_strengths,
                threshold=float(threshold),
                aggregates=step_aggregate,
            )
            step_slot = np.empty(int(coarse_indptr[-1]), dtype=np.int32)
            next_indptr, next_indices = build_coarse_pattern(
                indptr=coarse_indptr,
                indices=coarse_indices,
                aggregates=step_aggregate,
                count=new_count,
                slots=step_slot,
            )
            next_strengths = np.zeros(next_indices.shape[0], dtype=np.float64)
            sum_into_slots(values=coarse_strengths, slots=step_slot, out=next_strengths)
            aggregate = step_aggregate[aggregate]
            slot = step_slot[slot]
            coarse_indptr, coarse_indices, coarse_strengths = (
                next_indptr,
                next_indices,
                next_strengths,
            )
            count = new_count

        if count > STALL_RATIO * rows or count < 2:
            break
        levels.indptrs.append(current_indptr)
        levels.indices.append(current_indices)
        levels.slots.append(slot)
        levels.aggregates.append(aggregate)
        current_indptr, current_indices, current_strengths = (
            coarse_indptr,
            coarse_indices,
            coarse_strengths,
        )

    levels.indptrs.append(current_indptr)
    levels.indices.append(current_indices)
    return levels


def build_amg_data(
    *, levels: AmgLevels, size: Integer, smoother: Integer = SMOOTHER_GAUSS_SEIDEL
) -> AmgData:
    """
    Allocates the flat arrays of a hierarchy for its levels.

    :param levels: The structure of the levels.
    :param size: The block size of its values.
    :param smoother: The smoother kind.
    :returns: The hierarchy, with its values zero.
    """
    count = len(levels.indptrs)
    row_offsets = np.zeros(count + 1, dtype=np.int64)
    entry_offsets = np.zeros(count + 1, dtype=np.int64)
    for level in range(count):
        row_offsets[level + 1] = row_offsets[level] + levels.indptrs[level].shape[0] - 1
        entry_offsets[level + 1] = entry_offsets[level] + levels.indices[level].shape[0]

    rows = int(row_offsets[-1])
    entries = int(entry_offsets[-1])
    indptr = np.concatenate(
        [levels.indptrs[level][:-1] + entry_offsets[level] for level in range(count)]
        + [entry_offsets[-1:]]
    ).astype(np.int32)
    indices = np.concatenate([
        levels.indices[level] + row_offsets[level] for level in range(count)
    ]).astype(np.int32)
    row_of_entry = np.repeat(np.arange(rows, dtype=np.int32), np.diff(indptr))
    diagonal = np.flatnonzero(indices == row_of_entry).astype(np.int32)
    if diagonal.shape[0] != rows:
        raise ValidationError("Every row of a multigrid level needs a diagonal entry.")

    slots = (
        np.concatenate([
            levels.slots[level] + entry_offsets[level + 1] for level in range(count - 1)
        ]).astype(np.int32)
        if count > 1
        else np.zeros(0, dtype=np.int32)
    )
    aggregates = (
        np.concatenate([
            levels.aggregates[level] + row_offsets[level + 1] for level in range(count - 1)
        ]).astype(np.int32)
        if count > 1
        else np.zeros(0, dtype=np.int32)
    )
    coarse_rows = int(row_offsets[-1] - row_offsets[-2])
    dense = coarse_rows * int(size) <= DENSE_COARSE_LIMIT
    unknowns = coarse_rows * int(size) if dense else 0
    return AmgData(
        row_offsets=row_offsets,
        entry_offsets=entry_offsets,
        indptr=indptr,
        indices=indices,
        diagonal=diagonal,
        slots=slots,
        aggregates=aggregates,
        values=np.zeros((entries, int(size), int(size))),
        inverses=np.zeros((rows, int(size), int(size))),
        coarse_inverse=np.zeros((unknowns, unknowns)),
        solution=np.zeros(rows * int(size)),
        rhs=np.zeros(rows * int(size)),
        scratch=np.zeros(rows * int(size)),
        smoother=int(smoother),
    )


def build_empty_amg_data() -> AmgData:
    """
    A hierarchy of no levels, for a preconditioner that has none, so that every preconditioner has
    the same type.

    :returns: Arrays of no entries.
    """
    return AmgData(
        row_offsets=np.zeros(1, dtype=np.int64),
        entry_offsets=np.zeros(1, dtype=np.int64),
        indptr=np.zeros(1, dtype=np.int32),
        indices=np.zeros(0, dtype=np.int32),
        diagonal=np.zeros(0, dtype=np.int32),
        slots=np.zeros(0, dtype=np.int32),
        aggregates=np.zeros(0, dtype=np.int32),
        values=np.zeros((0, 1, 1)),
        inverses=np.zeros((0, 1, 1)),
        coarse_inverse=np.zeros((0, 0)),
        solution=np.zeros(0),
        rhs=np.zeros(0),
        scratch=np.zeros(0),
        smoother=SMOOTHER_GAUSS_SEIDEL,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def invert_coarsest(block: tuple, data: AmgData, work: npt.NDArray) -> Integer:
    """
    Inverts the coarsest level as a dense matrix, by Gauss-Jordan elimination with partial pivoting.

    :param block: The block size tag.
    :param data: The hierarchy, whose coarse inverse is written.
    :param work: Shape `(c, 2 c)`, work space.
    :returns: `0`, or `1` if the level cannot be inverted.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    first = data.row_offsets[levels - 1]
    rows = data.row_offsets[levels] - first
    n = rows * size
    for r in range(n):
        for c in range(2 * n):
            work[r, c] = 0.0
        work[r, n + r] = 1.0
    for row in range(rows):
        for entry in range(data.indptr[first + row], data.indptr[first + row + 1]):
            column = data.indices[entry] - first
            for a in range(size):
                for c in range(size):
                    work[row * size + a, column * size + c] += data.values[entry, a, c]

    for c in range(n):
        pivot = c
        for r in range(c + 1, n):
            if abs(work[r, c]) > abs(work[pivot, c]):
                pivot = r
        if work[pivot, c] == 0.0 or not np.isfinite(work[pivot, c]):
            return 1
        if pivot != c:
            for j in range(2 * n):
                swap = work[c, j]
                work[c, j] = work[pivot, j]
                work[pivot, j] = swap
        factor = 1.0 / work[c, c]
        for j in range(c, 2 * n):
            work[c, j] *= factor
        for r in range(n):
            if r != c and work[r, c] != 0.0:
                factor = work[r, c]
                for j in range(c, 2 * n):
                    work[r, j] -= factor * work[c, j]
    for r in range(n):
        for c in range(n):
            data.coarse_inverse[r, c] = work[r, n + c]
    return 0


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def refresh_hierarchy(block: tuple, data: AmgData, work: npt.NDArray) -> tuple[Integer, Integer]:
    """
    Refreshes a hierarchy after the values of its finest level are written: sums every level into
    the next, inverts the diagonals and, if the coarsest level is small, inverts it.

    :param block: The block size tag.
    :param data: The hierarchy, with its finest values written.
    :param work: Shape `(c, 2 c)`, work space of the coarsest inversion, `(0, 0)` if it is swept.
    :returns: The first global row whose diagonal block cannot be inverted, `-1` if none, and
        `0` or `1` if the coarsest level cannot be inverted.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    first_coarse_entry = data.entry_offsets[1]
    for e in range(first_coarse_entry, data.values.shape[0]):
        for a in range(size):
            for c in range(size):
                data.values[e, a, c] = 0.0
    for e in range(data.slots.shape[0]):
        target = data.slots[e]
        for a in range(size):
            for c in range(size):
                data.values[target, a, c] += data.values[e, a, c]

    first_failure = -1
    for row in range(data.diagonal.shape[0]):
        failed = invert_block(
            block=block,
            source=data.values,
            source_index=data.diagonal[row],
            out=data.inverses,
            out_index=row,
        )
        if failed != 0 and first_failure < 0:
            first_failure = row

    coarse_failed = 0
    if data.coarse_inverse.shape[0] > 0 and levels > 0:
        coarse_failed = invert_coarsest(block=block, data=data, work=work)
    return first_failure, coarse_failed


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_row(
    block: tuple, data: AmgData, row: Integer, damping: Number, include_upper: bool
) -> None:
    """
    Sets the solution of one row to `x_r = D^-1 (b_r - sum of A_rj x_j)` over the neighbours `j`
    other than the row, or over those before it only.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param row: The global row.
    :param damping: The factor the update is multiplied by.
    :param include_upper: Whether the neighbours after the row are included.
    """
    size = len(block)
    base = row * size
    x = data.solution
    for a in range(size):
        data.scratch[base + a] = data.rhs[base + a]
    for entry in range(data.indptr[row], data.indptr[row + 1]):
        column = data.indices[entry]
        if column == row:
            continue
        if column > row and not include_upper:
            break
        column_base = column * size
        for a in range(size):
            total = data.scratch[base + a]
            for c in range(size):
                total -= data.values[entry, a, c] * x[column_base + c]
            data.scratch[base + a] = total
    for a in range(size):
        total = 0.0
        for c in range(size):
            total += data.inverses[row, a, c] * data.scratch[base + c]
        x[base + a] = damping * total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def restrict_upper_residual(block: tuple, data: AmgData, row: Integer) -> None:
    """
    After a forward sweep from zero the residual of a row is minus its upper part times the solution.
    Adds it to the right-hand side of the row's aggregate.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param row: The global row.
    """
    size = len(block)
    target = data.aggregates[row] * size
    for entry in range(data.indptr[row + 1] - 1, data.indptr[row] - 1, -1):
        column = data.indices[entry]
        if column <= row:
            break
        column_base = column * size
        for a in range(size):
            total = 0.0
            for c in range(size):
                total += data.values[entry, a, c] * data.solution[column_base + c]
            data.rhs[target + a] -= total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_coarsest(block: tuple, data: AmgData) -> None:
    """
    Solves the coarsest level with its dense inverse: its solution is the inverse times its
    right-hand side.

    :param block: The block size tag.
    :param data: The hierarchy.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    first = data.row_offsets[levels - 1] * size
    n = data.coarse_inverse.shape[0]
    for r in range(n):
        total = 0.0
        for c in range(n):
            total += data.coarse_inverse[r, c] * data.rhs[first + c]
        data.solution[first + r] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_coarsest(block: tuple, data: AmgData) -> None:
    """
    Solves a coarsest level that is not factored by symmetric Gauss-Seidel sweeps from zero.

    :param block: The block size tag.
    :param data: The hierarchy.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    first = data.row_offsets[levels - 1]
    last = data.row_offsets[levels]
    for k in range(first * size, last * size):
        data.solution[k] = 0.0
    for _ in range(COARSE_SWEEPS):
        for row in range(first, last):
            solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)
        for row in range(last - 1, first - 1, -1):
            solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def jacobi_chunk(
    block: tuple, data: AmgData, start: Integer, stop: Integer, from_zero: bool
) -> None:
    """
    Writes into the scratch vector the update of a damped Jacobi sweep for the rows `start` to
    `stop`: `D^-1 (b - A x)`, with `x` taken as zero when it is the first sweep of a level.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param start: The first global row.
    :param stop: One past the last global row.
    :param from_zero: Whether the solution of the level is zero.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            data.scratch[base + a] = data.rhs[base + a]
            if from_zero:
                data.solution[base + a] = 0.0
        if not from_zero:
            for entry in range(data.indptr[row], data.indptr[row + 1]):
                column_base = data.indices[entry] * size
                for a in range(size):
                    total = data.scratch[base + a]
                    for c in range(size):
                        total -= data.values[entry, a, c] * data.solution[column_base + c]
                    data.scratch[base + a] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_jacobi_chunk(block: tuple, data: AmgData, start: Integer, stop: Integer) -> None:
    """
    Adds the damped Jacobi update held in the scratch vector to the solution, for the rows `start`
    to `stop`.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param start: The first global row.
    :param stop: One past the last global row.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            total = 0.0
            for c in range(size):
                total += data.inverses[row, a, c] * data.scratch[base + c]
            data.solution[base + a] += JACOBI_DAMPING * total


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def compute_jacobi_updates(
    block: tuple, data: AmgData, first: Integer, last: Integer, from_zero: bool
) -> None:
    """
    Fills the scratch vector with the update of a damped Jacobi sweep of the rows `first` to `last`,
    on all threads in fixed chunks. It is a function of its own so that the loop that applies the
    update cannot be fused with it.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    :param from_zero: Whether the solution of the level is zero.
    """
    chunks = (last - first + JACOBI_CHUNK_ROWS - 1) // JACOBI_CHUNK_ROWS
    for q in numba.prange(chunks):
        start = first + q * JACOBI_CHUNK_ROWS
        jacobi_chunk(
            block=block,
            data=data,
            start=start,
            stop=min(last, start + JACOBI_CHUNK_ROWS),
            from_zero=from_zero,
        )


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def add_jacobi_updates(block: tuple, data: AmgData, first: Integer, last: Integer) -> None:
    """
    Adds the damped updates in the scratch vector to the solution of the rows `first` to `last`.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    """
    chunks = (last - first + JACOBI_CHUNK_ROWS - 1) // JACOBI_CHUNK_ROWS
    for q in numba.prange(chunks):
        start = first + q * JACOBI_CHUNK_ROWS
        apply_jacobi_chunk(
            block=block, data=data, start=start, stop=min(last, start + JACOBI_CHUNK_ROWS)
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def jacobi_sweep(
    block: tuple, data: AmgData, first: Integer, last: Integer, from_zero: bool
) -> None:
    """
    One damped Jacobi sweep of the rows `first` to `last`: every update is computed from the
    solution as it was, then all are added.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    :param from_zero: Whether the solution of the level is zero.
    """
    compute_jacobi_updates(block=block, data=data, first=first, last=last, from_zero=from_zero)
    add_jacobi_updates(block=block, data=data, first=first, last=last)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def restrict_full_residual(block: tuple, data: AmgData, first: Integer, last: Integer) -> None:
    """
    Adds the residual `b - A x` of the rows `first` to `last` to the right-hand side of their
    aggregates.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    """
    size = len(block)
    for row in range(first, last):
        base = row * size
        target = data.aggregates[row] * size
        for a in range(size):
            total = data.rhs[base + a]
            for entry in range(data.indptr[row], data.indptr[row + 1]):
                column_base = data.indices[entry] * size
                for c in range(size):
                    total -= data.values[entry, a, c] * data.solution[column_base + c]
            data.rhs[target + a] += total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_vcycle(block: tuple, data: AmgData) -> None:
    """
    Runs one V-cycle from a zero start: the right-hand side of the finest level is in
    `data.rhs`, and its solution is left in `data.solution`.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    for level in range(levels - 1):
        first = data.row_offsets[level]
        last = data.row_offsets[level + 1]
        next_last = data.row_offsets[level + 2]
        for k in range(last * size, next_last * size):
            data.rhs[k] = 0.0
        if data.smoother == SMOOTHER_JACOBI:
            jacobi_sweep(block=block, data=data, first=first, last=last, from_zero=True)
            restrict_full_residual(block=block, data=data, first=first, last=last)
        else:
            for row in range(first, last):
                solve_row(block=block, data=data, row=row, damping=1.0, include_upper=False)
            for row in range(first, last):
                restrict_upper_residual(block=block, data=data, row=row)

    if data.coarse_inverse.shape[0] > 0:
        multiply_coarsest(block=block, data=data)
    else:
        sweep_coarsest(block=block, data=data)

    for level in range(levels - 2, -1, -1):
        first = data.row_offsets[level]
        last = data.row_offsets[level + 1]
        for row in range(first, last):
            target = data.aggregates[row] * size
            for a in range(size):
                data.solution[row * size + a] += data.solution[target + a]
        if data.smoother == SMOOTHER_JACOBI:
            jacobi_sweep(block=block, data=data, first=first, last=last, from_zero=False)
        else:
            for row in range(last - 1, first - 1, -1):
                solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)
