"""
Algebraic multigrid by aggregation, for the pressure stage of CPR and as a preconditioner of its own.

A hierarchy is built from the pattern of a matrix and the strength of its couplings: rows are paired
with their strongest negative coupling, twice for each level, so about four to five rows make an
aggregate. The aggregates, the pattern of every level and the place in a coarse level that each fine
entry adds to are made once for a pattern. A refresh then only adds the fine values into the coarse
ones (the Galerkin product of an unsmoothed aggregation is a sum), inverts the diagonals and, if the
coarsest level is small, inverts it. A cycle is one forward Gauss-Seidel sweep down from zero and one
backward sweep up, which makes it a fixed linear operator. The K-cycle (`apply_kcycle`) solves every
level below the finest by two flexible Krylov steps instead, and is not linear.

A level holds blocks of `b` by `b` values: one for the pressure stage of CPR, the model's block size
when the hierarchy is a preconditioner of the coupled system. Every kernel takes the `block` tag of
`bores.solvers.linear.dense` for that size.

All levels are held in flat arrays: a row of level `l` has the global index `row_offsets[l] + local`,
and its entries are global too, so a sweep reads one `indptr` and one `indices`.

References:
    Notay, Y. (2010). An aggregation-based algebraic multigrid method. Electronic Transactions on
        Numerical Analysis 37, 123-146 (to verify that this is the pairing variant used).

Method: aggregation multigrid with unsmoothed aggregates found by pairing rows with their strongest
negative coupling, twice per level, and a Galerkin product that is a sum of the fine values. The
default cycle is a symmetric Gauss-Seidel V-cycle, a linear operator; the K-cycle of the paper is
an option.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.dense import invert_block
from bores.types import Integer, Number

__all__ = [
    "AMG_CYCLES",
    "AMG_SMOOTHERS",
    "COARSE_SWEEPS",
    "DENSE_COARSE_LIMIT",
    "GAUSS_SEIDEL_SMOOTHER",
    "JACOBI_DAMPING",
    "JACOBI_SMOOTHER",
    "K_CYCLE",
    "MAXIMUM_LEVELS",
    "STALL_RATIO",
    "V_CYCLE",
    "AmgData",
    "AmgLevels",
    "AmgParameters",
    "apply_kcycle",
    "apply_vcycle",
    "build_amg_data",
    "build_empty_amg_data",
    "build_levels",
    "get_amg_parameters",
    "refresh_hierarchy",
]

GAUSS_SEIDEL_SMOOTHER = 0
"""The smoother kind of forward Gauss-Seidel down and backward Gauss-Seidel up."""

JACOBI_SMOOTHER = 1
"""The smoother kind of damped Jacobi, which runs on all threads."""

AMG_SMOOTHERS: typing.Mapping[str, int] = {
    "gauss_seidel": GAUSS_SEIDEL_SMOOTHER,
    "jacobi": JACOBI_SMOOTHER,
}
"""The smoother kind of each smoother name this module supports."""

V_CYCLE = 0
"""The cycle that visits each level once on the way down and once on the way up."""

K_CYCLE = 1
"""The cycle that solves every level below the finest by two flexible Krylov steps."""

AMG_CYCLES: typing.Mapping[str, int] = {
    "v": V_CYCLE,
    "k": K_CYCLE,
}
"""The kind of each cycle name."""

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

POST_SWEEPS = 1
"""The smoothing sweeps of a level on the way up of a cycle."""

DEFAULT_MAXIMUM_COARSE_ROWS = 100
"""The rows at or below which a level is the coarsest."""


class AmgParameters(typing.NamedTuple):
    """The tunables of a hierarchy and its cycle, as the kernels read them."""

    smoother: int
    """The smoother kind, a value of `AMG_SMOOTHERS`."""

    damping: float
    """The factor a damped Jacobi sweep multiplies the inverted diagonal by."""

    chunk_rows: int
    """The rows of one chunk of a Jacobi sweep."""

    post_sweeps: int
    """The smoothing sweeps of a level on the way up of a cycle."""

    coarse_sweeps: int
    """The symmetric Gauss-Seidel sweeps that solve a coarsest level that is not factored."""

    dense_coarse_limit: int
    """The most unknowns of the coarsest level that are factored."""

    strength_threshold: float
    """The fraction of a row's strongest negative coupling that a coupling must reach to pair rows."""

    maximum_coarse_rows: int
    """The rows at or below which a level is the coarsest."""

    maximum_levels: int
    """The most levels."""

    stall_ratio: float
    """The fraction of its rows above which a pair of passes does not coarsen a level."""

    pairing_passes: int
    """The pairing passes of one level."""

    cycle: int
    """The cycle, a value of `AMG_CYCLES`."""


def get_amg_parameters(
    *,
    smoother: str = "gauss_seidel",
    damping: Number = JACOBI_DAMPING,
    chunk_rows: Integer = JACOBI_CHUNK_ROWS,
    post_sweeps: Integer = POST_SWEEPS,
    coarse_sweeps: Integer = COARSE_SWEEPS,
    dense_coarse_limit: Integer = DENSE_COARSE_LIMIT,
    strength_threshold: Number = DEFAULT_STRENGTH_THRESHOLD,
    maximum_coarse_rows: Integer = DEFAULT_MAXIMUM_COARSE_ROWS,
    maximum_levels: Integer = MAXIMUM_LEVELS,
    stall_ratio: Number = STALL_RATIO,
    pairing_passes: Integer = PAIRING_PASSES,
    cycle: str = "v",
) -> AmgParameters:
    """
    Makes the parameters of a hierarchy, each of the type the kernels are compiled for.

    :param smoother: A key of `AMG_SMOOTHERS`.
    :param damping: See `AmgParameters.damping`.
    :param chunk_rows: See `AmgParameters.chunk_rows`.
    :param post_sweeps: See `AmgParameters.post_sweeps`.
    :param coarse_sweeps: See `AmgParameters.coarse_sweeps`.
    :param dense_coarse_limit: See `AmgParameters.dense_coarse_limit`.
    :param strength_threshold: See `AmgParameters.strength_threshold`.
    :param maximum_coarse_rows: See `AmgParameters.maximum_coarse_rows`.
    :param maximum_levels: See `AmgParameters.maximum_levels`.
    :param stall_ratio: See `AmgParameters.stall_ratio`.
    :param pairing_passes: See `AmgParameters.pairing_passes`.
    :param cycle: A key of `AMG_CYCLES`.
    :returns: The parameters.
    :raises ValidationError: If the smoother is not a key of `AMG_SMOOTHERS`, or the cycle of
        `AMG_CYCLES`.
    """
    if smoother not in AMG_SMOOTHERS:
        raise ValidationError(
            f"The smoother {smoother!r} is unknown: the smoothers are {list(AMG_SMOOTHERS)}."
        )
    if cycle not in AMG_CYCLES:
        raise ValidationError(
            f"The cycle {cycle!r} is unknown: the cycles are {list(AMG_CYCLES)}."
        )
    return AmgParameters(
        smoother=int(AMG_SMOOTHERS[smoother]),
        damping=float(damping),
        chunk_rows=int(chunk_rows),
        post_sweeps=int(post_sweeps),
        coarse_sweeps=int(coarse_sweeps),
        dense_coarse_limit=int(dense_coarse_limit),
        strength_threshold=float(strength_threshold),
        maximum_coarse_rows=int(maximum_coarse_rows),
        maximum_levels=int(maximum_levels),
        stall_ratio=float(stall_ratio),
        pairing_passes=int(pairing_passes),
        cycle=int(AMG_CYCLES[cycle]),
    )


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


DEFAULT_PARAMETERS = get_amg_parameters()
"""The parameters of a hierarchy made with the constants of this module."""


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

    kwork: npt.NDArray[np.float64]
    """Shape `(4, rows * b)` for the K-cycle, its two directions and their products on every level,
    `(4, 0)` for the V-cycle."""

    ksteps: npt.NDArray[np.int64]
    """Shape `(levels,)`. The flexible steps the K-cycle has made on each level."""

    kscalars: npt.NDArray[np.float64]
    """Shape `(levels, 3)`. The square norm of each level's right-hand side, the K-cycle's first
    step length and the square norm of its first product."""

    parameters: AmgParameters
    """The tunables the hierarchy was built with."""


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
    parameters: AmgParameters,
) -> AmgLevels:
    """
    Builds the levels of a hierarchy by pairwise aggregation, on one thread.

    :param indptr: The row pointers of the finest level.
    :param indices: Its columns, sorted within a row.
    :param strengths: The coupling of each entry, negative for one that attracts.
    :param parameters: The tunables: the strength threshold, the coarse rows, the levels, the
        stall ratio and the pairing passes.
    :returns: The structure of every level.
    """
    levels = AmgLevels(indptrs=[], indices=[], slots=[], aggregates=[])
    current_indptr = np.ascontiguousarray(indptr, dtype=np.int32)
    current_indices = np.ascontiguousarray(indices, dtype=np.int32)
    current_strengths = np.ascontiguousarray(strengths, dtype=np.float64)

    while True:
        rows = int(current_indptr.shape[0]) - 1
        if (
            rows <= parameters.maximum_coarse_rows
            or len(levels.slots) >= parameters.maximum_levels - 1
        ):
            break

        aggregate = np.arange(rows, dtype=np.int32)
        slot = np.arange(int(current_indptr[-1]), dtype=np.int32)
        coarse_indptr, coarse_indices, coarse_strengths = (
            current_indptr,
            current_indices,
            current_strengths,
        )
        count = rows
        for _ in range(parameters.pairing_passes):
            step_aggregate = np.empty(coarse_indptr.shape[0] - 1, dtype=np.int32)
            new_count = pair_rows(
                indptr=coarse_indptr,
                indices=coarse_indices,
                strengths=coarse_strengths,
                threshold=parameters.strength_threshold,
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

        if count > parameters.stall_ratio * rows or count < 2:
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


def build_amg_data(*, levels: AmgLevels, size: Integer, parameters: AmgParameters) -> AmgData:
    """
    Allocates the flat arrays of a hierarchy for its levels.

    :param levels: The structure of the levels.
    :param size: The block size of its values.
    :param parameters: The tunables, kept in the hierarchy.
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
    dense = coarse_rows * int(size) <= parameters.dense_coarse_limit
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
        kwork=np.zeros((4, rows * int(size) if parameters.cycle == K_CYCLE else 0)),
        ksteps=np.zeros(count, dtype=np.int64),
        kscalars=np.zeros((count, 3)),
        parameters=parameters,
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
        kwork=np.zeros((4, 0)),
        ksteps=np.zeros(0, dtype=np.int64),
        kscalars=np.zeros((0, 3)),
        parameters=DEFAULT_PARAMETERS,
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
def refresh_hierarchy(
    block: tuple, data: AmgData, work: npt.NDArray, pivots: npt.NDArray
) -> tuple[Integer, Integer]:
    """
    Refreshes a hierarchy after the values of its finest level are written: sums every level into
    the next, inverts the diagonals and, if the coarsest level is small, inverts it.

    :param block: The block size tag.
    :param data: The hierarchy, with its finest values written.
    :param work: Shape `(c, 2 c)`, work space of the coarsest inversion, `(0, 0)` if it is swept.
    :param pivots: Shape `(b,)`, work space.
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
            pivots=pivots,
        )
        if failed != 0 and first_failure < 0:
            first_failure = row

    coarse_failed = 0
    if data.coarse_inverse.shape[0] > 0 and levels > 0:
        coarse_failed = invert_coarsest(block=block, data=data, work=work)
    return first_failure, coarse_failed


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_row(
    block: tuple,
    data: AmgData,
    row: Integer,
    damping: Number,
    include_upper: bool,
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

    for _ in range(data.parameters.coarse_sweeps):
        for row in range(first, last):
            solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)

        for row in range(last - 1, first - 1, -1):
            solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def jacobi_chunk(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    solution: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
    from_zero: bool,
) -> None:
    """
    Writes into the scratch vector the update of a damped Jacobi sweep for the rows `start` to
    `stop`: `D^-1 (b - A x)`, with `x` taken as zero when it is the first sweep of a level.

    :param block: The block size tag.
    :param indptr: The hierarchy's row pointers.
    :param indices: The hierarchy's columns.
    :param values: The hierarchy's blocks.
    :param rhs: The right-hand side of every level.
    :param solution: The solution of every level, zeroed here for a sweep from zero.
    :param scratch: The vector the update is written into.
    :param start: The first global row.
    :param stop: One past the last global row.
    :param from_zero: Whether the solution of the level is zero.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            scratch[base + a] = rhs[base + a]
            if from_zero:
                solution[base + a] = 0.0

        if not from_zero:
            for entry in range(indptr[row], indptr[row + 1]):
                column_base = indices[entry] * size
                for a in range(size):
                    total = scratch[base + a]
                    for c in range(size):
                        total -= values[entry, a, c] * solution[column_base + c]
                    scratch[base + a] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_jacobi_chunk(
    block: tuple,
    inverses: npt.NDArray,
    scratch: npt.NDArray,
    solution: npt.NDArray,
    start: Integer,
    stop: Integer,
    damping: Number,
) -> None:
    """
    Adds the damped Jacobi update held in the scratch vector to the solution, for the rows `start`
    to `stop`.

    :param block: The block size tag.
    :param inverses: The inverted diagonal blocks of every level.
    :param scratch: The update.
    :param solution: The solution, added to.
    :param start: The first global row.
    :param stop: One past the last global row.
    :param damping: The factor the update is multiplied by.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            total = 0.0
            for c in range(size):
                total += inverses[row, a, c] * scratch[base + c]
            solution[base + a] += damping * total


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def compute_jacobi_updates_on_arrays(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    solution: npt.NDArray,
    scratch: npt.NDArray,
    first: Integer,
    last: Integer,
    from_zero: bool,
    chunk_rows: Integer,
) -> None:
    """
    Fills the scratch vector with the update of a damped Jacobi sweep of the rows `first` to `last`,
    on all threads in fixed chunks. It is a function of its own so that the loop that applies the
    update cannot be fused with it, and takes arrays and numbers only, as a parallel loop cannot
    carry the nested tuples of a hierarchy.

    :param block: The block size tag.
    :param indptr: The hierarchy's row pointers.
    :param indices: The hierarchy's columns.
    :param values: The hierarchy's blocks.
    :param rhs: The right-hand side of every level.
    :param solution: The solution of every level.
    :param scratch: The vector the update is written into.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    :param from_zero: Whether the solution of the level is zero.
    :param chunk_rows: The rows of a chunk.
    """
    chunks = (last - first + chunk_rows - 1) // chunk_rows
    for q in numba.prange(chunks):
        start = first + q * chunk_rows
        jacobi_chunk(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            rhs=rhs,
            solution=solution,
            scratch=scratch,
            start=start,
            stop=min(last, start + chunk_rows),
            from_zero=from_zero,
        )


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def add_jacobi_updates_on_arrays(
    block: tuple,
    inverses: npt.NDArray,
    scratch: npt.NDArray,
    solution: npt.NDArray,
    first: Integer,
    last: Integer,
    chunk_rows: Integer,
    damping: Number,
) -> None:
    """
    Adds the damped updates in the scratch vector to the solution of the rows `first` to `last`.

    :param block: The block size tag.
    :param inverses: The inverted diagonal blocks of every level.
    :param scratch: The update.
    :param solution: The solution, added to.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    :param chunk_rows: The rows of a chunk.
    :param damping: The factor the update is multiplied by.
    """
    chunks = (last - first + chunk_rows - 1) // chunk_rows
    for q in numba.prange(chunks):
        start = first + q * chunk_rows
        apply_jacobi_chunk(
            block=block,
            inverses=inverses,
            scratch=scratch,
            solution=solution,
            start=start,
            stop=min(last, start + chunk_rows),
            damping=damping,
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_jacobi_updates(
    block: tuple,
    data: AmgData,
    first: Integer,
    last: Integer,
    from_zero: bool,
) -> None:
    """
    Fills the scratch vector of a hierarchy with the update of a damped Jacobi sweep.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    :param from_zero: Whether the solution of the level is zero.
    """
    compute_jacobi_updates_on_arrays(
        block=block,
        indptr=data.indptr,
        indices=data.indices,
        values=data.values,
        rhs=data.rhs,
        solution=data.solution,
        scratch=data.scratch,
        first=first,
        last=last,
        from_zero=from_zero,
        chunk_rows=data.parameters.chunk_rows,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def add_jacobi_updates(block: tuple, data: AmgData, first: Integer, last: Integer) -> None:
    """
    Adds the damped updates in the scratch vector of a hierarchy to its solution.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param first: The first global row of the level.
    :param last: One past its last global row.
    """
    add_jacobi_updates_on_arrays(
        block=block,
        inverses=data.inverses,
        scratch=data.scratch,
        solution=data.solution,
        first=first,
        last=last,
        chunk_rows=data.parameters.chunk_rows,
        damping=data.parameters.damping,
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
    compute_jacobi_updates(
        block=block,
        data=data,
        first=first,
        last=last,
        from_zero=from_zero,
    )
    add_jacobi_updates(
        block=block,
        data=data,
        first=first,
        last=last,
    )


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
def presmooth(block: tuple, data: AmgData, level: Integer) -> None:
    """
    The way down through one level: a sweep from zero on its rows, and its residual added up into
    the right-hand side of the next level.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed.
    :param level: The level, not the coarsest.
    """
    size = len(block)
    first = data.row_offsets[level]
    last = data.row_offsets[level + 1]
    next_last = data.row_offsets[level + 2]
    for k in range(last * size, next_last * size):
        data.rhs[k] = 0.0

    if data.parameters.smoother == JACOBI_SMOOTHER:
        jacobi_sweep(block=block, data=data, first=first, last=last, from_zero=True)
        restrict_full_residual(block=block, data=data, first=first, last=last)
    elif size == 1:
        # One unknown per row, the pressure stage of CPR: each row's sum is kept in a local
        indptr = data.indptr
        indices = data.indices
        diagonal = data.diagonal
        aggregates = data.aggregates
        values = data.values.reshape(-1)
        inverses = data.inverses.reshape(-1)
        x = data.solution
        b = data.rhs
        for row in range(first, last):
            total = b[row]
            for entry in range(indptr[row], diagonal[row]):
                total -= values[entry] * x[indices[entry]]
            x[row] = inverses[row] * total

        for row in range(first, last):
            total = 0.0
            for entry in range(indptr[row + 1] - 1, diagonal[row], -1):
                total += values[entry] * x[indices[entry]]
            b[aggregates[row]] -= total
    else:
        for row in range(first, last):
            solve_row(block=block, data=data, row=row, damping=1.0, include_upper=False)

        for row in range(first, last):
            restrict_upper_residual(block=block, data=data, row=row)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def postsmooth(block: tuple, data: AmgData, level: Integer) -> None:
    """
    The way up through one level: the correction of the next level added to its rows, then the
    sweeps after it.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed.
    :param level: The level, not the coarsest.
    """
    size = len(block)
    first = data.row_offsets[level]
    last = data.row_offsets[level + 1]
    for row in range(first, last):
        target = data.aggregates[row] * size
        for a in range(size):
            data.solution[row * size + a] += data.solution[target + a]

    for _ in range(data.parameters.post_sweeps):
        if data.parameters.smoother == JACOBI_SMOOTHER:
            jacobi_sweep(block=block, data=data, first=first, last=last, from_zero=False)
        elif size == 1:
            indptr = data.indptr
            indices = data.indices
            diagonal = data.diagonal
            values = data.values.reshape(-1)
            inverses = data.inverses.reshape(-1)
            x = data.solution
            b = data.rhs
            for row in range(last - 1, first - 1, -1):
                total = b[row]
                for entry in range(indptr[row], diagonal[row]):
                    total -= values[entry] * x[indices[entry]]

                for entry in range(diagonal[row] + 1, indptr[row + 1]):
                    total -= values[entry] * x[indices[entry]]
                x[row] = inverses[row] * total
        else:
            for row in range(last - 1, first - 1, -1):
                solve_row(block=block, data=data, row=row, damping=1.0, include_upper=True)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_coarsest(block: tuple, data: AmgData) -> None:
    """
    Solves the coarsest level, with its dense inverse when it has one and by sweeps otherwise.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed.
    """
    if data.coarse_inverse.shape[0] > 0:
        multiply_coarsest(block=block, data=data)
    else:
        sweep_coarsest(block=block, data=data)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_level(
    block: tuple, data: AmgData, level: Integer, x: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes the product of a level's matrix with `x` into `out`, both over the rows of every level.

    :param block: The block size tag.
    :param data: The hierarchy.
    :param level: The level.
    :param x: The vector, read at the rows of the level.
    :param out: The product, written at the rows of the level.
    """
    size = len(block)
    for row in range(data.row_offsets[level], data.row_offsets[level + 1]):
        base = row * size
        for a in range(size):
            total = 0.0
            for entry in range(data.indptr[row], data.indptr[row + 1]):
                column_base = data.indices[entry] * size
                for c in range(size):
                    total += data.values[entry, a, c] * x[column_base + c]
            out[base + a] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_kcycle(block: tuple, data: AmgData) -> None:
    """
    Runs one K-cycle from a zero start: every level below the finest is solved by at most two steps
    of a flexible Krylov method (generalized conjugate residuals), each preconditioned by the
    cycle of that level. The second step is left out when the first has cut the residual to a
    quarter. It is written as a loop over the levels, not by recursion. The preconditioner it makes
    is not linear, so it needs a flexible outer solver.

    References:
        Notay, Y. (2010). An aggregation-based algebraic multigrid method. Electronic
            Transactions on Numerical Analysis 37, 123-146.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed, with its K-cycle arrays.
    """
    size = len(block)
    levels = data.row_offsets.shape[0] - 1
    if levels == 1:
        solve_coarsest(block=block, data=data)
        return

    first_direction = data.kwork[0]
    first_product = data.kwork[1]
    second_direction = data.kwork[2]
    second_product = data.kwork[3]
    # The steps made on each level, its right-hand side's square norm, the first step length and
    # the square norm of the first product
    steps = data.ksteps
    scalars = data.kscalars
    level = 0
    descending = True
    while True:
        if descending:
            presmooth(block=block, data=data, level=level)
            if level + 1 == levels - 1:
                solve_coarsest(block=block, data=data)
                descending = False
                continue

            first = data.row_offsets[level + 1] * size
            last = data.row_offsets[level + 2] * size
            norm = 0.0
            for k in range(first, last):
                norm += data.rhs[k] * data.rhs[k]
            if norm == 0.0:
                for k in range(first, last):
                    data.solution[k] = 0.0
                descending = False
                continue

            steps[level + 1] = 0
            scalars[level + 1, 0] = norm
            level += 1
            continue

        postsmooth(block=block, data=data, level=level)
        if level == 0:
            return

        # The cycle just run on this level is one step of its Krylov method
        first = data.row_offsets[level] * size
        last = data.row_offsets[level + 1] * size
        if steps[level] == 0:
            for k in range(first, last):
                first_direction[k] = data.solution[k]

            multiply_level(
                block=block,
                data=data,
                level=level,
                x=first_direction,
                out=first_product,
            )
            product_norm = 0.0
            projection = 0.0
            for k in range(first, last):
                product_norm += first_product[k] * first_product[k]
                projection += first_product[k] * data.rhs[k]

            length = projection / product_norm if product_norm > 0.0 else 0.0
            norm = 0.0
            for k in range(first, last):
                data.rhs[k] -= length * first_product[k]
                norm += data.rhs[k] * data.rhs[k]

            if norm <= 0.0625 * scalars[level, 0] or product_norm == 0.0:
                for k in range(first, last):
                    data.solution[k] = length * first_direction[k]
                level -= 1
                continue

            steps[level] = 1
            scalars[level, 1] = length
            scalars[level, 2] = product_norm
            descending = True
            continue

        for k in range(first, last):
            second_direction[k] = data.solution[k]

        multiply_level(
            block=block,
            data=data,
            level=level,
            x=second_direction,
            out=second_product,
        )
        overlap = 0.0
        for k in range(first, last):
            overlap += second_product[k] * first_product[k]
        overlap /= scalars[level, 2]

        product_norm = 0.0
        projection = 0.0
        for k in range(first, last):
            second_product[k] -= overlap * first_product[k]
            product_norm += second_product[k] * second_product[k]
            projection += second_product[k] * data.rhs[k]

        second_length = projection / product_norm if product_norm > 0.0 else 0.0
        first_length = scalars[level, 1] - second_length * overlap
        for k in range(first, last):
            data.solution[k] = (
                first_length * first_direction[k] + second_length * second_direction[k]
            )
        level -= 1


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_vcycle(block: tuple, data: AmgData) -> None:
    """
    Runs one cycle from a zero start, the V-cycle or with `AmgParameters.cycle` the K-cycle: the
    right-hand side of the finest level is in `data.rhs`, and its solution is left in
    `data.solution`.

    :param block: The block size tag.
    :param data: The hierarchy, refreshed.
    """
    if data.parameters.cycle == K_CYCLE:
        apply_kcycle(block=block, data=data)
        return

    levels = data.row_offsets.shape[0] - 1
    for level in range(levels - 1):
        presmooth(block=block, data=data, level=level)

    solve_coarsest(block=block, data=data)
    for level in range(levels - 2, -1, -1):
        postsmooth(block=block, data=data, level=level)
