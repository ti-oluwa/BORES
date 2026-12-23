"""
The block Jacobian with the wells' cross entries, built without SciPy sums.

A well's equations in one cell depend on the unknowns of its other cells and, through its group,
on those of its partners' cells. The block pattern of the cell connections has no place for those
entries, so the matrix has a wider *merged* pattern: the cell pattern plus every block pair a well
or group can couple. It is built once and kept (`get_merged_pattern`). Which of those pairs are
non-zero changes from one solve to the next, so the pattern holds all that can be, and the blocks
that stay all zero are dropped in the fill (`fill_merged_blocks`), as the sum of two SciPy sparse
matrices drops them. A cross entry that has no place in the pattern is never skipped: the pattern
is rebuilt with it.

An aquifer's coupling, a dense block among its face cells, goes through the same path when the
matrix is to hold it: its block pairs are part of a second kept pattern, so a model without
aquifers, or a solve that carries them apart from the matrix, does not pay for their pairs.
"""

import typing

import numba
import numpy as np
import scipy.sparse as sparse

from bores.solvers.boundary import get_aquifer_coupling
from bores.solvers.wells import WellTerms, get_cross_entries
from bores.solvers.workspace import SolverWorkspace
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    OneDimension,
    ThreeDimensions,
)

__all__ = [
    "MergedPattern",
    "build_merged_blocks",
    "build_merged_matrices",
    "build_merged_pattern",
    "convert_blocks_to_matrix",
    "get_merged_pattern",
]

MAXIMUM_EXTRA_PAIRS = 20_000_000
"""
More coupled block pairs than this, the pairs of the wells, groups and aquifers together, and the
matrix is built with SciPy instead.
"""


class MergedPattern(typing.NamedTuple):
    """The block pattern of the Jacobian with every block pair the wells can couple."""

    indptr: IntArray[OneDimension]
    """Shape `(n_rows + 1,)` int32. Start of each block row in `indices`."""

    indices: IntArray[OneDimension]
    """Shape `(n_blocks,)` int32. Block column of each block, sorted within a row."""

    fingerprint: tuple[typing.Any, ...]
    """What the pattern was built from. It is rebuilt when any of it is no longer equal."""


def get_matrix_cache(
    *, workspace: SolverWorkspace, terms: WellTerms | None
) -> dict[str, typing.Any]:
    """
    Gives the dictionary that keeps the merged patterns: the wells' when there are wells, else
    the boundary conditions'.

    :param workspace: The solver workspace.
    :param terms: The well terms, `None` without wells.
    :returns: The dictionary the patterns are kept in.
    """
    if terms is not None:
        return terms.matrix_cache
    assert workspace.boundary is not None
    return workspace.boundary.matrix_cache


def get_pattern_key(*, aquifers: Boolean) -> str:
    """
    Names where a pattern is kept.

    :param aquifers: Whether the pattern holds the aquifers' block pairs.
    :returns: The key in the matrix cache.
    """
    return "aquifer_pattern" if aquifers else "pattern"


def get_aquifer_rows(*, workspace: SolverWorkspace) -> list[IntArray[OneDimension]]:
    """
    Lists the rows (cells) of the faces of each aquifer that can couple, the faces `get_aquifer_coupling`
    takes.

    :param workspace: The solver workspace.
    :returns: Per aquifer with two or more such rows, its distinct rows.
    """
    boundary = workspace.boundary
    if boundary is None:
        return []
    aquifers = boundary.compiled.aquifers
    faces = workspace.topology.boundary_faces
    row_of_position = np.full(boundary.cache.flux_values.shape[0], -1, dtype=np.int64)
    row_of_position[faces.position] = faces.row
    found: list[IntArray[OneDimension]] = []
    for aquifer in range(aquifers.kinds.shape[0]):
        start, stop = aquifers.region_offsets[aquifer], aquifers.region_offsets[aquifer + 1]
        rows = row_of_position[aquifers.face_positions[start:stop]]
        rows = np.unique(rows[rows >= 0])
        if rows.size > 1:
            found.append(rows)  # type: ignore[arg-type]
    return found


def get_fingerprint(
    *, workspace: SolverWorkspace, terms: WellTerms | None, aquifers: Boolean = False
) -> tuple[typing.Any, ...]:
    """
    Collects what the merged pattern depends on: the cell pattern and the active cells (by
    identity), the wells' connections and the groups' members, and with aquifers their faces (by
    content, copied).

    :param workspace: The solver workspace.
    :param terms: The well terms, `None` without wells.
    :param aquifers: Whether the pattern holds the aquifers' block pairs.
    :returns: Objects to compare with `is_current`.
    """
    compiled = None if terms is None else terms.compiled
    groups = None if compiled is None else compiled.group_controls
    fingerprint: tuple[typing.Any, ...] = (
        workspace.topology.pattern.indices,
        workspace.topology.active.cell_to_row,
        None if compiled is None else compiled.perforations.cell_indices.copy(),
        None if compiled is None else compiled.perforations.well_offsets.copy(),
        None if groups is None else groups.member_offsets.copy(),
        None if groups is None else groups.member_well_indices.copy(),
    )
    if aquifers and workspace.boundary is not None:
        faces = workspace.topology.boundary_faces
        regions = workspace.boundary.compiled.aquifers
        fingerprint += (
            regions.region_offsets.copy(),
            regions.face_positions.copy(),
            faces.position.copy(),
            faces.row.copy(),
        )
    return fingerprint


def is_current(*, pattern: MergedPattern, fingerprint: tuple[typing.Any, ...]) -> Boolean:
    """
    Tells whether a pattern was built from what the fingerprint describes.

    :param pattern: The kept pattern.
    :param fingerprint: `get_fingerprint` of the workspace now.
    :returns: Whether nothing it depends on has changed.
    """
    if len(pattern.fingerprint) != len(fingerprint):
        return False
    for place, (kept, now) in enumerate(zip(pattern.fingerprint, fingerprint, strict=True)):
        if place < 2:
            if kept is not now:
                return False
        elif kept is None or now is None:
            if kept is not now:
                return False
        elif not np.array_equal(kept, now):
            return False
    return True


def collect_coupled_pairs(
    *, workspace: SolverWorkspace, terms: WellTerms | None, aquifers: Boolean = False
) -> tuple[IntArray[OneDimension], IntArray[OneDimension]] | None:
    """
    Lists every pair of rows (cells) that a well, a group or an aquifer can couple: the rows of
    each well with each other, the rows of each group's members with each other and, with
    `aquifers`, the rows of each aquifer's faces with each other.

    :param workspace: The solver workspace.
    :param terms: The well terms, `None` without wells.
    :param aquifers: Whether to list the aquifers' pairs.
    :returns: The block rows and block columns of the pairs, or `None` if there are more than
        `MAXIMUM_EXTRA_PAIRS`.
    """
    rows_of: list[IntArray[OneDimension]] = []
    groups_of: list[IntArray[OneDimension]] = []
    compiled = None if terms is None else terms.compiled
    if compiled is not None:
        cell_to_row = workspace.topology.active.cell_to_row
        offsets = compiled.perforations.well_offsets
        for well in range(len(compiled.names)):
            cells = compiled.perforations.cell_indices[offsets[well] : offsets[well + 1]]
            rows = cell_to_row[cells]
            rows_of.append(np.unique(rows[rows >= 0]).astype(np.int64))  # type: ignore[arg-type]
    if aquifers:
        groups_of.extend(get_aquifer_rows(workspace=workspace))

    groups = None if compiled is None else compiled.group_controls
    if groups is not None:
        for group in range(len(groups.names)):
            members = groups.member_well_indices[
                groups.member_offsets[group] : groups.member_offsets[group + 1]
            ]
            if len(members) > 1:
                groups_of.append(np.unique(np.concatenate([rows_of[m] for m in members])))  # type: ignore[arg-type]

    total = sum(int(r.size) ** 2 for r in rows_of) + sum(int(r.size) ** 2 for r in groups_of)
    if total > MAXIMUM_EXTRA_PAIRS:
        return None
    parts = [r for r in rows_of if r.size > 1] + [r for r in groups_of if r.size > 1]
    if not parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    rows = np.concatenate([np.repeat(r, r.size) for r in parts])
    columns = np.concatenate([np.tile(r, r.size) for r in parts])
    return rows, columns  # type: ignore[return-value]


def build_merged_pattern(
    *,
    workspace: SolverWorkspace,
    terms: WellTerms | None,
    aquifers: Boolean = False,
    extra_rows: IntArray[OneDimension] | None = None,
    extra_columns: IntArray[OneDimension] | None = None,
) -> MergedPattern | None:
    """
    Builds the merged pattern: the cell pattern, the pairs the wells, groups and (with
    `aquifers`) aquifers can couple, and any pairs asked for.

    :param workspace: The solver workspace.
    :param terms: The well terms, `None` without wells.
    :param aquifers: Whether the pattern holds the aquifers' block pairs.
    :param extra_rows: Block rows of more pairs to include, `None` for none.
    :param extra_columns: Block columns of those pairs.
    :returns: The pattern, or `None` when there are too many pairs to be worth it.
    """
    pairs = collect_coupled_pairs(workspace=workspace, terms=terms, aquifers=aquifers)
    if pairs is None:
        return None
    pattern = workspace.topology.pattern
    n = pattern.indptr.shape[0] - 1
    base_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(pattern.indptr))
    base_keys = base_rows * n + pattern.indices
    keys = [base_keys, pairs[0] * n + pairs[1]]
    if extra_rows is not None and extra_columns is not None:
        keys.append(extra_rows.astype(np.int64) * n + extra_columns)
    merged = np.unique(np.concatenate(keys))
    counts = np.bincount(merged // n, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return MergedPattern(
        indptr=indptr,
        indices=(merged % n).astype(np.int32),  # type: ignore[arg-type]
        fingerprint=get_fingerprint(workspace=workspace, terms=terms, aquifers=aquifers),
    )


def get_merged_pattern(
    *, workspace: SolverWorkspace, terms: WellTerms | None, aquifers: Boolean = False
) -> MergedPattern | None:
    """
    Returns the kept merged pattern, built again when what it depends on has changed.

    :param workspace: The solver workspace.
    :param terms: The well terms, `None` without wells.
    :param aquifers: Whether the pattern holds the aquifers' block pairs.
    :returns: The pattern, or `None` when it is too large to use.
    """
    cache = get_matrix_cache(workspace=workspace, terms=terms)
    key = get_pattern_key(aquifers=aquifers)
    kept = cache.get(key)
    fingerprint = get_fingerprint(workspace=workspace, terms=terms, aquifers=aquifers)
    if kept is not None and is_current(pattern=kept, fingerprint=fingerprint):
        return kept
    pattern = build_merged_pattern(workspace=workspace, terms=terms, aquifers=aquifers)
    cache[key] = pattern
    return pattern


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def find_cross_slots(
    indptr: IntArray[OneDimension],
    indices: IntArray[OneDimension],
    size: Integer,
    cross_rows: IntArray[OneDimension],
    cross_columns: IntArray[OneDimension],
    out_slots: IntArray[OneDimension],
) -> Integer:
    """
    Finds the block of the merged pattern each cross entry belongs to.

    :param indptr: The merged pattern's `indptr`.
    :param indices: The merged pattern's `indices`.
    :param size: The number of unknowns per cell.
    :param cross_rows: Row of the whole matrix of each cross entry.
    :param cross_columns: Column of the whole matrix of each cross entry.
    :param out_slots: Shape `(n_entries,)`, written. The block of each entry.
    :returns: `-1` when every entry found its block, else the position of the first that did not.
    """
    for entry in range(cross_rows.shape[0]):
        block_row = cross_rows[entry] // size
        block_column = cross_columns[entry] // size
        low = indptr[block_row]
        high = indptr[block_row + 1] - 1
        slot = -1
        while low <= high:
            middle = (low + high) // 2
            found = indices[middle]
            if found == block_column:
                slot = middle
                break
            if found < block_column:
                low = middle + 1
            else:
                high = middle - 1
        if slot < 0:
            return entry
        out_slots[entry] = slot
    return -1


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def fill_merged_blocks(
    base_values: FloatArray[ThreeDimensions],
    base_indptr: IntArray[OneDimension],
    base_indices: IntArray[OneDimension],
    indptr: IntArray[OneDimension],
    indices: IntArray[OneDimension],
    cross_slots: IntArray[OneDimension],
    cross_rows: IntArray[OneDimension],
    cross_columns: IntArray[OneDimension],
    cross_values: FloatArray[OneDimension],
) -> tuple[IntArray[OneDimension], IntArray[OneDimension], FloatArray[ThreeDimensions]]:
    """
    Builds the blocks of the matrix on the merged pattern: the cell blocks and the cross entries
    added on top, keeping only the blocks that are not all zero (a block a cross entry reaches is
    kept).

    :param base_values: Shape `(n_base_blocks, size, size)` the cell blocks.
    :param base_indptr: `indptr` of the cell pattern.
    :param base_indices: `indices` of the cell pattern.
    :param indptr: The merged pattern's `indptr`.
    :param indices: The merged pattern's `indices`, a superset of the cell pattern's.
    :param cross_slots: The merged block of each cross entry, `find_cross_slots`.
    :param cross_rows: Row of the whole matrix of each cross entry.
    :param cross_columns: Column of the whole matrix of each cross entry.
    :param cross_values: Value of each cross entry.
    :returns: The `indptr`, `indices` and values of the blocks that remain.
    """
    n_rows = indptr.shape[0] - 1
    size = base_values.shape[1]
    n_blocks = indices.shape[0]
    keep = np.zeros(n_blocks, dtype=np.bool_)
    for entry in range(cross_slots.shape[0]):
        keep[cross_slots[entry]] = True
    # Which merged block is which cell block, and which cell blocks hold something
    source = np.full(n_blocks, -1, dtype=np.int64)
    for row in numba.prange(n_rows):
        cursor = base_indptr[row]
        for block in range(indptr[row], indptr[row + 1]):
            if cursor < base_indptr[row + 1] and base_indices[cursor] == indices[block]:
                source[block] = cursor
                for i in range(size):
                    for j in range(size):
                        if base_values[cursor, i, j] != 0.0:
                            keep[block] = True
                cursor += 1
    out_indptr = np.zeros(n_rows + 1, dtype=np.int32)
    position = np.empty(n_blocks, dtype=np.int64)
    for row in numba.prange(n_rows):
        kept = 0
        for block in range(indptr[row], indptr[row + 1]):
            if keep[block]:
                kept += 1
        out_indptr[row + 1] = kept
    for row in range(n_rows):
        out_indptr[row + 1] += out_indptr[row]
    count = out_indptr[n_rows]
    out_indices = np.empty(count, dtype=np.int32)
    out_values = np.empty((count, size, size), dtype=base_values.dtype)
    for row in numba.prange(n_rows):
        place = out_indptr[row]
        for block in range(indptr[row], indptr[row + 1]):
            if keep[block]:
                position[block] = place
                out_indices[place] = indices[block]
                cursor = source[block]
                for i in range(size):
                    for j in range(size):
                        if cursor >= 0:
                            out_values[place, i, j] = base_values[cursor, i, j]
                        else:
                            out_values[place, i, j] = 0.0
                place += 1
    for entry in range(cross_slots.shape[0]):
        out_values[
            position[cross_slots[entry]], cross_rows[entry] % size, cross_columns[entry] % size
        ] += cross_values[entry]
    return out_indptr, out_indices, out_values


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def convert_blocks_to_csr(
    indptr: IntArray[OneDimension],
    indices: IntArray[OneDimension],
    values: FloatArray[ThreeDimensions],
) -> tuple[IntArray[OneDimension], IntArray[OneDimension], FloatArray[OneDimension]]:
    """
    Converts blocks to compressed sparse rows, leaving out the entries that are zero.

    :param indptr: Start of each block row.
    :param indices: Block column of each block, sorted within a row.
    :param values: Shape `(n_blocks, size, size)`.
    :returns: The `indptr`, `indices` and data of the matrix.
    """
    n_rows = indptr.shape[0] - 1
    size = values.shape[1]
    out_indptr = np.zeros(n_rows * size + 1, dtype=np.int32)
    for row in numba.prange(n_rows):
        for i in range(size):
            kept = 0
            for block in range(indptr[row], indptr[row + 1]):
                for j in range(size):
                    if values[block, i, j] != 0.0:
                        kept += 1
            out_indptr[row * size + i + 1] = kept

    for line in range(n_rows * size):
        out_indptr[line + 1] += out_indptr[line]

    count = out_indptr[n_rows * size]
    out_indices = np.empty(count, dtype=np.int32)
    out_data = np.empty(count, dtype=values.dtype)
    for row in numba.prange(n_rows):
        for i in range(size):
            position = out_indptr[row * size + i]
            for block in range(indptr[row], indptr[row + 1]):
                for j in range(size):
                    if values[block, i, j] != 0.0:
                        out_indices[position] = indices[block] * size + j
                        out_data[position] = values[block, i, j]
                        position += 1
    return out_indptr, out_indices, out_data  # type: ignore[return-value]


def build_merged_blocks(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> sparse.bsr_array | None:
    """
    Builds the Jacobian with the wells' cross entries and, with `aquifers`, the aquifers'
    coupling, as blocks, without a SciPy sum.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether the aquifers' coupling is in the matrix.
    :returns: The matrix in blocks, or `None` when this path does not apply (no cross entries,
        too many coupled pairs) and the caller builds it with SciPy.
    """
    terms = workspace.wells
    boundary = workspace.boundary
    with_aquifers = (
        aquifers and boundary is not None and boundary.compiled.aquifers.kinds.shape[0] > 0
    )
    parts: list[tuple[typing.Any, typing.Any, typing.Any]] = []
    if terms is not None and terms.cross_count[0] > 0:
        parts.append(get_cross_entries(terms=terms))

    if with_aquifers:
        coupling = get_aquifer_coupling(workspace=workspace)
        if coupling is not None:
            parts.append(coupling)

    if not parts:
        return None
    if len(parts) == 1:
        rows, columns, values = parts[0]
    else:
        rows, columns, values = (
            np.concatenate([part[index] for part in parts]) for index in range(3)
        )

    base = workspace.system.block_values
    size = base.shape[1]
    n = workspace.state.x.shape[0]
    pattern = get_merged_pattern(workspace=workspace, terms=terms, aquifers=with_aquifers)
    slots = np.empty(rows.shape[0], dtype=np.int64)
    for attempt in range(2):
        if pattern is None:
            return None
        missing = find_cross_slots(
            indptr=pattern.indptr,
            indices=pattern.indices,
            size=size,
            cross_rows=rows,  # type: ignore[arg-type]
            cross_columns=columns,  # type: ignore[arg-type]
            out_slots=slots,
        )
        if missing < 0:
            break
        if attempt == 1:
            return None
        # An entry with no block: the pattern grows to hold every entry of this solve
        pattern = build_merged_pattern(
            workspace=workspace,
            terms=terms,
            aquifers=with_aquifers,
            extra_rows=rows // size,  # type: ignore[arg-type]
            extra_columns=columns // size,  # type: ignore[arg-type]
        )
        get_matrix_cache(workspace=workspace, terms=terms)[
            get_pattern_key(aquifers=with_aquifers)
        ] = pattern
    assert pattern is not None

    base_pattern = workspace.topology.pattern
    block_indptr, block_indices, block_values = fill_merged_blocks(
        base_values=base,
        base_indptr=base_pattern.indptr,
        base_indices=base_pattern.indices,
        indptr=pattern.indptr,
        indices=pattern.indices,
        cross_slots=slots,
        cross_rows=rows,  # type: ignore[arg-type]
        cross_columns=columns,  # type: ignore[arg-type]
        cross_values=values,  # type: ignore[arg-type]
    )
    n_rows = n * size
    return sparse.bsr_array(
        (block_values, block_indices, block_indptr), shape=(n_rows, n_rows), copy=False
    )


def convert_blocks_to_matrix(*, blocked: sparse.bsr_array) -> sparse.csr_array:
    """
    Converts blocks to a CSR matrix without the entries that are zero.

    :param blocked: The matrix in blocks, columns sorted within a row.
    :returns: The same matrix as CSR.
    """
    indptr, indices, data = convert_blocks_to_csr(
        indptr=blocked.indptr, indices=blocked.indices, values=blocked.data
    )
    return sparse.csr_array((data, indices, indptr), shape=blocked.shape, copy=False)


def build_merged_matrices(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> tuple[sparse.csr_array, sparse.bsr_array] | None:
    """
    Builds the Jacobian as `build_merged_blocks` does, and as CSR too.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether the aquifers' coupling is in the matrix.
    :returns: The CSR matrix and the same matrix in blocks, or `None` when the merged path does
        not apply.
    """
    blocked = build_merged_blocks(workspace=workspace, aquifers=aquifers)
    if blocked is None:
        return None
    return convert_blocks_to_matrix(blocked=blocked), blocked
