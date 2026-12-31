"""
Run-long topology of the flow problem: which cells are solved for, how they connect, and where
each connection writes into the Jacobian.

Everything here is computed once, before the first time step, with vectorised NumPy. The Newton
loop never rebuilds it: it only reads these arrays, so the layout of the Jacobian never changes.

**Rows.** Cells that take part in the flow (`active_mask`) get a row in the order of their cell
index. Cells that do not take part get no row at all and every connection that touches one is
dropped, so inactive cells cost neither memory nor work.

**Connections.** A connection joins two rows. Interior faces and non-neighbour connections (NNCs)
are put in one list. Both are expressed as a flow transmissibility `T` that multiplies mobility and
potential difference directly. Interior faces carry a geometric transmissibility and are scaled by
the Darcy constant here, whereas NNC transmissibilities already include it. A pair of rows may be
joined by several connections (a face and an NNC, or two partial faces); each keeps its own flux,
but they share one Jacobian block.

**Jacobian pattern.** Block compressed sparse row (BSR): one block per row (the diagonal) and one
block per ordered pair of connected rows, columns sorted within a row. `RowConnections` lists, for
every row, the connections it touches with the sign it sees them with (`+1` owner, `-1`
neighbour) and the block its derivative goes to, so a row-centric assembly writes only into its
own row and is free of races when rows run in parallel.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.

Method: the connection list of the two-point flux approximation, from which the block pattern of
the Jacobian is built once. The residual that uses it takes the mobilities from the upstream cell
of each phase (single-point upstream weighting, Aziz and Settari).
"""

import logging
import typing

import numpy as np

from bores.errors import ValidationError
from bores.grids.base import CellStatus, Grid
from bores.reservoir.model import Reservoir
from bores.reservoir.transmissibility import ConnectionTransmissibilities
from bores.solvers.assembly.bridging import Bridges
from bores.types import (
    Boolean,
    BooleanArray,
    BooleanCellArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "ActiveCells",
    "BlockPattern",
    "ConnectionKind",
    "Connections",
    "RowBlocks",
    "RowConnections",
    "build_active_cell_map",
    "build_active_mask",
    "build_block_pattern",
    "build_boundary_faces",
    "build_connections",
    "build_row_blocks",
    "build_row_connections",
    "update_connection_transmissibilities",
]

logger = logging.getLogger(__name__)

INDEX_DTYPE = np.int32
"""Dtype of every index array. Switching to 64 bits is only needed past 2**31 blocks."""

MAX_INDEX = np.iinfo(INDEX_DTYPE).max

INACTIVE_ROW = -1
"""Value of `ActiveCells.cell_to_row` for a cell that has no row."""

ROWS_PER_BLOCK = 700
"""About how many rows a block of `RowBlocks` holds, at most, when the rows can be split."""

MAXIMUM_BLOCKS = 64
"""The most blocks the rows are split into."""

MINIMUM_ROWS_TO_SPLIT = 2 * ROWS_PER_BLOCK
"""Fewer rows than this are one block: the work is too small to be shared."""


class ConnectionKind:
    """Where a connection came from, stored per connection in `Connections.kind`."""

    FACE = 0
    """An interior face of the grid."""

    NNC = 1
    """A non-neighbour connection."""

    BRIDGE = 2
    """A connection across cells that the minimum pore volume removes, from `Bridges`. It keeps
    the transmissibility it was built with when the transmissibilities of the grid change."""


class ActiveCells(typing.NamedTuple):
    """The cells that are solved for, and the map between cell indices and row indices."""

    row_to_cell: IntArray[OneDimension]
    """Shape `(n_rows,)` int32 - the cell index of each row, increasing."""

    cell_to_row: IntArray[OneDimension]
    """Shape `(n_cells,)` int32 - the row of each cell, `INACTIVE_ROW` for a cell without one."""

    @property
    def n_rows(self) -> Integer:
        """Number of rows, i.e. cells that are solved for."""
        return len(self.row_to_cell)


class Connections(typing.NamedTuple):
    """Every connection between two rows, interior faces first, then NNCs."""

    rows: IntArray[TwoDimensions]
    """
    Shape `(n_connections, 2)` int32 - the owner row and the neighbour row. The flux of a
    connection is positive from the owner to the neighbour.
    """

    transmissibility: FloatArray[OneDimension]
    """
    Shape `(n_connections,)` - flow transmissibility, multiplying mobility and potential
    difference directly. Always positive.
    """

    depth_difference: FloatArray[OneDimension]
    """
    Shape `(n_connections,)` - `gamma * (depth_owner - depth_neighbour)`, with depth positive
    downward and `gamma` converting `density * depth` to pressure. The potential difference of a
    phase across the connection is `(p_owner - p_neighbour) - density * depth_difference`.
    """

    kind: IntArray[OneDimension]
    """Shape `(n_connections,)` int8 - a `ConnectionKind` value per connection."""

    source: IntArray[OneDimension]
    """
    Shape `(n_connections,)` int32 - the index of the connection in its source: the grid face
    index for a face, the position in `Grid.nnc_cell_indices` for an NNC. Used to map results
    back to the grid.
    """

    threshold_pressure: NumberArray[OneDimension]
    """
    Shape `(n_connections,)` - the pressure the potential difference of a phase must exceed before
    the phase flows across the connection, zero for a connection with no threshold. It is the
    `THPRES` of the two regions the connection joins, and the driving potential is reduced by it.
    Fixed for the run once the solver workspace is built (an entry the deck defaults is filled
    from the initial state then).
    """

    def get_count(self) -> Integer:
        """Number of connections."""
        return len(self.transmissibility)


class BoundaryFaces(typing.NamedTuple):
    """The boundary faces whose cell has a row, in the order of `Grid.boundary_face_indices`."""

    position: IntArray[OneDimension]
    """
    Shape `(n_faces,)` int32 - the face's position in `Grid.boundary_face_indices`, which is also
    its index in the arrays of a boundary cache.
    """

    row: IntArray[OneDimension]
    """Shape `(n_faces,)` int32 - the row of the cell the face belongs to."""

    transmissibility: FloatArray[OneDimension]
    """Shape `(n_faces,)` - flow half-transmissibility from the cell centre to the face."""

    depth_difference: FloatArray[OneDimension]
    """Shape `(n_faces,)` - `gamma * (depth_cell - depth_face)`."""

    def get_count(self) -> Integer:
        """Number of faces."""
        return len(self.position)


class BlockPattern(typing.NamedTuple):
    """Sparsity pattern of the block Jacobian, in block CSR form."""

    indptr: IntArray[OneDimension]
    """Shape `(n_rows + 1,)` int32 - start of each row in `indices`."""

    indices: IntArray[OneDimension]
    """Shape `(n_blocks,)` int32 - the column (row index of the other cell) of each block, sorted
    within a row. Each row holds its own diagonal block."""

    diagonal_slot: IntArray[OneDimension]
    """Shape `(n_rows,)` int32 - the block of each row's diagonal."""

    @property
    def n_blocks(self) -> Integer:
        """Number of blocks."""
        return len(self.indices)


class RowConnections(typing.NamedTuple):
    """
    For every row, the connections it touches and where their derivatives are written.

    Within a row the entries keep the connection order (faces, then NNCs), so a row sums its fluxes
    in a fixed order and the two rows of a connection see bitwise opposite fluxes.
    """

    indptr: IntArray[OneDimension]
    """Shape `(n_rows + 1,)` int32 - start of each row in the other arrays."""

    connection: IntArray[OneDimension]
    """Shape `(2 * n_connections,)` int32 - index into `Connections` of each entry."""

    sign: IntArray[OneDimension]
    """
    Shape `(2 * n_connections,)` int8 - `+1` if the row is the owner of the connection (the flux
    leaves it), `-1` if it is the neighbour.
    """

    slot: IntArray[OneDimension]
    """
    Shape `(2 * n_connections,)` int32 - the block of the pattern at (this row, the other row of the
    connection), where the derivative of this row's residual with respect to the other row's
    variables is written. The derivative with respect to the row's own variables goes to
    `BlockPattern.diagonal_slot`.
    """


def build_active_mask(
    *,
    grid: Grid,
    reservoir: Reservoir,
    minimum_pore_volume: Number | NumberArray[OneDimension] | None,
) -> BooleanCellArray:
    """
    Decides which cells get a row in the solver: the one place that does.

    A cell is active when the grid marks it active (every cell is when the grid has no statuses),
    its pore volume reaches `minimum_pore_volume` (`MINPORV`, `MINPV` or `MINPVV`), and its pore
    volume is positive.

    :param grid: Supplies the cell statuses.
    :param reservoir: Supplies the pore volumes and the minimum pore volume comparison.
    :param minimum_pore_volume: Smallest pore volume a cell may have: one number for every cell, or
        an array with one for each cell. `None` for no limit.
    :returns: Shape `(n_cells,)`, `True` for the cells that take part in the flow. Pass it to
        `build_active_cell_map`.
    """
    if grid.cell_statuses is None:
        active = np.ones(grid.n_cells, dtype=np.bool_)
    else:
        active = grid.cell_statuses == CellStatus.ACTIVE
    active &= reservoir.compute_flow_mask(minimum_pore_volume)
    active &= reservoir.pore_volumes > 0.0
    return typing.cast("BooleanCellArray", active)


def build_active_cell_map(*, active_mask: BooleanCellArray) -> ActiveCells:
    """
    Gives a row to every cell that takes part in the flow.

    :param active_mask: Shape `(n_cells,)`, `True` for the cells that are solved for. Combine the
        grid's cell statuses with the minimum pore volume mask before calling.
    :returns: The row to cell and cell to row maps.
    """
    row_to_cell = np.flatnonzero(active_mask).astype(INDEX_DTYPE)
    cell_to_row = np.full(len(active_mask), INACTIVE_ROW, dtype=INDEX_DTYPE)
    cell_to_row[row_to_cell] = np.arange(len(row_to_cell), dtype=INDEX_DTYPE)
    return ActiveCells(row_to_cell=row_to_cell, cell_to_row=cell_to_row)  # type: ignore[arg-type]


def build_connections(
    *,
    grid: Grid,
    transmissibilities: ConnectionTransmissibilities,
    active: ActiveCells,
    darcy_constant: Number,
    gravity_constant: Number,
    keep_zero: Boolean = False,
    bridges: "Bridges | None" = None,
) -> Connections:
    """
    Joins interior faces and NNCs into one list of connections between rows.

    Connections that touch a cell without a row, and connections whose transmissibility is
    exactly zero, are dropped (the number is logged). The
    remaining ones keep the order faces first, then NNCs, each in grid order, and each keeps the
    orientation (owner and neighbour) it has on the grid, so the two rows of a connection compute
    the same flux and conservation holds to round-off.

    Arrays are float64 and int32 whatever the inputs are, so the kernels that read them compile
    once.

    :param grid: The grid.
    :param transmissibilities: Geometric face and flow NNC transmissibilities of the grid.
    :param active: Which cells have rows.
    :param darcy_constant: Converts a geometric face transmissibility (permeability times area
        over length) to a flow transmissibility. NNC values already include it.
    :param gravity_constant: `gamma`, converting `density * depth` to pressure in the grid's
        unit system.
    :param keep_zero: Whether a connection of zero transmissibility between two rows is kept, so
        that a later change of the transmissibilities (`update_connection_transmissibilities`) can
        open it.
    :param bridges: The connections across the cells that the minimum pore volume removes, put
        after the NNCs. Their geometric transmissibility is scaled by `darcy_constant` here.
    :returns: The connections, with the depth term of each.
    :raises ValidationError: If a transmissibility is negative or not finite. That is an error
        upstream, not a connection to drop quietly.
    """
    depths = grid.cell_center_depths
    owners: list[IntArray[OneDimension]] = []
    neighbours: list[IntArray[OneDimension]] = []
    flow_transmissibility: list[FloatArray[OneDimension]] = []
    kinds: list[IntArray[OneDimension]] = []
    sources: list[IntArray[OneDimension]] = []

    face_ids = np.asarray(grid.interior_face_indices)
    if len(face_ids) > 0:
        face_cells = grid.face_cell_indices[face_ids]
        owners.append(face_cells[:, 0])  # type: ignore[arg-type]
        neighbours.append(face_cells[:, 1])  # type: ignore[arg-type]
        flow_transmissibility.append(darcy_constant * np.asarray(transmissibilities.interior))  # type: ignore[arg-type]
        kinds.append(np.full(len(face_ids), ConnectionKind.FACE, dtype=np.int8))
        sources.append(face_ids)  # type: ignore[arg-type]

    if transmissibilities.nnc is not None and grid.nnc_cell_indices is not None:
        nnc_cells = np.asarray(grid.nnc_cell_indices)
        owners.append(nnc_cells[:, 0])  # type: ignore[arg-type]
        neighbours.append(nnc_cells[:, 1])  # type: ignore[arg-type]
        flow_transmissibility.append(np.asarray(transmissibilities.nnc))  # type: ignore[arg-type]
        kinds.append(np.full(len(nnc_cells), ConnectionKind.NNC, dtype=np.int8))
        sources.append(np.arange(len(nnc_cells)))

    if bridges is not None and bridges.get_count() > 0:
        owners.append(bridges.owners)
        neighbours.append(bridges.neighbours)
        flow_transmissibility.append(darcy_constant * np.asarray(bridges.transmissibility))  # type: ignore[arg-type]
        kinds.append(np.full(bridges.get_count(), ConnectionKind.BRIDGE, dtype=np.int8))
        sources.append(np.arange(bridges.get_count()))

    if not owners:
        return _empty_connections()

    owner_cells = np.concatenate(owners)
    neighbour_cells = np.concatenate(neighbours)
    transmissibility = np.concatenate(flow_transmissibility).astype(np.float64, copy=False)
    if not np.all(np.isfinite(transmissibility)) or np.any(transmissibility < 0):
        raise ValidationError("Connection transmissibilities must be finite and not negative.")

    owner_rows = active.cell_to_row[owner_cells]
    neighbour_rows = active.cell_to_row[neighbour_cells]

    has_rows = (owner_rows != INACTIVE_ROW) & (neighbour_rows != INACTIVE_ROW)
    keep = has_rows & ((transmissibility > 0) | keep_zero)
    dropped = len(keep) - np.count_nonzero(keep)
    if dropped:
        logger.info(
            f"{dropped} of {len(keep)} connections dropped: they touch an inactive cell or "
            "have no transmissibility."
        )

    return Connections(
        rows=np.stack([owner_rows[keep], neighbour_rows[keep]], axis=1),  # type: ignore[arg-type]
        transmissibility=transmissibility[keep],  # type: ignore[arg-type]
        depth_difference=(  # type: ignore[arg-type]
            gravity_constant
            * (depths[owner_cells[keep]] - depths[neighbour_cells[keep]]).astype(np.float64)
        ),
        kind=np.concatenate(kinds)[keep],  # type: ignore[arg-type]
        source=np.concatenate(sources)[keep].astype(INDEX_DTYPE),  # type: ignore[arg-type]
        threshold_pressure=np.zeros(np.count_nonzero(keep), dtype=np.float64),  # type: ignore[arg-type]
    )


def update_connection_transmissibilities(
    *,
    connections: Connections,
    grid: Grid,
    transmissibilities: ConnectionTransmissibilities,
    darcy_constant: Number,
) -> None:
    """
    Writes new transmissibilities into the connections, in place, so that the pattern and every
    array that follows it are kept.

    A connection that `build_connections` left out stays out: build them with `keep_zero` when a
    transmissibility may rise from zero.

    :param connections: The connections to update, as `build_connections` made them.
    :param grid: The grid they were made from.
    :param transmissibilities: The new geometric transmissibilities of the grid.
    :param darcy_constant: Converts a geometric face transmissibility to a flow transmissibility.
    :raises ValidationError: If a transmissibility is negative or not finite.
    """
    if connections.get_count() == 0:
        return

    face_ids = np.asarray(grid.interior_face_indices)
    flow = darcy_constant * np.asarray(transmissibilities.interior, dtype=np.float64)
    if transmissibilities.nnc is not None:
        flow = np.concatenate([flow, np.asarray(transmissibilities.nnc, dtype=np.float64)])
    if not np.all(np.isfinite(flow)) or np.any(flow < 0):
        raise ValidationError("Connection transmissibilities must be finite and not negative.")

    position_of_face = np.full(grid.n_faces, -1, dtype=np.int64)
    position_of_face[face_ids] = np.arange(len(face_ids))
    is_face = connections.kind == ConnectionKind.FACE
    source = connections.source.astype(np.int64)
    position = np.where(
        is_face, position_of_face[np.where(is_face, source, 0)], len(face_ids) + source
    )
    is_bridge = connections.kind == ConnectionKind.BRIDGE
    position = np.where(is_bridge, 0, position)
    connections.transmissibility[~is_bridge] = flow[position[~is_bridge]]


def build_boundary_faces(
    *,
    grid: Grid,
    transmissibilities: ConnectionTransmissibilities,
    active: ActiveCells,
    darcy_constant: Number,
    gravity_constant: Number,
    needs_no_transmissibility: BooleanArray[OneDimension] | None = None,
    interior_faces: IntArray[OneDimension] | None = None,
    interior_owners: IntArray[OneDimension] | None = None,
) -> BoundaryFaces:
    """
    Lists the boundary faces whose cell has a row, with their half-transmissibility and depth,
    and after them the interior faces a condition is attached to.

    :param grid: The grid.
    :param transmissibilities: Geometric transmissibilities of the grid.
    :param active: Which cells have rows.
    :param darcy_constant: Converts a geometric half-transmissibility to a flow one.
    :param gravity_constant: `gamma`, converting `density * depth` to pressure.
    :param needs_no_transmissibility: Shape `(n_faces,)`. The faces whose flow does not
        use the half-transmissibility (an aquifer, a productivity index, a flux), which are kept
        when it is zero. `None` keeps none of them.
    :param interior_faces: Global indices of the interior faces that are attached to. Their
        positions come after the last boundary face, and their half-transmissibility is zero.
    :param interior_owners: The cell each of `interior_faces` is attached on.
    :returns: The boundary faces. A face whose cell has no row is left out, and so is one whose
        half-transmissibility is zero unless `needs_no_transmissibility` keeps it.
    :raises ValidationError: If a half-transmissibility is negative or not finite.
    """
    face_ids = np.asarray(grid.boundary_face_indices)
    if len(face_ids) == 0 and (interior_faces is None or len(interior_faces) == 0):
        return BoundaryFaces(
            position=np.empty(0, dtype=INDEX_DTYPE),
            row=np.empty(0, dtype=INDEX_DTYPE),
            transmissibility=np.empty(0, dtype=np.float64),
            depth_difference=np.empty(0, dtype=np.float64),
        )

    face_cells = grid.face_cell_indices[face_ids]
    cells = np.maximum(face_cells[:, 0], face_cells[:, 1])
    transmissibility = darcy_constant * np.asarray(transmissibilities.boundary, dtype=np.float64)
    if interior_faces is not None and interior_owners is not None:
        face_ids = np.concatenate([face_ids, interior_faces])
        cells = np.concatenate([cells, interior_owners])
        transmissibility = np.concatenate([transmissibility, np.zeros(len(interior_faces))])
    if not np.all(np.isfinite(transmissibility)) or np.any(transmissibility < 0):
        raise ValidationError("Boundary transmissibilities must be finite and not negative.")

    rows = active.cell_to_row[cells]
    conducts = transmissibility > 0
    if needs_no_transmissibility is not None:
        conducts = conducts | needs_no_transmissibility
    keep = (rows != INACTIVE_ROW) & conducts
    face_depths = np.asarray(grid.face_centroids)[face_ids, 2].astype(np.float64)
    cell_depths = np.asarray(grid.cell_center_depths)[cells].astype(np.float64)
    return BoundaryFaces(
        position=np.flatnonzero(keep).astype(INDEX_DTYPE),  # type: ignore[arg-type]
        row=rows[keep].astype(INDEX_DTYPE),  # type: ignore[arg-type]
        transmissibility=transmissibility[keep],  # type: ignore[arg-type]
        depth_difference=gravity_constant * (cell_depths[keep] - face_depths[keep]),
    )


def _empty_connections() -> Connections:
    return Connections(
        rows=np.empty((0, 2), dtype=INDEX_DTYPE),
        transmissibility=np.empty(0),
        depth_difference=np.empty(0),
        kind=np.empty(0, dtype=np.int8),
        source=np.empty(0, dtype=INDEX_DTYPE),
        threshold_pressure=np.empty(0),
    )


def _ordered_pair_keys(
    *, rows: IntArray[TwoDimensions], n_rows: Integer
) -> IntArray[OneDimension]:
    """One int64 key `row * n_rows + column` per ordered pair, both directions of every connection."""
    owner = rows[:, 0].astype(np.int64)
    neighbour = rows[:, 1].astype(np.int64)
    return np.concatenate([owner * n_rows + neighbour, neighbour * n_rows + owner])  # type: ignore[return-value]


def build_block_pattern(*, n_rows: Integer, connections: Connections) -> BlockPattern:
    """
    Builds the block CSR pattern: a diagonal block per row and a block per ordered pair of
    connected rows. Several connections between the same two rows share one block.

    :param n_rows: Number of rows.
    :param connections: The connections.
    :returns: The pattern, columns sorted within each row.
    :raises ValueError: If the number of blocks does not fit in 32 bits.
    """
    diagonal = np.arange(n_rows, dtype=np.int64) * (n_rows + 1)
    keys = np.unique(
        np.concatenate([diagonal, _ordered_pair_keys(rows=connections.rows, n_rows=n_rows)])
    )
    if len(keys) > MAX_INDEX:
        raise ValueError(f"The Jacobian has {len(keys)} blocks, more than 32-bit indices hold.")

    pattern_rows = keys // n_rows
    indptr = np.zeros(n_rows + 1, dtype=INDEX_DTYPE)
    np.cumsum(np.bincount(pattern_rows, minlength=n_rows), out=indptr[1:])
    return BlockPattern(
        indptr=indptr,
        indices=(keys % n_rows).astype(INDEX_DTYPE),  # type: ignore[arg-type]
        diagonal_slot=np.searchsorted(keys, diagonal).astype(INDEX_DTYPE),  # type: ignore[arg-type]
    )


def build_row_connections(
    *, n_rows: Integer, connections: Connections, pattern: BlockPattern
) -> RowConnections:
    """
    Lists, per row, the connections it touches with their sign and Jacobian block.

    :param n_rows: Number of rows.
    :param connections: The connections.
    :param pattern: The pattern built from the same connections.
    :returns: The row-major lists. Within a row, entries keep the connection order.
    """
    n_connections = connections.get_count()
    owner = connections.rows[:, 0]
    neighbour = connections.rows[:, 1]

    entry_row = np.concatenate([owner, neighbour])
    entry_other = np.concatenate([neighbour, owner])
    entry_connection = np.concatenate([np.arange(n_connections), np.arange(n_connections)])
    entry_sign = np.concatenate([
        np.ones(n_connections, dtype=np.int8),
        -np.ones(n_connections, dtype=np.int8),
    ])

    order = np.argsort(entry_row, kind="stable")
    indptr = np.zeros(n_rows + 1, dtype=INDEX_DTYPE)
    np.cumsum(np.bincount(entry_row, minlength=n_rows), out=indptr[1:])

    # Blocks are sorted by (row, column), so the block of a pair is found by its key
    keys = (
        np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(pattern.indptr)) * n_rows
        + pattern.indices
    )
    pair_keys = entry_row.astype(np.int64) * n_rows + entry_other
    return RowConnections(
        indptr=indptr,
        connection=entry_connection[order].astype(INDEX_DTYPE),  # type: ignore[arg-type]
        sign=entry_sign[order],  # type: ignore[arg-type]
        slot=np.searchsorted(keys, pair_keys[order]).astype(INDEX_DTYPE),  # type: ignore[arg-type]
    )


class RowBlocks(typing.NamedTuple):
    """
    The rows split into fixed blocks, each with the connections that touch its rows, so that a
    kernel computes the flux of a connection once for the rows of a block that share it.

    The blocks depend on the grid only, never on the number of threads, so the sums a kernel makes
    are the same on any number of threads. A connection between two blocks is in both, and each
    writes only its own rows.
    """

    row_indptr: IntArray[OneDimension]
    """Shape `(n_blocks + 1,)` int32 - start of each block in `rows`."""

    rows: IntArray[OneDimension]
    """Shape `(n_rows,)` int32 - the rows of each block, in row order."""

    connection_indptr: IntArray[OneDimension]
    """Shape `(n_blocks + 1,)` int32 - start of each block in `connection` and `mode`."""

    connection: IntArray[OneDimension]
    """Shape `(n_entries,)` int32 - the connections that touch the block, in connection order."""

    mode: IntArray[OneDimension]
    """
    Shape `(n_entries,)` int8 - which rows of the connection the block writes: 1 the owner, 2 the
    neighbour, 3 both.
    """

    owner_slot: IntArray[OneDimension]
    """Shape `(n_connections,)` int32 - the block of the owner's row that holds the neighbour."""

    neighbour_slot: IntArray[OneDimension]
    """Shape `(n_connections,)` int32 - the block of the neighbour's row that holds the owner."""

    @property
    def n_blocks(self) -> Integer:
        """Number of blocks."""
        return len(self.row_indptr) - 1


def split_rows(
    *, n_rows: Integer, centers: FloatArray[TwoDimensions] | None
) -> IntArray[OneDimension]:
    """
    Assigns each row to a block: halves of the rows along the wider side of their bounding box
    in the first two coordinates, until a block holds at most `ROWS_PER_BLOCK` rows or there are
    `MAXIMUM_BLOCKS`. Without centres, runs of consecutive rows.

    :param n_rows: Number of rows.
    :param centers: Shape `(n_rows, 2)` the first two coordinates of each row's cell centre, or
        `None`.
    :returns: Shape `(n_rows,)` the block of each row.
    """
    block_of_row = np.zeros(n_rows, dtype=np.int64)
    if n_rows < MINIMUM_ROWS_TO_SPLIT:
        return block_of_row  # type: ignore[return-value]

    if centers is None:
        n_blocks = min(MAXIMUM_BLOCKS, -(-n_rows // ROWS_PER_BLOCK))
        return (np.arange(n_rows, dtype=np.int64) * n_blocks // n_rows).astype(np.int64)  # type: ignore[return-value]

    parts = [np.arange(n_rows)]
    while max(len(part) for part in parts) > ROWS_PER_BLOCK and len(parts) < MAXIMUM_BLOCKS:
        halves = []
        for part in parts:
            if len(part) <= ROWS_PER_BLOCK:
                halves.append(part)
                continue
            axis = int(np.argmax(np.ptp(centers[part], axis=0)))
            ordered = part[np.argsort(centers[part, axis], kind="stable")]
            middle = len(ordered) // 2
            halves.extend([np.sort(ordered[:middle]), np.sort(ordered[middle:])])
        parts = halves
    for block, part in enumerate(parts):
        block_of_row[part] = block
    return block_of_row  # type: ignore[return-value]


def build_row_blocks(
    *,
    n_rows: Integer,
    connections: Connections,
    row_connections: RowConnections,
    centers: FloatArray[TwoDimensions] | None = None,
) -> RowBlocks:
    """
    Splits the rows into blocks and lists the connections of each.

    :param n_rows: Number of rows.
    :param connections: The connections.
    :param row_connections: The connections of each row with the block each writes.
    :param centers: Shape `(n_rows, 2)` the first two coordinates of each row's cell centre, which
        keep the blocks compact, or `None`.
    :returns: The blocks.
    """
    n_connections = connections.get_count()
    block_of_row = split_rows(n_rows=n_rows, centers=centers)
    n_blocks = int(block_of_row.max()) + 1 if n_rows else 1
    owner_block = block_of_row[connections.rows[:, 0]]
    neighbour_block = block_of_row[connections.rows[:, 1]]
    one_block = owner_block == neighbour_block
    index = np.arange(n_connections)
    blocks = np.concatenate([owner_block, neighbour_block[~one_block]])
    entries = np.concatenate([index, index[~one_block]])
    modes = np.concatenate([
        np.where(one_block, 3, 1),
        np.full(int(np.count_nonzero(~one_block)), 2),
    ])
    # Per block, in connection order
    order = np.lexsort((entries, blocks))
    connection_indptr = np.zeros(n_blocks + 1, dtype=INDEX_DTYPE)
    np.cumsum(np.bincount(blocks, minlength=n_blocks), out=connection_indptr[1:])
    row_indptr = np.zeros(n_blocks + 1, dtype=INDEX_DTYPE)
    np.cumsum(np.bincount(block_of_row, minlength=n_blocks), out=row_indptr[1:])

    owner_slot = np.zeros(n_connections, dtype=INDEX_DTYPE)
    neighbour_slot = np.zeros(n_connections, dtype=INDEX_DTYPE)
    as_owner = row_connections.sign > 0
    owner_slot[row_connections.connection[as_owner]] = row_connections.slot[as_owner]
    neighbour_slot[row_connections.connection[~as_owner]] = row_connections.slot[~as_owner]
    return RowBlocks(
        row_indptr=row_indptr,
        rows=np.argsort(block_of_row, kind="stable").astype(INDEX_DTYPE),  # type: ignore[arg-type]
        connection_indptr=connection_indptr,
        connection=entries[order].astype(INDEX_DTYPE),  # type: ignore[arg-type]
        mode=modes[order].astype(np.int8),  # type: ignore[arg-type]
        owner_slot=owner_slot,
        neighbour_slot=neighbour_slot,
    )
