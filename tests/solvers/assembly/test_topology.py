"""Tests for `bores.solvers.assembly.topology`."""

import typing

import numpy as np
import pytest
import scipy.sparse as sparse

from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.reservoir.transmissibility import ConnectionTransmissibilities
from bores.solvers.assembly.topology import (
    INACTIVE_ROW,
    ActiveCells,
    BlockPattern,
    ConnectionKind,
    Connections,
    RowConnections,
    build_active_cell_map,
    build_block_pattern,
    build_boundary_faces,
    build_connections,
    build_row_blocks,
    build_row_connections,
    split_rows,
)
from bores.types import Number, NumberArray, OneDimension, UnitSystem

DARCY = 0.5
GAMMA = 2.0


def make_transmissibilities(grid: Grid, *, interior: float = 4.0) -> ConnectionTransmissibilities:
    nnc = None
    if grid.nnc_cell_indices is not None:
        nnc = np.asarray(grid.nnc_transmissibilities, dtype=float)
    return ConnectionTransmissibilities(
        interior=np.full(len(grid.interior_face_indices), interior),
        boundary=np.ones(len(grid.boundary_face_indices)),
        nnc=nnc,
        unit_system=UnitSystem.FIELD,
    )


class Topology(typing.NamedTuple):
    active: ActiveCells
    connections: Connections
    pattern: BlockPattern
    rows: RowConnections


def build_everything(grid: Grid, active_mask: np.ndarray | None = None) -> Topology:
    mask = np.ones(grid.n_cells, dtype=bool) if active_mask is None else active_mask
    active = build_active_cell_map(active_mask=mask)
    connections = build_connections(
        grid=grid,
        transmissibilities=make_transmissibilities(grid),
        active=active,
        darcy_constant=DARCY,
        gravity_constant=GAMMA,
    )
    pattern = build_block_pattern(n_rows=active.n_rows, connections=connections)
    rows = build_row_connections(n_rows=active.n_rows, connections=connections, pattern=pattern)
    return Topology(active, connections, pattern, rows)


def cartesian_with_nnc() -> Grid:
    # Cell 0 and cell 1 are face neighbours, so the NNC duplicates their pair; 0 and 11 do not touch
    return make_cartesian_grid(
        nx=3,
        ny=2,
        nz=2,
        dx=10.0,
        dy=10.0,
        dz=5.0,
        nnc_cell_indices=np.array([[0, 1], [0, 11]]),
        nnc_transmissibilities=np.array([7.0, 9.0]),
    )


def voronoi_grid() -> Grid:
    seeds = np.array([[1.0, 1.0], [3.0, 1.2], [5.0, 0.8], [1.2, 3.0], [3.1, 3.2], [5.2, 3.0]])
    return make_voronoi_grid(seeds, bounding_box=(0.0, 6.0, 0.0, 4.0), layer_thickness=[2.0, 2.0])


GRIDS = {
    "cartesian": lambda: make_cartesian_grid(nx=3, ny=2, nz=2, dx=10.0, dy=10.0, dz=5.0),
    "cartesian_with_nnc": cartesian_with_nnc,
    "voronoi": voronoi_grid,
}


@pytest.fixture(params=sorted(GRIDS))
def grid(request: pytest.FixtureRequest) -> Grid:
    return GRIDS[request.param]()


class TestActiveCellMap:
    """Active cells get consecutive rows in cell order; the others get none."""

    def test_rows_follow_cell_order(self) -> None:
        active = build_active_cell_map(active_mask=np.array([True, False, True, True, False]))
        assert active.row_to_cell.tolist() == [0, 2, 3]
        assert active.cell_to_row.tolist() == [0, INACTIVE_ROW, 1, 2, INACTIVE_ROW]
        assert active.n_rows == 3


class TestConnections:
    """Faces and NNCs form one list of positive flow transmissibilities."""

    def test_faces_are_scaled_by_the_darcy_constant_and_nncs_are_not(self) -> None:
        grid = cartesian_with_nnc()
        _, connections, _, _ = build_everything(grid)
        faces = connections.kind == ConnectionKind.FACE
        assert np.all(connections.transmissibility[faces] == 4.0 * DARCY)
        assert connections.transmissibility[~faces].tolist() == [7.0, 9.0]

    def test_the_depth_term_is_the_scaled_depth_difference(self) -> None:
        grid = make_cartesian_grid(nx=1, ny=1, nz=2, dx=10.0, dy=10.0, dz=5.0)
        _, connections, _, _ = build_everything(grid)
        depths = grid.cell_center_depths
        owner, neighbour = (int(row) for row in connections.rows[0])
        assert connections.depth_difference[0] == pytest.approx(
            GAMMA * (depths[owner] - depths[neighbour])
        )

    def test_connections_touching_an_inactive_cell_are_dropped(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        mask = np.array([True, False, True])
        active, connections, _, _ = build_everything(grid, mask)
        assert active.n_rows == 2
        assert connections.get_count() == 0

    def test_a_connection_without_transmissibility_is_dropped(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        active = build_active_cell_map(active_mask=np.ones(3, dtype=bool))
        transmissibilities = make_transmissibilities(grid)
        interior = np.asarray(transmissibilities.interior).copy()
        interior[0] = 0.0
        connections = build_connections(
            grid=grid,
            transmissibilities=transmissibilities._replace(interior=interior),
            active=active,
            darcy_constant=DARCY,
            gravity_constant=GAMMA,
        )
        assert connections.get_count() == 1

    def test_source_indices_point_back_to_the_grid(self) -> None:
        grid = cartesian_with_nnc()
        _, connections, _, _ = build_everything(grid)
        faces = connections.kind == ConnectionKind.FACE
        assert set(connections.source[faces]) == set(grid.interior_face_indices.tolist())
        assert connections.source[~faces].tolist() == [0, 1]


class TestBlockPattern:
    """The pattern is the diagonal plus every connected pair, in both directions."""

    def test_it_matches_a_scipy_matrix_built_from_the_connections(self, grid: Grid) -> None:
        active, connections, pattern, _ = build_everything(grid)
        n = active.n_rows
        owner, neighbour = connections.rows[:, 0], connections.rows[:, 1]
        reference = sparse.coo_matrix(
            (
                np.ones(2 * connections.get_count() + n),
                (
                    np.concatenate([owner, neighbour, np.arange(n)]),
                    np.concatenate([neighbour, owner, np.arange(n)]),
                ),
            ),
            shape=(n, n),
        ).tocsr()
        reference.sum_duplicates()
        reference.sort_indices()
        assert pattern.indptr.tolist() == reference.indptr.tolist()
        assert pattern.indices.tolist() == reference.indices.tolist()

    def test_columns_are_sorted_and_the_diagonal_slot_is_the_diagonal(self, grid: Grid) -> None:
        active, _, pattern, _ = build_everything(grid)
        for row in range(active.n_rows):
            columns = pattern.indices[pattern.indptr[row] : pattern.indptr[row + 1]]
            assert np.all(np.diff(columns) > 0)
            assert pattern.indices[pattern.diagonal_slot[row]] == row

    def test_the_pattern_is_symmetric(self, grid: Grid) -> None:
        active, _, pattern, _ = build_everything(grid)
        rows = np.repeat(np.arange(active.n_rows), np.diff(pattern.indptr))
        pairs = set(zip(rows.tolist(), pattern.indices.tolist(), strict=True))
        assert all((column, row) in pairs for row, column in pairs)

    def test_a_pair_joined_twice_has_one_block(self) -> None:
        grid = cartesian_with_nnc()  # the NNC (0, 1) repeats the face between cells 0 and 1
        _, _, pattern, _ = build_everything(grid)
        columns = pattern.indices[pattern.indptr[0] : pattern.indptr[1]]
        assert np.count_nonzero(columns == 1) == 1


class TestRowConnections:
    """Each connection is listed once for each of its two rows, with opposite signs."""

    def test_every_connection_appears_twice_with_opposite_signs(self, grid: Grid) -> None:
        _, connections, _, rows = build_everything(grid)
        for connection in range(connections.get_count()):
            entries = np.flatnonzero(rows.connection == connection)
            assert len(entries) == 2
            assert sorted(rows.sign[entries].tolist()) == [-1, 1]

    def test_the_owner_sees_the_positive_sign(self, grid: Grid) -> None:
        active, connections, _, rows = build_everything(grid)
        for row in range(active.n_rows):
            for entry in range(rows.indptr[row], rows.indptr[row + 1]):
                owner, neighbour = connections.rows[rows.connection[entry]]
                assert row == (owner if rows.sign[entry] == 1 else neighbour)

    def test_the_slot_holds_the_other_row_of_the_connection(self, grid: Grid) -> None:
        active, connections, pattern, rows = build_everything(grid)
        for row in range(active.n_rows):
            for entry in range(rows.indptr[row], rows.indptr[row + 1]):
                owner, neighbour = connections.rows[rows.connection[entry]]
                other = neighbour if rows.sign[entry] == 1 else owner
                assert pattern.indices[rows.slot[entry]] == other
                assert pattern.indptr[row] <= rows.slot[entry] < pattern.indptr[row + 1]

    def test_connections_between_the_same_rows_share_a_slot(self) -> None:
        grid = cartesian_with_nnc()
        _, connections, _, rows = build_everything(grid)
        joining_zero_and_one = [
            index
            for index, (owner, neighbour) in enumerate(connections.rows)
            if {int(owner), int(neighbour)} == {0, 1}
        ]
        assert len(joining_zero_and_one) == 2
        slots = {
            int(rows.slot[entry])
            for entry in np.flatnonzero(np.isin(rows.connection, joining_zero_and_one))
            if rows.indptr[0] <= entry < rows.indptr[1]
        }
        assert len(slots) == 1


class TestEmptyProblem:
    """A grid whose cells are all inactive has no connections and no blocks to speak of."""

    def test_no_connections_gives_only_diagonal_blocks(self) -> None:
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        active = ActiveCells(
            row_to_cell=np.array([0, 1], dtype=np.int32),
            cell_to_row=np.array([0, 1], dtype=np.int32),
        )
        transmissibilities = make_transmissibilities(grid, interior=0.0)
        connections = build_connections(
            grid=grid,
            transmissibilities=transmissibilities,
            active=active,
            darcy_constant=DARCY,
            gravity_constant=GAMMA,
        )
        pattern = build_block_pattern(n_rows=2, connections=connections)
        assert connections.get_count() == 0
        assert pattern.indices.tolist() == [0, 1]


class TestInvalidTransmissibilities:
    """A bad value is reported; only an exact zero is dropped quietly."""

    @pytest.mark.parametrize("bad", [np.nan, -1.0, np.inf])
    def test_a_non_finite_or_negative_transmissibility_is_an_error(self, bad: float) -> None:
        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        transmissibilities = make_transmissibilities(grid)
        interior = np.asarray(transmissibilities.interior).copy()
        interior[0] = bad
        with pytest.raises(ValidationError, match="finite"):
            build_connections(
                grid=grid,
                transmissibilities=transmissibilities._replace(interior=interior),
                active=build_active_cell_map(active_mask=np.ones(3, dtype=bool)),
                darcy_constant=DARCY,
                gravity_constant=GAMMA,
            )


class TestInactiveCellInTheMiddle:
    """Rows are renumbered, and the surviving connections follow the new numbers."""

    def test_connections_map_through_the_row_numbers(self) -> None:
        grid = make_cartesian_grid(nx=2, ny=2, nz=1, dx=10.0, dy=10.0, dz=5.0)
        mask = np.array([True, True, False, True])  # cell 2 is out; 0-1 and 1-3 survive
        topology = build_everything(grid, mask)
        assert topology.active.row_to_cell.tolist() == [0, 1, 3]
        pairs = {tuple(sorted(row)) for row in topology.connections.rows.tolist()}
        assert pairs == {(0, 1), (1, 2)}


class TestDtypes:
    """The dtypes are the contract with the compiled kernels."""

    def test_indices_are_int32_and_values_are_float64(self, grid: Grid) -> None:
        topology = build_everything(grid)
        connections, pattern, rows = topology.connections, topology.pattern, topology.rows
        assert connections.rows.dtype == np.int32
        assert connections.source.dtype == np.int32
        assert connections.kind.dtype == np.int8
        assert connections.transmissibility.dtype == np.float64
        assert connections.depth_difference.dtype == np.float64
        for array in (pattern.indptr, pattern.indices, pattern.diagonal_slot):
            assert array.dtype == np.int32
        assert rows.indptr.dtype == rows.connection.dtype == rows.slot.dtype == np.int32
        assert rows.sign.dtype == np.int8


class TestActiveMask:
    """Cell status, `MINPV` and a positive pore volume each take a cell out of the solver."""

    @staticmethod
    def mask(
        *,
        statuses: list[int] | None,
        pore_volumes: list[float],
        minimum: Number | NumberArray[OneDimension] | None,
    ) -> list[bool]:
        from types import SimpleNamespace

        from bores.reservoir.model import Reservoir
        from bores.solvers.assembly.topology import build_active_mask

        volumes = np.array(pore_volumes)
        reservoir = SimpleNamespace(
            pore_volumes=volumes, grid=SimpleNamespace(n_cells=len(volumes))
        )
        reservoir.compute_flow_mask = lambda minimum_pore_volume: Reservoir.compute_flow_mask(
            reservoir,  # type: ignore[arg-type]
            minimum_pore_volume,
        )
        grid = SimpleNamespace(
            n_cells=len(volumes),
            cell_statuses=None if statuses is None else np.array(statuses),
        )
        return build_active_mask(
            grid=grid,  # type: ignore[arg-type]
            reservoir=reservoir,  # type: ignore[arg-type]
            minimum_pore_volume=minimum,
        ).tolist()

    def test_an_inactive_cell_gets_no_row(self) -> None:
        assert self.mask(statuses=[1, 0, 1], pore_volumes=[5.0, 5.0, 5.0], minimum=None) == [
            True,
            False,
            True,
        ]

    def test_a_cell_below_the_minimum_pore_volume_gets_no_row(self) -> None:
        assert self.mask(statuses=None, pore_volumes=[5.0, 0.5, 5.0], minimum=1.0) == [
            True,
            False,
            True,
        ]

    def test_a_minimum_for_each_cell_is_compared_with_that_cell(self) -> None:
        minimum = np.array([6.0, 0.5, 5.0])
        assert self.mask(statuses=None, pore_volumes=[5.0, 0.5, 5.0], minimum=minimum) == [
            False,
            True,
            True,
        ]

    def test_a_cell_without_pore_volume_gets_no_row_even_with_no_minimum(self) -> None:
        assert self.mask(statuses=None, pore_volumes=[5.0, 0.0, 5.0], minimum=None) == [
            True,
            False,
            True,
        ]

    def test_without_statuses_every_cell_with_pore_volume_is_active(self) -> None:
        assert self.mask(statuses=None, pore_volumes=[1.0, 2.0], minimum=None) == [True, True]


class TestRowBlocks:
    """The rows are in fixed blocks, and each block holds every connection that touches its rows."""

    @pytest.fixture
    def blocks(self, grid: Grid, monkeypatch: pytest.MonkeyPatch):
        import bores.solvers.assembly.topology as topology_module

        monkeypatch.setattr(topology_module, "ROWS_PER_BLOCK", 3)
        monkeypatch.setattr(topology_module, "MINIMUM_ROWS_TO_SPLIT", 6)
        built = build_everything(grid)
        n_rows = built.active.n_rows
        blocks = build_row_blocks(
            n_rows=n_rows, connections=built.connections, row_connections=built.rows
        )
        return built, blocks

    def test_every_row_is_in_one_block(self, blocks) -> None:
        built, row_blocks = blocks
        assert row_blocks.n_blocks > 1
        np.testing.assert_array_equal(np.sort(row_blocks.rows), np.arange(built.active.n_rows))

    def test_a_block_holds_each_connection_of_its_rows_with_the_rows_it_writes(
        self, blocks
    ) -> None:
        built, row_blocks = blocks
        block_of_row = np.empty(built.active.n_rows, dtype=np.int64)
        for block in range(row_blocks.n_blocks):
            rows = row_blocks.rows[row_blocks.row_indptr[block] : row_blocks.row_indptr[block + 1]]
            block_of_row[rows] = block
        for block in range(row_blocks.n_blocks):
            start, stop = (
                row_blocks.connection_indptr[block],
                row_blocks.connection_indptr[block + 1],
            )
            listed = row_blocks.connection[start:stop]
            assert np.all(np.diff(listed) > 0)
            expected = {
                int(q)
                for q, (owner, neighbour) in enumerate(built.connections.rows)
                if block in (block_of_row[owner], block_of_row[neighbour])
            }
            assert set(listed.tolist()) == expected
            for connection, mode in zip(listed, row_blocks.mode[start:stop], strict=True):
                owner, neighbour = built.connections.rows[connection]
                assert bool(mode & 1) == (block_of_row[owner] == block)
                assert bool(mode & 2) == (block_of_row[neighbour] == block)

    def test_the_slots_are_those_of_the_pattern(self, blocks) -> None:
        built, row_blocks = blocks
        indices = built.pattern.indices
        for connection, (owner, neighbour) in enumerate(built.connections.rows):
            assert indices[row_blocks.owner_slot[connection]] == neighbour
            assert indices[row_blocks.neighbour_slot[connection]] == owner

    def test_few_rows_are_one_block(self) -> None:
        assert split_rows(n_rows=100, centers=None).max() == 0


class TestBoundaryFaces:
    """A boundary face is listed when its cell has a row and its flow can act."""

    @staticmethod
    def build(*, zero_at: int, needs: np.ndarray | None):
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        boundary = np.ones(len(grid.boundary_face_indices))
        boundary[zero_at] = 0.0
        transmissibilities = make_transmissibilities(grid)._replace(boundary=boundary)
        faces = build_boundary_faces(
            grid=grid,
            transmissibilities=transmissibilities,
            active=build_active_cell_map(active_mask=np.ones(grid.n_cells, dtype=bool)),
            darcy_constant=DARCY,
            gravity_constant=GAMMA,
            needs_no_transmissibility=needs,
        )
        return grid, faces

    def test_a_face_without_transmissibility_is_left_out(self) -> None:
        grid, faces = self.build(zero_at=0, needs=None)
        assert 0 not in faces.position.tolist()
        assert len(faces.position) == len(grid.boundary_face_indices) - 1

    def test_a_face_whose_flow_does_not_use_the_transmissibility_is_kept(self) -> None:
        grid, _ = self.build(zero_at=0, needs=None)
        needs = np.zeros(len(grid.boundary_face_indices), dtype=bool)
        needs[0] = True
        _, faces = self.build(zero_at=0, needs=needs)
        assert 0 in faces.position.tolist()
