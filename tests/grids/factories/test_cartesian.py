"""Tests for `bores.grids.factories.cartesian`."""

from bores.grids.factories.base import FaultRecord
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.utils import classify_boundary_cells
from bores.types import Side


def _fault_cells(direction: str, i: int) -> list[tuple[int, int]]:
    grid = make_cartesian_grid(
        nx=5,
        ny=4,
        nz=3,
        dx=10.0,
        dy=10.0,
        dz=1.0,
        fault_records=[FaultRecord("F", i, i, 1, 1, 1, 1, direction)],
    )
    faces = (grid.fault_face_indices or {}).get("F", [])
    return [tuple(int(c) for c in grid.face_cell_indices[f]) for f in faces]


class TestMakeCartesianGrid:
    """Cartesian grids: boundary faces, dimensions and fault directions."""

    def test_boundary_faces_have_real_owner_and_minus_one_neighbour(self) -> None:
        grid = make_cartesian_grid(nx=4, ny=3, nz=2, dx=10.0, dy=10.0, dz=1.0)
        boundary = grid.face_cell_indices[grid.boundary_face_indices]
        assert (boundary[:, 0] >= 0).all()
        assert (boundary[:, 1] == -1).all()
        cells = classify_boundary_cells(grid)
        assert sorted(cells[Side.WEST].tolist()) == [i for i in range(24) if i % 4 == 0]
        assert all(len(cells[side]) > 0 and (cells[side] >= 0).all() for side in Side)

    def test_cartesian_grid_has_dimensions(self) -> None:
        grid = make_cartesian_grid(nx=4, ny=3, nz=2, dx=10.0, dy=10.0, dz=1.0)
        assert tuple(grid.dimensions) == (4, 3, 2)
        assert grid.flat_index(1, 0, 0) == 1

    def test_negative_fault_directions_select_the_negative_face(self) -> None:
        assert _fault_cells("X", 3) == [(2, 3)]
        assert _fault_cells("X-", 3) == [(1, 2)]
        assert _fault_cells("X-", 1) == []
        assert _fault_cells("X", 5) == []
