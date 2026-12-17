"""Tests for `bores.grids.factories.polyhedral`."""

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.polyhedral import make_polyhedral_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.types import IntArray, Number, OneDimension


def assert_inactive_cells_are_isolated(grid: Grid, inactive: IntArray[OneDimension]) -> None:
    assert np.allclose(grid.cell_volumes[inactive], 0.0)
    assert np.isfinite(grid.cell_centroids).all() and np.isfinite(grid.cell_min_xyz).all()
    for cell in inactive:
        assert len(grid.get_cell_face_indices(cell)) == 0
        assert len(grid.get_cell_neighbor_indices(cell)) == 0
    for cell in range(grid.n_cells):
        assert not set(grid.get_cell_neighbor_indices(cell)) & set(inactive.tolist())


class TestInactiveCells:
    """Inactive cells in a polyhedral grid."""

    def test_polyhedral_inactive_cells_have_no_faces(self) -> None:
        points = np.array(
            [[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], dtype=float
        )
        cells = [[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]]
        grid = make_polyhedral_grid(
            vertex_coordinates=points,
            cell_blocks=[{"cell_type": "hexahedron", "connectivity": cells}],
            cell_statuses=np.array([1, 0], dtype=np.int8),
        )
        assert grid.n_cells == 2
        assert_inactive_cells_are_isolated(grid, np.array([1]))
        assert grid.cell_volumes[0] == pytest.approx(1.0)


class TestMakePolyhedralGrid:
    """Building a polyhedral grid from lists and element tables."""

    def test_polyhedral_accepts_plain_lists_and_wide_dtypes(self) -> None:
        points = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ]
        grid = make_polyhedral_grid(
            vertex_coordinates=points,
            cell_blocks=[{"cell_type": "hexahedron", "connectivity": [list(range(8))]}],
        )
        assert grid.cell_volumes[0] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "cell_type, points, volume",
        [
            ("tetra", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], 1 / 6),
            ("wedge", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], 0.5),
            ("pyramid", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], 1 / 3),
        ],
    )
    def test_element_face_tables_have_outward_normals(
        self,
        cell_type: str,
        points: list[list[Number | int] | list[int]] | list[list[int]],
        volume: Number,
    ) -> None:
        grid = make_polyhedral_grid(
            vertex_coordinates=np.array(points, float),
            cell_blocks=[{"cell_type": cell_type, "connectivity": [list(range(len(points)))]}],
        )
        assert grid.cell_volumes[0] == pytest.approx(volume)
        for face in grid.get_cell_face_indices(0):
            outward = grid.face_centroids[face] - grid.cell_centroids[0]
            assert np.dot(grid.get_face_normal_for_cell(face, 0), outward) > 0

    @pytest.mark.parametrize("seed", range(10))
    def test_voronoi_2d_fills_the_box(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        thickness = rng.random(int(rng.integers(1, 4))) * 10 + 1
        grid = make_voronoi_grid(
            rng.random((int(rng.integers(8, 60)), 2)) * 1000,
            bounding_box=(0.0, 1000.0, 0.0, 1000.0),
            z_top=2000.0,
            layer_thickness=thickness,
        )
        assert grid.cell_volumes.sum() == pytest.approx(1e6 * thickness.sum(), rel=1e-10)
