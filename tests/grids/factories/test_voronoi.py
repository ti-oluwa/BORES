"""Tests for `bores.grids.factories.voronoi`."""

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.types import IntArray, OneDimension


def voronoi_grid(statuses: IntArray[OneDimension] | None = None) -> Grid:
    rng = np.random.default_rng(3)
    return make_voronoi_grid(
        rng.random((15, 3)) * np.array([100, 100, 50]),
        bounding_box=(0.0, 100.0, 0.0, 100.0, 0.0, 50.0),
        cell_statuses=statuses,
    )


def assert_inactive_cells_are_isolated(grid: Grid, inactive: IntArray[OneDimension]) -> None:
    assert np.allclose(grid.cell_volumes[inactive], 0.0)
    assert np.isfinite(grid.cell_centroids).all() and np.isfinite(grid.cell_min_xyz).all()
    for cell in inactive:
        assert len(grid.get_cell_face_indices(cell)) == 0
        assert len(grid.get_cell_neighbor_indices(cell)) == 0
    for cell in range(grid.n_cells):
        assert not set(grid.get_cell_neighbor_indices(cell)) & set(inactive.tolist())


class TestInactiveCells:
    """Inactive cells in a Voronoi grid."""

    def test_voronoi_inactive_cells_have_no_faces_and_zero_volume(self) -> None:
        full = voronoi_grid()
        statuses = np.ones(full.n_cells, dtype=np.int8)
        statuses[[4, 9]] = 0
        grid = voronoi_grid(statuses)
        assert grid.n_cells == full.n_cells
        assert_inactive_cells_are_isolated(grid, np.array([4, 9]))
        assert grid.cell_volumes.sum() == pytest.approx(
            full.cell_volumes.sum() - full.cell_volumes[[4, 9]].sum()
        )
        assert grid.n_faces < full.n_faces
