"""Tests for the geometry `bores.grids.base.Grid` derives from its faces."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.io.grdecl import load_grdecl
from bores.types import FloatArray, OneDimension, UnitSystem
from tests.factories import DATA_DIR, SPE1_DECK


def volumes(grid: Grid) -> FloatArray[OneDimension]:
    assert grid.cell_volumes is not None
    return grid.cell_volumes  # type: ignore[return-value]


def face_closure(grid: Grid) -> float:
    """Largest residual of a cell's outward face area vectors, relative to its surface area."""
    owner, neighbour = grid.face_cell_indices[:, 0], grid.face_cell_indices[:, 1]
    area_vectors = grid.face_unit_normals * grid.face_areas[:, None]
    residual = np.zeros((grid.n_cells, 3))
    surface = np.zeros(grid.n_cells)
    has_neighbour = neighbour >= 0
    np.add.at(residual, owner, area_vectors)
    np.add.at(residual, neighbour[has_neighbour], -area_vectors[has_neighbour])
    np.add.at(surface, owner, grid.face_areas)
    np.add.at(surface, neighbour[has_neighbour], grid.face_areas[has_neighbour])
    return float((np.linalg.norm(residual, axis=1) / surface).max())


def make_grids() -> dict[str, Grid]:
    spe1 = Grid.from_deck(DeckFile(str(SPE1_DECK), encoding="utf-8"))
    return {
        "cartesian": make_cartesian_grid(
            nx=3,
            ny=2,
            nz=2,
            dx=np.array([10.0, 20.0, 30.0]),  # type: ignore[arg-type]
            dy=5.0,
            dz=np.array([4.0, 6.0]),  # type: ignore[arg-type]
            origin=(1.0, 2.0, 3.0),  # type: ignore[arg-type]
        ),
        "spe1": spe1,
        "corner point": load_grdecl(DATA_DIR / "cp.grdecl", unit_system=UnitSystem.METRIC),
        "pillar": load_grdecl(DATA_DIR / "pillar_36x48.grdecl", unit_system=UnitSystem.METRIC),
    }


@pytest.fixture(scope="module", params=["cartesian", "spe1", "corner point", "pillar"])
def grid(request: pytest.FixtureRequest) -> Grid:
    return make_grids()[request.param]


class TestFaceOrientation:
    """Face normals point from a face's owner to its neighbour, and out of the grid at the boundary."""

    def test_an_interior_normal_points_from_owner_to_neighbour(self, grid: Grid) -> None:
        faces = grid.interior_face_indices
        owner, neighbour = grid.face_cell_indices[faces, 0], grid.face_cell_indices[faces, 1]
        along = np.einsum(
            "ij,ij->i",
            grid.cell_centroids[neighbour] - grid.cell_centroids[owner],  # type: ignore[index]
            grid.face_unit_normals[faces],
        )
        assert (along > 0.0).all()

    def test_a_boundary_normal_points_out_of_its_cell(self, grid: Grid) -> None:
        faces = grid.boundary_face_indices
        outward = np.einsum(
            "ij,ij->i",
            grid.face_centroids[faces] - grid.cell_centroids[grid.face_cell_indices[faces, 0]],  # type: ignore[index]
            grid.face_unit_normals[faces],
        )
        assert (outward > 0.0).all()

    def test_a_cell_is_closed_by_its_faces(self, grid: Grid) -> None:
        assert face_closure(grid) < 1e-9


class TestCellVolumes:
    """Volumes and centroids follow from the geometry."""

    def test_a_cartesian_cell_is_its_block(self) -> None:
        grid = make_grids()["cartesian"]
        assert volumes(grid).sum() == pytest.approx(60.0 * 10.0 * 10.0)
        assert volumes(grid)[0] == pytest.approx(10.0 * 5.0 * 4.0)
        assert grid.cell_centroids[0] == pytest.approx([1.0 + 5.0, 2.0 + 2.5, 3.0 + 2.0])  # type: ignore[index]

    def test_spe1_cells_are_the_deck_blocks(self) -> None:
        grid = make_grids()["spe1"]
        assert volumes(grid)[0] == pytest.approx(1000.0 * 1000.0 * 20.0)
        assert volumes(grid).sum() == pytest.approx(10 * 10 * (20.0 + 30.0 + 50.0) * 1000.0**2)

    def test_every_cell_of_these_grids_has_volume(self, grid: Grid) -> None:
        assert (volumes(grid) > 0.0).all()
