"""Tests for `bores.grids.factories.cartesian`."""

import numpy as np
import pytest

from bores.datastructures import MapAxes
from bores.errors import ValidationError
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

    def test_a_face_a_fault_lists_twice_is_listed_twice(self) -> None:
        records = [FaultRecord("F", 3, 3, 1, 1, 1, 1, "X")] * 2
        grid = make_cartesian_grid(
            nx=5, ny=4, nz=3, dx=10.0, dy=10.0, dz=1.0, fault_records=records
        )
        faces = (grid.fault_face_indices or {})["F"]
        # The multiplier of the fault then applies once for each listing
        assert len(faces) == 2
        assert faces[0] == faces[1]


def make_axes(*, y_axis_point: tuple[float, float]) -> MapAxes:
    return MapAxes(
        origin=np.array([1000.0, 5000.0]),
        map_x_axis_point=np.array([1100.0, 5000.0]),
        map_y_axis_point=np.array(y_axis_point),
    )


class TestMapAxes:
    """A `MAPAXES` places the grid in map space, mirrored or not."""

    @pytest.mark.parametrize(
        "y_axis_point", [(1000.0, 4900.0), (1000.0, 5100.0)], ids=["mirrored", "right-handed"]
    )
    def test_the_cells_keep_their_volume(self, y_axis_point: tuple[float, float]) -> None:
        grid = make_cartesian_grid(
            nx=2,
            ny=2,
            nz=1,
            dx=10.0,
            dy=10.0,
            dz=5.0,
            map_axes=make_axes(y_axis_point=y_axis_point),
        )
        np.testing.assert_allclose(grid.cell_volumes, 10.0 * 10.0 * 5.0)

    @pytest.mark.parametrize(
        "y_axis_point", [(1000.0, 4900.0), (1000.0, 5100.0)], ids=["mirrored", "right-handed"]
    )
    def test_every_boundary_face_points_out_of_its_cell(
        self, y_axis_point: tuple[float, float]
    ) -> None:
        grid = make_cartesian_grid(
            nx=2,
            ny=2,
            nz=2,
            dx=10.0,
            dy=10.0,
            dz=5.0,
            map_axes=make_axes(y_axis_point=y_axis_point),
        )
        owner = grid.face_cell_indices[:, 0]
        boundary = grid.face_cell_indices[:, 1] < 0
        outward = grid.face_centroids[boundary] - grid.cell_centroids[owner[boundary]]
        assert np.all(np.einsum("ij,ij->i", grid.face_unit_normals[boundary], outward) > 0.0)

    def test_axes_that_are_not_perpendicular_are_rejected(self) -> None:
        slanted = make_axes(y_axis_point=(1050.0, 5087.0))
        with pytest.raises(ValidationError, match="perpendicular"):
            make_cartesian_grid(nx=2, ny=2, nz=1, dx=10.0, dy=10.0, dz=5.0, map_axes=slanted)
