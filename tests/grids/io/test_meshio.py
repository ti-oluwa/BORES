"""Tests for `bores.grids.io.meshio`."""

import warnings

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.types import UnitSystem


def face_set(
    grid: Grid,
) -> (
    dict[
        tuple[tuple, ...] | tuple[tuple, tuple, tuple, tuple] | tuple[tuple, tuple, tuple],
        tuple[int, int],
    ]
    | dict[tuple[tuple, tuple, tuple, tuple], tuple[int, int]]
):
    faces = {}
    for face in range(grid.n_faces):
        start, end = grid.face_vertex_offsets[face], grid.face_vertex_offsets[face + 1]
        key = tuple(
            sorted(
                map(
                    tuple,
                    np.round(grid.vertex_coordinates[grid.face_vertex_indices[start:end]], 9),
                )
            )
        )
        faces[key] = tuple(sorted(int(cell) for cell in grid.face_cell_indices[face]))
    return faces


def voronoi_grid(statuses: None = None) -> Grid:
    rng = np.random.default_rng(3)
    return make_voronoi_grid(
        rng.random((20, 3)) * np.array([100, 100, 50]),
        bounding_box=(0.0, 100.0, 0.0, 100.0, 0.0, 50.0),
        cell_statuses=statuses,
    )


class TestMeshio:
    """Round trips and unit handling through `meshio`."""

    def test_meshio_unit_system_declares_the_mesh_units(self) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        grid = make_cartesian_grid(
            nx=1, ny=1, nz=1, dx=1.0, dy=1.0, dz=1.0, unit_system=UnitSystem.METRIC
        )
        payload = mesh_io.dump_mesh(grid, file_format="vtu")
        loaded = mesh_io.load_mesh(payload, file_format="vtu", unit_system=UnitSystem.METRIC)
        assert loaded.unit_system == UnitSystem.METRIC
        assert loaded.cell_volumes[0] == pytest.approx(1.0)


class TestMeshioExport:
    """Exporting skewed hexahedra through `meshio`."""

    def test_meshio_warns_when_a_cell_has_to_be_approximated(self) -> None:
        pytest.importorskip("meshio")
        from bores.grids.factories.voronoi import make_voronoi_grid
        from bores.grids.io import meshio as mesh_io

        rng = np.random.default_rng(3)
        grid = make_voronoi_grid(
            rng.random((12, 3)) * np.array([100, 100, 50]),
            bounding_box=(0.0, 100.0, 0.0, 100.0, 0.0, 50.0),
        )
        with pytest.warns(UserWarning, match="bounding box"):
            mesh_io.dump_mesh(grid, file_format="vtk")


class TestMeshioVtk:
    """`meshio` and VTK files that hold polyhedra."""

    def test_meshio_uses_exact_polyhedra_for_vtu_and_standard_cells_for_hexahedral_grids(
        self,
    ) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            voronoi = voronoi_grid()
            loaded = mesh_io.load_mesh(
                mesh_io.dump_mesh(voronoi, file_format="vtu"), file_format="vtu"
            )
        assert face_set(loaded) == face_set(voronoi)

        cartesian = make_cartesian_grid(nx=3, ny=2, nz=2, dx=10.0, dy=10.0, dz=5.0)
        payload = mesh_io.dump_mesh(cartesian, file_format="vtu")
        assert b'<DataArray type="UInt8" Name="types"' not in payload or b">42" not in payload
        assert face_set(mesh_io.load_mesh(payload, file_format="vtu")) == face_set(cartesian)

    def test_vtk_legacy_still_warns_when_it_has_to_approximate(self) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        with pytest.warns(UserWarning, match="bounding box"):
            mesh_io.dump_mesh(voronoi_grid(), file_format="vtk")
