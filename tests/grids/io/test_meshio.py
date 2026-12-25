"""Tests for `bores.grids.io.meshio`."""

import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from bores.errors import GridExportError, GridImportError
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


class TestFilesThatNameOtherFiles:
    """Formats that read other files for the mesh are read only when the caller says so."""

    @pytest.fixture
    def mesh_io(self) -> ModuleType:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio

        return meshio

    @pytest.fixture
    def secret(self, tmp_path: Path) -> Path:
        path = tmp_path / "secret.inp"
        path.write_text("*NODE\n1, 0.0, 0.0, 0.0\n")
        return path

    def test_an_abaqus_file_that_includes_another_is_refused_by_default(
        self, mesh_io: ModuleType, tmp_path: Path, secret: Path
    ) -> None:
        mesh = tmp_path / "mesh.inp"
        mesh.write_text(f"*INCLUDE, INPUT={secret}\n")
        with pytest.raises(GridImportError, match="allow_external_files"):
            mesh_io.load_mesh(mesh)

    @pytest.mark.parametrize("name", ["mesh.xdmf", "mesh.med", "mesh.h5m"])
    def test_a_format_that_opens_other_files_is_refused_by_default(
        self, mesh_io: ModuleType, tmp_path: Path, name: str
    ) -> None:
        mesh = tmp_path / name
        mesh.write_bytes(b"not read")
        with pytest.raises(GridImportError, match="allow_external_files"):
            mesh_io.load_mesh(mesh)
        with pytest.raises(GridImportError, match="allow_external_files"):
            mesh_io.load_mesh(b"not read", file_format=name.rpartition(".")[2])

    def test_the_caller_can_allow_them(
        self, mesh_io: ModuleType, tmp_path: Path, secret: Path
    ) -> None:
        mesh = tmp_path / "mesh.inp"
        mesh.write_text(f"*INCLUDE, INPUT={secret}\n")
        with pytest.raises(GridImportError) as error:
            mesh_io.load_mesh(mesh, allow_external_files=True)
        assert "allow_external_files" not in str(error.value)

    @pytest.mark.parametrize("file_format", ["../x", "vtu/../../x", "", "no-such-format", "VTU\n"])
    def test_a_format_that_is_not_one_of_meshios_is_refused(
        self, mesh_io: ModuleType, file_format: str
    ) -> None:
        with pytest.raises(GridImportError, match="format"):
            mesh_io.load_mesh(b"x", file_format=file_format)
        with pytest.raises(GridExportError, match="format"):
            mesh_io.dump_mesh(None, file_format=file_format)  # type: ignore[call-overload]


class TestWritingAMesh:
    """A mesh file is replaced whole or not at all."""

    def test_a_write_that_fails_leaves_the_earlier_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        target = tmp_path / "grid.vtk"
        target.write_text("earlier")
        monkeypatch.setattr(mesh_io, "_grid_to_mesh", lambda grid, cell_data: object())

        def fail(path: str, mesh: object, file_format: str) -> None:
            Path(path).write_text("half")
            raise OSError("disk full")

        monkeypatch.setattr(mesh_io.meshio, "write", fail)
        with pytest.raises(GridExportError):
            mesh_io.dump_mesh(None, target, file_format="vtk")  # type: ignore[call-overload]
        assert target.read_text() == "earlier"
        assert [path.name for path in tmp_path.iterdir()] == ["grid.vtk"]
