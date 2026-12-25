"""Tests for `bores.grids.io.meshio`."""

import base64
import os
import struct
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from bores.errors import GridExportError, GridImportError, UnsafeDataError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.grids.io.vtu import check_decompressed_size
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


def compressed_document(*, n_blocks: int, block_size: int, last_size: int) -> bytes:
    """A `.vtu` document with one compressed array whose header declares the given sizes."""
    header = base64.b64encode(struct.pack("<3Q", n_blocks, block_size, last_size)).decode()
    return (
        '<VTKFile type="UnstructuredGrid" compressor="vtkZLibDataCompressor" header_type="UInt64">'
        f'<UnstructuredGrid><Piece><Points><DataArray type="Float64" Name="Points" format="binary">{header}'
        "</DataArray></Points></Piece></UnstructuredGrid></VTKFile>"
    ).encode()


class TestMeshFileLimits:
    """A mesh file is a regular file within the size limit, read once."""

    @pytest.fixture
    def mesh_io(self) -> ModuleType:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio

        return meshio

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_is_refused_and_not_waited_for(
        self, mesh_io: ModuleType, tmp_path: Path
    ) -> None:
        path = tmp_path / "mesh.vtu"
        os.mkfifo(path)
        with pytest.raises(UnsafeDataError, match="not a regular file"):
            mesh_io.load_mesh(path)

    def test_a_file_over_the_limit_is_refused(
        self, mesh_io: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "mesh.vtu"
        path.write_bytes(b"x" * 50)
        monkeypatch.setattr(mesh_io, "MAXIMUM_MESH_BYTES", 10)
        with pytest.raises(UnsafeDataError, match="limit"):
            mesh_io.load_mesh(path)

    def test_bytes_over_the_limit_are_refused(
        self, mesh_io: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mesh_io, "MAXIMUM_MESH_BYTES", 10)
        with pytest.raises(UnsafeDataError, match="bytes"):
            mesh_io.load_mesh(b"x" * 50, file_format="vtu")

    def test_a_missing_file_is_a_grid_import_error_that_does_not_echo_a_long_name(
        self, mesh_io: ModuleType, tmp_path: Path
    ) -> None:
        with pytest.raises(GridImportError, match="not found"):
            mesh_io.load_mesh(tmp_path / "missing.vtu")

    def test_a_file_that_meshio_cannot_read_is_a_grid_import_error(
        self, mesh_io: ModuleType, tmp_path: Path
    ) -> None:
        path = tmp_path / "mesh.msh"
        path.write_bytes(b"\xff\xfe not a mesh")
        with pytest.raises(GridImportError):
            mesh_io.load_mesh(path)

    def test_a_file_is_read_by_path(self, mesh_io: ModuleType, tmp_path: Path) -> None:
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=1.0, dy=1.0, dz=1.0)
        path = tmp_path / "mesh.vtu"
        path.write_bytes(mesh_io.dump_mesh(grid, file_format="vtu"))
        assert mesh_io.load_mesh(path).n_cells == 2

    def test_stored_geometry_can_be_left_unused(self, mesh_io: ModuleType) -> None:
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=1.0, dy=1.0, dz=1.0)
        payload = mesh_io.dump_mesh(grid, file_format="vtu")
        loaded = mesh_io.load_mesh(payload, file_format="vtu", use_stored_geometry=False)
        np.testing.assert_allclose(loaded.cell_volumes, grid.cell_volumes)


class TestCompressedVtu:
    """A compressed document is refused, before it is decompressed, if it would expand too far."""

    def test_a_document_that_declares_a_huge_array_is_refused(self) -> None:
        document = compressed_document(n_blocks=1, block_size=2**40, last_size=0)
        with pytest.raises(UnsafeDataError, match="expand"):
            check_decompressed_size(document, maximum_bytes=2**33)

    def test_many_blocks_add_up(self) -> None:
        document = compressed_document(n_blocks=1000, block_size=2**30, last_size=7)
        with pytest.raises(UnsafeDataError, match="expand"):
            check_decompressed_size(document, maximum_bytes=2**33)

    def test_a_small_declared_size_is_allowed(self) -> None:
        document = compressed_document(n_blocks=3, block_size=100, last_size=50)
        check_decompressed_size(document, maximum_bytes=250)
        with pytest.raises(UnsafeDataError):
            check_decompressed_size(document, maximum_bytes=249)

    def test_a_damaged_header_is_a_grid_import_error(self) -> None:
        document = compressed_document(n_blocks=1, block_size=1, last_size=0).replace(
            b"AQAAAAAAAAA", b"!!!!!!!!!!!"
        )
        with pytest.raises(GridImportError, match="header"):
            check_decompressed_size(document, maximum_bytes=2**33)

    def test_a_document_that_is_not_compressed_is_not_checked(self) -> None:
        check_decompressed_size(b'<VTKFile type="UnstructuredGrid"/>', maximum_bytes=0)

    def test_a_compressed_document_that_declares_a_huge_array_is_refused_by_the_loader(
        self,
    ) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        document = compressed_document(n_blocks=1, block_size=2**40, last_size=0)
        with pytest.raises(UnsafeDataError, match="expand"):
            mesh_io.load_mesh(document, file_format="vtu")

    def test_a_compressed_document_written_by_meshio_is_read(self, tmp_path: Path) -> None:
        meshio = pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        mesh = meshio.Mesh(points, [("tetra", np.array([[0, 1, 2, 3]]))])
        path = tmp_path / "tetra.vtu"
        meshio.write(path, mesh, file_format="vtu", binary=True, compression="zlib")
        assert mesh_io.load_mesh(path).cell_volumes[0] == pytest.approx(1 / 6)


class TestExternalFiles:
    """`tetgen` reads a second file beside the one it is given, so it needs permission."""

    def test_tetgen_is_refused_unless_external_files_are_allowed(self, tmp_path: Path) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        path = tmp_path / "mesh.node"
        path.write_text("0 3 0 0\n")
        with pytest.raises(GridImportError, match="allow_external_files"):
            mesh_io.load_mesh(path)
        with pytest.raises(GridImportError, match="allow_external_files"):
            mesh_io.load_mesh(b"0 3 0 0\n", file_format="tetgen")


class TestMeshToGrid:
    """Point numbers that a cell names are checked before they are made 32-bit."""

    @pytest.mark.parametrize("index", [2**32, 2**31, -1, 4])
    def test_a_cell_that_names_a_point_the_mesh_lacks_is_refused(self, index: int) -> None:
        meshio = pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        mesh = meshio.Mesh(points, [("tetra", np.array([[0, 1, 2, index]], dtype=np.int64))])
        with pytest.raises(GridImportError, match="outside"):
            mesh_io._mesh_to_grid(mesh)

    def test_points_that_are_not_two_or_three_dimensional_are_refused(self) -> None:
        meshio = pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        mesh = meshio.Mesh(np.zeros((4, 4)), [("tetra", np.array([[0, 1, 2, 3]]))])
        with pytest.raises(GridImportError, match="coordinates"):
            mesh_io._mesh_to_grid(mesh)
