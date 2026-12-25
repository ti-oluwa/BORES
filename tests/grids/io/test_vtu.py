"""Tests for `bores.grids.io.vtu`."""

import typing
from collections.abc import Callable

import numpy as np
import pytest

from bores.errors import GridExportError, GridImportError
from bores.grids.base import Grid
from bores.grids.factories.corner_point import make_corner_point_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.grids.io.vtu import dump_polyhedral, load_polyhedral
from bores.types import IntArray, OneDimension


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


def voronoi_grid(statuses: IntArray[OneDimension] | None = None) -> Grid:
    rng = np.random.default_rng(3)
    return make_voronoi_grid(
        rng.random((20, 3)) * np.array([100, 100, 50]),
        bounding_box=(0.0, 100.0, 0.0, 100.0, 0.0, 50.0),
        cell_statuses=statuses,
    )


def faulted_hex_grid() -> Grid:
    coord = np.zeros((2, 3, 6))
    for j in range(2):
        for i in range(3):
            coord[j, i] = [i * 10, j * 10, -50, i * 10, j * 10, 200]
    zcorn = np.zeros((4, 2, 4))
    zcorn[0], zcorn[1], zcorn[2], zcorn[3] = 0.0, 10.0, 10.0, 20.0
    zcorn[:, :, 2:] += 5.0  # the right column drops by half a cell: a fault at the first pillar
    return make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (2, 1, 2)})


class TestPolyhedralVtu:
    """VTK XML polyhedron reading and writing."""

    @pytest.mark.parametrize("make_grid", [voronoi_grid, faulted_hex_grid])
    def test_polyhedral_vtu_round_trip_is_exact(
        self, make_grid: Callable[..., typing.Any]
    ) -> None:
        grid = make_grid()
        loaded = load_polyhedral(dump_polyhedral(grid))
        assert loaded is not None
        assert loaded.n_cells == grid.n_cells
        assert face_set(loaded) == face_set(grid)
        assert np.allclose(loaded.cell_volumes, grid.cell_volumes)
        assert np.allclose(loaded.cell_centroids, grid.cell_centroids)

    def test_cells_next_to_inactive_cells_keep_their_stored_geometry(self) -> None:
        statuses = np.where(np.arange(20) % 7 == 3, 0, 1).astype(np.int8)
        grid = voronoi_grid(statuses)
        active = statuses == 1
        loaded = load_polyhedral(dump_polyhedral(grid))
        assert loaded.n_cells == int(active.sum())
        assert np.allclose(loaded.cell_volumes, grid.cell_volumes[active])
        assert np.allclose(loaded.cell_min_xyz, grid.cell_min_xyz[active])
        assert np.allclose(loaded.cell_max_xyz, grid.cell_max_xyz[active])

    def test_cell_data_is_written_and_validated(self) -> None:
        grid = voronoi_grid()
        payload = dump_polyhedral(
            grid, cell_data={"pressure": np.arange(grid.n_cells, dtype=float)}
        )
        assert b'Name="pressure"' in payload and b'Name="cell_index"' in payload
        with pytest.raises(GridExportError):
            dump_polyhedral(grid, cell_data={"bad": np.zeros(3)})

    def test_documents_that_are_not_polyhedral_are_left_to_a_generic_reader(self) -> None:
        assert load_polyhedral(b"not xml at all") is None
        plain = (
            b'<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="0" '
            b'NumberOfCells="1"><Cells><DataArray type="UInt8" Name="types" format="ascii">12'
            b"</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>"
        )
        assert load_polyhedral(plain) is None

    def test_binary_polyhedron_arrays_are_rejected_clearly(self) -> None:
        grid = voronoi_grid()
        payload = dump_polyhedral(grid).replace(
            b'format="ascii" Name="faces"', b'format="binary" Name="faces"'
        )
        with pytest.raises(GridImportError):
            load_polyhedral(payload)


TETRAHEDRON_POINTS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
TETRAHEDRON_FACES = [4, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3]


def polyhedron_document(
    *,
    points: list[float] | None = None,
    faces: list[int] | None = None,
    face_offsets: list[int] | None = None,
    stored: bool = False,
) -> bytes:
    """A VTK XML document with polyhedron cells whose arrays are the given numbers."""

    def array(name: str, values: list[float] | list[int], dtype: str) -> str:
        text = " ".join(str(value) for value in values)
        return f'<DataArray type="{dtype}" Name="{name}" format="ascii">{text}</DataArray>'

    points = TETRAHEDRON_POINTS if points is None else points
    faces = TETRAHEDRON_FACES if faces is None else faces
    face_offsets = [len(faces)] if face_offsets is None else face_offsets
    stored_arrays = (
        array("bores_cell_volume", [123.0], "Float64")
        + array("bores_cell_centroid", [0.25, 0.25, 0.25], "Float64")
        + array("bores_cell_min", [0.0, 0.0, 0.0], "Float64")
        + array("bores_cell_max", [1.0, 1.0, 1.0], "Float64")
        if stored
        else ""
    )
    return (
        '<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece>'
        f"<Points>{array('Points', points, 'Float64')}</Points>"
        f"<Cells>{array('types', [42] * len(face_offsets), 'UInt8')}"
        f"{array('faces', faces, 'Int64')}{array('faceoffsets', face_offsets, 'Int64')}</Cells>"
        f"<CellData>{stored_arrays}</CellData>"
        "</Piece></UnstructuredGrid></VTKFile>"
    ).encode()


class TestLoadPolyhedral:
    """Polyhedron arrays that do not fit their cells are refused, not looped over."""

    def test_a_well_formed_document_is_read(self) -> None:
        grid = load_polyhedral(polyhedron_document())
        assert grid is not None
        assert grid.cell_volumes[0] == pytest.approx(1 / 6)

    @pytest.mark.parametrize(
        "faces",
        [
            [4, 3, 0, 2, 1, -1, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [4, 10**18, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [4, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 2**32 + 1],
            [4, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, -1],
            [4, 3, 0, 2, 4, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [10**18, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [0, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [-4, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3],
            [4, 2, 0, 2, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0, 3, 3],
            [4, 3, 0, 2, 1, 3, 0, 1, 3, 3, 1, 2, 3, 3, 2, 0],
        ],
    )
    def test_faces_that_do_not_fit_their_cell_are_refused(self, faces: list[int]) -> None:
        with pytest.raises(GridImportError):
            load_polyhedral(polyhedron_document(faces=faces, face_offsets=[len(faces)]))

    @pytest.mark.parametrize(
        "face_offsets",
        [[0], [-5], [18], [16], [17, 17], [10, 17]],
    )
    def test_offsets_that_do_not_increase_to_the_end_are_refused(
        self, face_offsets: list[int]
    ) -> None:
        with pytest.raises(GridImportError):
            load_polyhedral(polyhedron_document(face_offsets=face_offsets))

    def test_text_that_is_not_a_number_is_refused(self) -> None:
        payload = polyhedron_document().replace(b" 1 0 0", b" x 0 0", 1)
        with pytest.raises(GridImportError):
            load_polyhedral(payload)

    def test_a_short_array_of_faces_does_not_raise_an_index_error(self) -> None:
        with pytest.raises(GridImportError):
            load_polyhedral(polyhedron_document(faces=[4], face_offsets=[1]))


class TestReadStoredGeometry:
    """The geometry that a document stores is used unless the reader is told not to."""

    def test_stored_volumes_are_used_by_default(self) -> None:
        grid = load_polyhedral(polyhedron_document(stored=True))
        assert grid is not None
        assert grid.cell_volumes[0] == pytest.approx(123.0)

    def test_volumes_come_from_the_faces_when_stored_geometry_is_not_used(self) -> None:
        grid = load_polyhedral(polyhedron_document(stored=True), use_stored_geometry=False)
        assert grid is not None
        assert grid.cell_volumes[0] == pytest.approx(1 / 6)
