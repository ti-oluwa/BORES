"""Tests for `bores.grids.utils`."""

import logging
import re
import warnings

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.cartesian import (
    make_cartesian_grid,
)
from bores.grids.io.grdecl import load_grdecl
from bores.grids.utils import (
    FACE_DIRECTION_AXIS_SIGN,
    make_pyvista_mesh,
    resolve_boundary_faces_for_box,
)
from bores.types import IntArray, OneDimension, UnitSystem
from tests.factories import DATA_DIR


def reference(
    grid: Grid,
    *,
    i1: int,
    i2: int,
    j1: int,
    j2: int,
    k1: int,
    k2: int,
    face_direction: str,
) -> tuple[IntArray[OneDimension], dict[str, list[tuple[int, int, int]]]]:
    """Resolves the box one cell at a time, using the scalar grid methods, and lists the skipped
    cells by reason."""
    axis, sign = FACE_DIRECTION_AXIS_SIGN[face_direction]
    nx, ny, nz = grid.dimensions
    position_of_face = {int(face): n for n, face in enumerate(grid.boundary_face_indices)}
    positions: set[int] = set()
    skipped: dict[str, list[tuple[int, int, int]]] = {
        "outside": [],
        "inactive": [],
        "no face": [],
        "neighbour": [],
    }
    for k in range(k1, k2 + 1):
        for j in range(j1, j2 + 1):
            for i in range(i1, i2 + 1):
                if not (1 <= i <= nx and 1 <= j <= ny and 1 <= k <= nz):
                    skipped["outside"].append((i, j, k))
                    continue
                cell = int(grid.flat_index(i - 1, j - 1, k - 1))
                if not grid.is_cell_active(cell):
                    skipped["inactive"].append((i, j, k))
                    continue
                matched = None
                for face in grid.get_cell_face_indices(cell):
                    normal = grid.get_face_normal_for_cell(int(face), cell)
                    dominant = int(np.argmax(np.abs(normal)))
                    if dominant == axis and np.sign(normal[dominant]) == sign:
                        matched = int(face)
                        break
                if matched is None:
                    skipped["no face"].append((i, j, k))
                elif matched not in position_of_face:
                    skipped["neighbour"].append((i, j, k))
                else:
                    positions.add(position_of_face[matched])
    return np.asarray(sorted(positions), dtype=np.int32), skipped


def count_in(message: str, pattern: str) -> int:
    """The count a message gives right before `pattern`, or 0 when it does not mention it."""
    found = re.search(rf"(\d+) (?:of \d+ cells )?(?:are |have |were )?{pattern}", message)
    return int(found.group(1)) if found else 0


def boxes(nx: int, ny: int, nz: int) -> list[tuple[int, ...]]:
    return [
        (1, nx, 1, ny, 1, nz),
        (1, 1, 1, ny, 1, nz),
        (nx, nx, 1, ny, 1, nz),
        (1, nx, 1, 1, 1, nz),
        (1, nx, ny, ny, 1, nz),
        (1, nx, 1, ny, 1, 1),
        (1, nx, 1, ny, nz, nz),
        (0, nx + 2, 0, ny + 2, 0, nz + 2),
        (3, 2, 1, 1, 1, 1),
        (2, max(2, nx - 1), 2, max(2, ny - 1), 1, nz),
    ]


GRIDS = {
    "cartesian": lambda: make_cartesian_grid(nx=7, ny=5, nz=4, dx=10.0, dy=10.0, dz=5.0),
    "inactive cells": lambda: load_grdecl(
        DATA_DIR / "cartesian.grdecl", unit_system=UnitSystem.FIELD
    ),
    "corner point": lambda: load_grdecl(DATA_DIR / "cp.grdecl", unit_system=UnitSystem.FIELD),
    "faulted": lambda: load_grdecl(
        DATA_DIR / "Simple10x10x3_FlatCross_Fault.grdecl", unit_system=UnitSystem.FIELD
    ),
}

VTK_HEXAHEDRON = 12

VTK_POLYHEDRON = 42


@pytest.fixture(scope="module")
def cartesian_grid() -> Grid:
    return make_cartesian_grid(nx=6, ny=5, nz=4, dx=10.0, dy=12.0, dz=3.0)


@pytest.fixture(scope="module")
def corner_point_grid() -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(DATA_DIR / "40X48X13_faults.grdecl", unit_system=UnitSystem.FIELD)


class TestResolveBoundaryFacesForBox:
    """`resolve_boundary_faces_for_box` against a plain one-cell-at-a-time reference."""

    @pytest.mark.parametrize("name", sorted(GRIDS))
    def test_matches_the_one_cell_at_a_time_reference(
        self, name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        grid = GRIDS[name]()
        for direction in FACE_DIRECTION_AXIS_SIGN:
            for i1, i2, j1, j2, k1, k2 in boxes(*grid.dimensions):
                box = {
                    "i1": i1, "i2": i2, "j1": j1, "j2": j2, "k1": k1, "k2": k2,
                    "face_direction": direction,
                }  # fmt: skip
                expected, skipped = reference(grid, **box)
                caplog.clear()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with caplog.at_level(logging.INFO, logger="bores.grids.utils"):
                        found = resolve_boundary_faces_for_box(grid, label="REC", **box)
                assert np.array_equal(found, expected), (name, box)
                assert found.dtype == expected.dtype

                # Deck mistakes: one warning per reason, naming the count.
                messages = [str(item.message) for item in caught]
                assert len(messages) == bool(skipped["outside"]) + bool(skipped["no face"])
                assert sum(count_in(m, "outside grid bounds") for m in messages) == len(
                    skipped["outside"]
                )
                assert sum(count_in(m, "no ") for m in messages if "face and" in m) in (
                    0,
                    len(skipped["no face"]),
                )
                for message in messages:
                    assert all(item.filename == __file__ for item in caught), message

                # What the keyword specifies: at most one log record, with the counts.
                records = [r.getMessage() for r in caplog.records if r.name == "bores.grids.utils"]
                quiet = not skipped["neighbour"] and not skipped["inactive"]
                assert len(records) == (0 if quiet else 1), (name, box)
                if records:
                    assert count_in(records[0], "have an active neighbour") == len(
                        skipped["neighbour"]
                    )
                    assert count_in(records[0], "are inactive") == len(skipped["inactive"])


class TestFaceNextToAnInactiveCell:
    """A face between an active and an inactive cell is a boundary face a record can connect."""

    @staticmethod
    def make_grid() -> Grid:
        import attrs

        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        statuses = np.array([1, 0, 1], dtype=np.int8)
        return attrs.evolve(grid, cell_statuses=statuses)

    def test_the_active_cells_face_towards_the_inactive_one_is_connected(self) -> None:
        grid = self.make_grid()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            positions = resolve_boundary_faces_for_box(
                grid, i1=1, i2=1, j1=1, j2=1, k1=1, k2=1, face_direction="I+"
            )
        assert len(positions) == 1
        face = grid.boundary_face_indices[positions[0]]
        assert grid.face_cell_indices[face].max() == 0

    def test_a_face_towards_an_active_neighbour_is_logged_not_warned(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with caplog.at_level(logging.INFO, logger="bores.grids.utils"):
                positions = resolve_boundary_faces_for_box(
                    grid, i1=1, i2=1, j1=1, j2=1, k1=1, k2=1, face_direction="I+"
                )
        assert len(positions) == 0
        assert "active neighbour" in caplog.text


class TestMakePyvistaGrid:
    """`make_pyvista_mesh` converts a grid to PyVista polyhedra or hexahedra."""

    def test_default_cells_are_all_polyhedra(self, cartesian_grid: Grid) -> None:
        mesh = make_pyvista_mesh(cartesian_grid)
        assert mesh.n_cells == cartesian_grid.n_cells
        assert (mesh.celltypes == VTK_POLYHEDRON).all()

    def test_hexahedra_keep_cell_count_data_and_volumes_on_flat_cells(
        self, cartesian_grid: Grid
    ) -> None:
        data = {"index": np.arange(cartesian_grid.n_cells, dtype=float)}
        polyhedra = make_pyvista_mesh(cartesian_grid, cell_data=data)
        hexahedra = make_pyvista_mesh(cartesian_grid, cell_data=data, use_hexahedra=True)
        assert (hexahedra.celltypes == VTK_HEXAHEDRON).all()
        assert np.array_equal(hexahedra.cell_data["index"], polyhedra.cell_data["index"])
        volumes = hexahedra.compute_cell_sizes(length=False, area=False)["Volume"]
        assert np.allclose(
            volumes, polyhedra.compute_cell_sizes(length=False, area=False)["Volume"]
        )
        assert (volumes > 0).all()

    def test_hexahedron_corners_follow_the_cell_faces(self, corner_point_grid: Grid) -> None:
        from bores.grids.utils import compute_hexahedron_corners

        grid = corner_point_grid
        points = grid.vertex_coordinates.copy()
        points[:, 2] *= -1
        quads = [
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]
        found = 0
        for cell in range(grid.n_cells):
            is_hexahedron, *corners = compute_hexahedron_corners(
                cell,
                grid.cell_face_offsets,
                grid.cell_face_indices,
                grid.face_vertex_offsets,
                grid.face_vertex_indices,
                points,
            )
            if not is_hexahedron:
                continue
            found += 1
            expected = {frozenset(corners[i] for i in quad) for quad in quads}
            faces = grid.cell_face_indices[
                grid.cell_face_offsets[cell] : grid.cell_face_offsets[cell + 1]
            ]
            actual = {
                frozenset(
                    grid.face_vertex_indices[
                        grid.face_vertex_offsets[face] : grid.face_vertex_offsets[face + 1]
                    ].tolist()
                )
                for face in faces
            }
            assert expected == actual
        assert found > 0

    def test_hexahedra_on_corner_point_grid_are_positive_and_keep_data(
        self, corner_point_grid: Grid
    ) -> None:
        data = {"index": np.arange(corner_point_grid.n_cells, dtype=float)}
        plain = make_pyvista_mesh(corner_point_grid, cell_data=data)
        hexahedra = make_pyvista_mesh(corner_point_grid, cell_data=data, use_hexahedra=True)
        assert hexahedra.n_cells == plain.n_cells
        assert (hexahedra.celltypes == VTK_HEXAHEDRON).any()
        assert np.array_equal(hexahedra.cell_data["index"], plain.cell_data["index"])
        volumes = hexahedra.compute_cell_sizes(length=False, area=False)["Volume"]
        assert (volumes[hexahedra.celltypes == VTK_HEXAHEDRON] > 0).all()

    def test_hollow_keeps_exactly_the_shell_of_a_box(self, cartesian_grid: Grid) -> None:
        data = {"index": np.arange(cartesian_grid.n_cells, dtype=float)}
        shell = make_pyvista_mesh(cartesian_grid, cell_data=data, hollow=True)
        nx, ny, nz = cartesian_grid.dimensions
        assert shell.n_cells == nx * ny * nz - (nx - 2) * (ny - 2) * (nz - 2)
        index = np.arange(cartesian_grid.n_cells).reshape(nz, ny, nx)
        interior = index[1:-1, 1:-1, 1:-1].ravel()
        assert not np.isin(shell.cell_data["index"], interior).any()

    def test_hollow_with_hexahedra_matches_either_option_alone(self, cartesian_grid: Grid) -> None:
        both = make_pyvista_mesh(cartesian_grid, hollow=True, use_hexahedra=True)
        shell = make_pyvista_mesh(cartesian_grid, hollow=True)
        assert both.n_cells == shell.n_cells
        assert (both.celltypes == VTK_HEXAHEDRON).all()

    def test_wrong_cell_data_length_raises(self, cartesian_grid: Grid) -> None:
        with pytest.raises(ValueError):
            make_pyvista_mesh(cartesian_grid, cell_data={"bad": np.zeros(3)})
