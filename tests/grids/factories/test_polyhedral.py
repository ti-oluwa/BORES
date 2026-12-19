"""Tests for `bores.grids.factories.polyhedral`."""

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.base import ELEMENTS_FACES, build_csr_face_arrays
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


def build_with_per_cell_face_lists(
    points: np.ndarray, blocks: list[dict[str, object]]
) -> tuple[np.ndarray, ...]:
    """The face arrays built one cell at a time, as `make_polyhedral_grid` once did."""
    per_cell_faces = [
        [
            [int(cell[vertex]) for vertex in face]
            for face in ELEMENTS_FACES[str(block["cell_type"])]
        ]
        for block in blocks
        for cell in np.asarray(block["connectivity"])
    ]
    return build_csr_face_arrays(points, per_cell_faces)


HEXAHEDRA = [[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]]
POINTS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], dtype=float)
MIXED_POINTS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [0.5, 0.5, 2],
    ],
    dtype=float,
)


class TestFaceEntriesMatchPerCellFaceLists:
    """The vectorised face entries number and order faces as per-cell lists do."""

    @pytest.mark.parametrize(
        ("points", "blocks"),
        [
            (POINTS, [{"cell_type": "hexahedron", "connectivity": HEXAHEDRA}]),
            (
                POINTS,
                [
                    {"cell_type": "hexahedron", "connectivity": HEXAHEDRA[:1]},
                    {"cell_type": "hexahedron", "connectivity": HEXAHEDRA[1:]},
                ],
            ),
            (
                MIXED_POINTS,
                [
                    {"cell_type": "tetra", "connectivity": [[0, 1, 2, 3]]},
                    {"cell_type": "wedge", "connectivity": [[1, 4, 2, 5, 7, 6]]},
                ],
            ),
        ],
        ids=["one-hexahedron-block", "two-hexahedron-blocks", "tetra-and-wedge"],
    )
    def test_every_face_array_is_the_same(
        self, points: np.ndarray, blocks: list[dict[str, object]]
    ) -> None:
        grid = make_polyhedral_grid(vertex_coordinates=points, cell_blocks=blocks)
        _, vertices, offsets, cells = build_with_per_cell_face_lists(points, blocks)
        np.testing.assert_array_equal(grid.face_vertex_indices, vertices)
        np.testing.assert_array_equal(grid.face_vertex_offsets, offsets)
        np.testing.assert_array_equal(grid.face_cell_indices, cells)
