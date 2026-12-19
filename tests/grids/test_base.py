"""Tests for `bores.grids.base.Grid`."""

import types
import typing
import warnings
from collections.abc import Callable
from types import SimpleNamespace

import attrs
import numpy as np
import pytest

from bores.errors import (
    CellNotFoundError,
    InvalidFaceConnectivityError,
    InvalidPointArrayError,
    ValidationError,
)
from bores.grids import Grid
from bores.grids.base import (
    RaggedRows,
    build_cell_face_csr,
    build_cell_neighbor_csr,
    compute_cell_bounding_boxes,
)
from bores.grids.factories.base import FaultRecord
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.corner_point import (
    make_corner_point_grid,
)
from bores.grids.factories.polyhedral import make_polyhedral_grid
from bores.grids.factories.voronoi import make_voronoi_grid
from bores.grids.io.grdecl import load_grdecl
from bores.grids.utils import classify_boundary_faces
from bores.types import (
    FloatArray,
    IntArray,
    Number,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
    UnitSystem,
)
from tests.factories import DATA_DIR

GRID_NAMES = ["cp", "dome", "pillar_36x48", "40X48X13_faults", "cartesian"]


@pytest.fixture(scope="module", params=GRID_NAMES)
def grid(request: pytest.FixtureRequest) -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(DATA_DIR / f"{request.param}.grdecl", unit_system=UnitSystem.FIELD)


def sample(grid: Grid, count: int, upper: int, seed: int = 0) -> IntArray[OneDimension]:
    return np.random.default_rng(seed).integers(0, upper, size=count)


def split_rows(
    ragged: RaggedRows,
) -> list[FloatArray[TwoDimensions]] | list[IntArray[OneDimension]]:
    return [
        ragged.values[a:b] for a, b in zip(ragged.offsets[:-1], ragged.offsets[1:], strict=False)
    ]


def reference_top_bottom(grid: Grid, cell_index: int) -> tuple[Number, Number, Number, Number]:
    """One cell at a time, straight from the definition."""
    faces = grid.cell_face_indices[
        grid.cell_face_offsets[cell_index] : grid.cell_face_offsets[cell_index + 1]
    ]
    candidates = [
        (grid.face_centroids[f, 2], grid.face_areas[f])
        for f in faces
        if abs(grid.face_unit_normals[f, 2]) >= np.cos(np.deg2rad(45.0))
    ]
    if len(candidates) < 2:
        return grid.cell_min_xyz[cell_index, 2], grid.cell_max_xyz[cell_index, 2], 1.0, 1.0
    depths = np.array([c[0] for c in candidates])
    areas = np.array([c[1] for c in candidates])
    top = depths <= 0.5 * (depths.min() + depths.max())
    bottom = ~top
    if not bottom.any():
        bottom = top
    return (
        np.average(depths[top], weights=areas[top]),
        np.average(depths[bottom], weights=areas[bottom]),
        areas[top].sum(),
        areas[bottom].sum(),
    )


def make_mock_grid() -> SimpleNamespace:
    # Cell 0 has a top and a bottom, cell 1 has two faces at one depth (zero thickness),
    # cell 2 has no faces, cell 3 has a tilted-enough top and bottom plus a side face
    face_cells = np.array([[0, -1], [0, 1], [0, -1], [1, -1], [1, -1], [3, -1], [3, -1], [3, -1]])
    normal_z = np.array([-1.0, 1.0, 0.0, -1.0, 1.0, 0.99, -0.99, 0.0])
    grid = types.SimpleNamespace(
        face_cell_indices=face_cells,
        face_unit_normals=np.stack([np.zeros(8), np.zeros(8), normal_z], axis=1),
        face_centroids=np.stack(
            [
                np.zeros(8),
                np.zeros(8),
                np.array([100.0, 110.0, 105.0, 200.0, 200.0, 300.0, 310.0, 305.0]),
            ],
            axis=1,
        ),
        face_areas=np.array([4.0, 5.0, 2.0, 3.0, 3.0, 1.0, 1.0, 9.0]),
        cell_face_indices=np.arange(8),
        cell_face_offsets=np.array([0, 3, 5, 5, 8]),
        cell_min_xyz=np.array([[0, 0, 95.0]] * 4),
        cell_max_xyz=np.array([[0, 0, 115.0]] * 4),
        n_cells=4,
    )
    return grid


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


def reference_csr(
    face_cell_indices: IntArray[TwoDimensions], n_cells: int
) -> tuple[
    IntArray[OneDimension], IntArray[OneDimension], IntArray[OneDimension], IntArray[OneDimension]
]:
    cells = face_cell_indices.reshape(-1).astype(np.int64)
    faces = np.repeat(np.arange(len(face_cell_indices), dtype=np.int64), 2)
    present = cells >= 0
    cells, faces = cells[present], faces[present]
    order = np.argsort(cells, kind="stable")
    face_offsets = np.concatenate([[0], np.cumsum(np.bincount(cells, minlength=n_cells))])

    interior = (face_cell_indices[:, 0] >= 0) & (face_cell_indices[:, 1] >= 0)
    owners = face_cell_indices[interior, 0].astype(np.int64)
    neighbours = face_cell_indices[interior, 1].astype(np.int64)
    keys = np.unique(
        np.concatenate([owners, neighbours]) * n_cells + np.concatenate([neighbours, owners])
    )
    neighbour_offsets = np.concatenate([
        [0],
        np.cumsum(np.bincount(keys // n_cells, minlength=n_cells)),
    ])
    return (
        faces[order].astype(np.int32),
        face_offsets.astype(np.int32),
        (keys % n_cells).astype(np.int32),
        neighbour_offsets.astype(np.int32),
    )


def assert_lengths_follow_vertices(grid: Grid) -> None:
    low, high = compute_cell_bounding_boxes(
        face_cell_indices=grid.face_cell_indices,
        face_vertex_indices=grid.face_vertex_indices,
        face_vertex_offsets=grid.face_vertex_offsets,
        vertex_coordinates=grid.vertex_coordinates,
        n_cells=grid.n_cells,
    )
    has_faces = np.isfinite(low).all(axis=1)
    assert np.allclose(grid.cell_min_xyz[has_faces], low[has_faces])
    assert np.allclose(grid.cell_max_xyz[has_faces], high[has_faces])
    assert np.allclose(grid.cell_length_x[has_faces], (high - low)[has_faces, 0])
    assert np.allclose(grid.cell_length_y[has_faces], (high - low)[has_faces, 1])
    assert np.allclose(grid.cell_length_z[has_faces], (high - low)[has_faces, 2])
    assert grid.bounding_box[1] == pytest.approx(high[has_faces, 0].max())


def corner_point(
    nx: int,
    ny: int,
    nz: int,
    actnum: IntArray[ThreeDimensions] | None = None,
    zcorn_edit: Callable[..., typing.Any] | None = None,
    **kwargs: FloatArray[OneDimension] | IntArray[TwoDimensions],
) -> Grid:
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [i * 10, j * 10, 0, i * 10, j * 10, 100]
    zcorn = np.zeros((nz * 2, ny * 2, nx * 2))
    for k in range(nz):
        zcorn[2 * k] = k * 10
        zcorn[2 * k + 1] = (k + 1) * 10
    if zcorn_edit is not None:
        zcorn = zcorn_edit(zcorn)
    return make_corner_point_grid(
        coord=coord, zcorn=zcorn, actnum=actnum, metadata={"dimensions": (nx, ny, nz)}, **kwargs
    )


class TestIndexConversion:
    def test_ijk_and_flat_round_trip_and_match_the_scalar_methods(self, grid: Grid) -> None:
        cells = sample(grid, 200, grid.n_cells)
        i, j, k = grid.ijk_indices(cells)
        expected = np.array([grid.ijk_index(int(c)) for c in cells])
        np.testing.assert_array_equal(np.column_stack([i, j, k]), expected)
        np.testing.assert_array_equal(grid.flat_indices(i, j, k), cells)
        np.testing.assert_array_equal(
            grid.flat_indices(i, j, k), [grid.flat_index(*map(int, ijk)) for ijk in expected]
        )

    def test_multidimensional_shapes_are_kept_and_inputs_broadcast(self, grid: Grid) -> None:
        cells = sample(grid, 24, grid.n_cells).reshape(2, 3, 4)
        i, j, k = grid.ijk_indices(cells)
        assert i.shape == j.shape == k.shape == (2, 3, 4)
        np.testing.assert_array_equal(grid.flat_indices(i, j, k), cells)
        # One k for a whole (i, j) plane
        plane_i, plane_j = np.meshgrid(np.arange(2), np.arange(3), indexing="ij")
        assert grid.flat_indices(plane_i, plane_j, 0).shape == (2, 3)

    @pytest.mark.parametrize("small", [np.int8, np.int16, np.uint8, np.uint16])
    def test_small_integer_inputs_do_not_overflow(
        self, grid: Grid, small: type[np.integer]
    ) -> None:
        dims = grid.dimensions
        largest = np.iinfo(small).max
        i = np.array([min(dims.nx - 1, largest)], dtype=small)
        j = np.array([min(dims.ny - 1, largest)], dtype=small)
        k = np.array([min(dims.nz - 1, largest)], dtype=small)
        expected = int(i[0]) + int(j[0]) * dims.nx + int(k[0]) * dims.nx * dims.ny
        assert int(grid.flat_indices(i, j, k)[0]) == expected

    def test_out_of_range_indices_are_rejected(self, grid: Grid) -> None:
        for bad in (-1, grid.n_cells):
            with pytest.raises(CellNotFoundError):
                grid.ijk_indices(np.array([0, bad]))
        with pytest.raises(CellNotFoundError):
            grid.flat_indices(grid.dimensions.nx, 0, 0)
        with pytest.raises(ValidationError):
            grid.ijk_indices(np.array([0.5]))

    def test_cell_centers_match_the_scalar_method(self, grid: Grid) -> None:
        cells = sample(grid, 50, grid.n_cells)
        i, j, k = grid.ijk_indices(cells)
        centers = grid.get_cell_centers_at(i, j, k)
        assert centers.shape == (50, 3)
        expected = np.array([
            grid.get_cell_center_at(int(a), int(b), int(c))
            for a, b, c in zip(i, j, k, strict=False)
        ])
        np.testing.assert_allclose(centers, expected)


class TestFlags:
    def test_cell_flags_match_the_scalar_methods(self, grid: Grid) -> None:
        cells = sample(grid, 200, grid.n_cells)
        np.testing.assert_array_equal(
            grid.are_cells_active(cells), [grid.is_cell_active(int(c)) for c in cells]
        )
        np.testing.assert_array_equal(
            grid.are_boundary_cells(cells), [grid.is_boundary_cell(int(c)) for c in cells]
        )

    def test_boundary_cells_agree_with_the_boundary_cell_listing(self, grid: Grid) -> None:
        every_cell = np.arange(grid.n_cells)
        np.testing.assert_array_equal(
            np.flatnonzero(grid.are_boundary_cells(every_cell)), grid.get_boundary_cell_indices()
        )

    def test_face_flags_match_the_scalar_methods(self, grid: Grid) -> None:
        faces = sample(grid, 300, grid.n_faces)
        np.testing.assert_array_equal(
            grid.get_face_types(faces), [int(grid.get_face_type(int(f))) for f in faces]
        )
        np.testing.assert_array_equal(
            grid.are_boundary_faces(faces), [grid.is_boundary_face(int(f)) for f in faces]
        )
        np.testing.assert_array_equal(
            grid.are_fault_faces(faces), [grid.is_fault_face(int(f)) for f in faces]
        )

    def test_flags_keep_the_shape_of_the_input(self, grid: Grid) -> None:
        faces = sample(grid, 12, grid.n_faces).reshape(3, 4)
        assert grid.are_boundary_faces(faces).shape == (3, 4)
        assert grid.are_boundary_cells(sample(grid, 12, grid.n_cells).reshape(3, 4)).shape == (
            3,
            4,
        )

    def test_out_of_range_is_rejected(self, grid: Grid) -> None:
        with pytest.raises(CellNotFoundError):
            grid.are_cells_active(np.array([-1]))
        with pytest.raises(CellNotFoundError):
            grid.are_boundary_cells(np.array([grid.n_cells]))
        with pytest.raises(IndexError):
            grid.get_face_types(np.array([grid.n_faces]))


class TestRaggedLookups:
    def test_cell_faces_and_neighbors_match_the_scalar_methods(self, grid: Grid) -> None:
        cells = sample(grid, 100, grid.n_cells)
        for bulk, scalar in (
            (grid.get_cells_face_indices, grid.get_cell_face_indices),
            (grid.get_cells_neighbor_indices, grid.get_cell_neighbor_indices),
        ):
            rows = split_rows(bulk(cells))
            assert len(rows) == len(cells)
            for row, cell in zip(rows, cells, strict=False):
                np.testing.assert_array_equal(row, scalar(int(cell)))

    def test_face_vertices_match_the_scalar_method(self, grid: Grid) -> None:
        faces = sample(grid, 100, grid.n_faces)
        ragged = grid.get_faces_vertex_coordinates(faces)
        assert ragged.values.ndim == 2 and ragged.values.shape[1] == 3
        for row, face in zip(split_rows(ragged), faces, strict=False):
            np.testing.assert_allclose(row, grid.get_face_vertex_coordinates(int(face)))

    def test_empty_requests(self, grid: Grid) -> None:
        empty = grid.get_cells_face_indices(np.array([], dtype=int))
        assert empty.offsets.tolist() == [0] and empty.values.size == 0

    def test_face_owner_and_neighbor_cells_keep_the_shape(self, grid: Grid) -> None:
        faces = sample(grid, 12, grid.n_faces).reshape(3, 4)
        result = grid.get_faces_cell_indices(faces)
        assert result.shape == (3, 4, 2)
        np.testing.assert_array_equal(result[1, 2], grid.get_face_cell_indices(int(faces[1, 2])))


class TestFaceNormals:
    def test_match_the_scalar_method_for_owners_and_neighbours(self, grid: Grid) -> None:
        faces = sample(grid, 300, grid.n_faces)
        owners = grid.face_cell_indices[faces]
        for side in (0, 1):
            keep = owners[:, side] >= 0
            f, c = faces[keep], owners[keep, side]
            normals = grid.get_face_normals_for_cells(f, c)
            expected = np.array([
                grid.get_face_normal_for_cell(int(a), int(b)) for a, b in zip(f, c, strict=False)
            ])
            np.testing.assert_allclose(normals, expected)

    def test_broadcasts_to_a_multidimensional_result(self, grid: Grid) -> None:
        face = int(np.flatnonzero(grid.face_cell_indices[:, 1] >= 0)[0])
        cells = grid.face_cell_indices[face]
        normals = grid.get_face_normals_for_cells(face, cells.reshape(1, 2))
        assert normals.shape == (1, 2, 3)
        np.testing.assert_allclose(normals[0, 0], -normals[0, 1])

    def test_rejects_unconnected_and_invalid_cells(self, grid: Grid) -> None:
        face = int(np.flatnonzero(grid.face_cell_indices[:, 1] >= 0)[0])
        unconnected = int(np.setdiff1d(np.arange(grid.n_cells), grid.face_cell_indices[face])[0])
        with pytest.raises(ValidationError, match="not connected"):
            grid.get_face_normals_for_cells(
                np.array([face, face]), np.array([grid.face_cell_indices[face, 0], unconnected])
            )
        with pytest.raises(ValidationError):
            grid.get_face_normals_for_cells(face, -1)
        with pytest.raises(IndexError):
            grid.get_face_normals_for_cells(grid.n_faces, 0)


class TestSpatialQueries:
    def test_nearest_cells_match_the_scalar_method(self, grid: Grid) -> None:
        rng = np.random.default_rng(1)
        low, high = grid.cell_centroids.min(axis=0), grid.cell_centroids.max(axis=0)
        points = rng.uniform(low, high, size=(150, 3))
        bulk = grid.find_nearest_cells(points)
        assert bulk.shape == (150,)
        np.testing.assert_array_equal(bulk, [grid.find_nearest_cell(*p) for p in points])
        i, j, k = grid.find_cells_at_positions(points)
        np.testing.assert_array_equal(
            np.column_stack([i, j, k]), [grid.find_cell_at_position(*p) for p in points]
        )

    def test_multidimensional_points(self, grid: Grid) -> None:
        points = grid.cell_centroids[:12].reshape(3, 4, 3)
        np.testing.assert_array_equal(grid.find_nearest_cells(points), np.arange(12).reshape(3, 4))

    def test_max_distance_is_enforced(self, grid: Grid) -> None:
        far = grid.cell_centroids.max(axis=0) + 1e6
        with pytest.raises(ValidationError, match="no cell center"):
            grid.find_nearest_cells(np.array([far, grid.cell_centroids[0]]), max_distance=1.0)
        with pytest.raises(ValidationError):
            grid.find_nearest_cells(np.array([1.0, 2.0]))

    def test_cells_in_radius_match_the_scalar_method(self, grid: Grid) -> None:
        points = grid.cell_centroids[:20]
        radius = float(np.linalg.norm(np.ptp(grid.cell_centroids, axis=0))) / 10
        ragged = grid.find_cells_in_radii(points, radius)
        for row, point in zip(split_rows(ragged), points, strict=False):
            np.testing.assert_array_equal(row, np.sort(grid.find_cells_in_radius(*point, radius)))
        # One radius per point
        varied = grid.find_cells_in_radii(points, np.linspace(0.0, radius, 20))
        assert len(varied.offsets) == 21
        assert (
            len(split_rows(varied)[0]) <= 1
        )  # radius 0 finds at most the cell centred on the point


class TestCellTopBottomFaces:
    """`Grid.get_cell_top_bottom_faces` reads depths and areas from a cell's own faces."""

    @pytest.mark.parametrize(
        "name", ["cp", "dome", "pillar_36x48", "40X48X13_faults", "cartesian"]
    )
    def test_matches_the_per_cell_definition_on_real_grids(self, name: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid = load_grdecl(DATA_DIR / f"{name}.grdecl", unit_system=UnitSystem.FIELD)
        cells = np.random.default_rng(0).permutation(grid.n_cells)[:300]  # arbitrary order
        result = grid.get_cell_top_bottom_faces(cell_indices=cells)
        expected = np.array([reference_top_bottom(grid, int(c)) for c in cells])
        np.testing.assert_allclose(np.column_stack(result), expected, rtol=1e-9)

    def test_defaults_to_every_cell(self) -> None:
        grid = load_grdecl(DATA_DIR / "cp.grdecl", unit_system=UnitSystem.FIELD)
        everything = grid.get_cell_top_bottom_faces()
        assert everything.top_depth.shape == (grid.n_cells,)
        assert np.all(everything.bottom_depth >= everything.top_depth - 1e-9)

    def test_degenerate_cells(self) -> None:
        grid = make_mock_grid()
        result = Grid.get_cell_top_bottom_faces(grid, cell_indices=np.array([1, 2]))
        # Zero thickness: the same depth and area at both ends instead of an error
        assert result.top_depth[0] == result.bottom_depth[0] == pytest.approx(200.0)
        assert result.top_area[0] == result.bottom_area[0] == pytest.approx(6.0)
        # No faces: bounding box range and unit areas
        assert (result.top_depth[1], result.bottom_depth[1]) == (95.0, 115.0)
        assert (result.top_area[1], result.bottom_area[1]) == (1.0, 1.0)

    def test_repeated_cells_and_order_are_kept(self) -> None:
        grid = make_mock_grid()
        result = Grid.get_cell_top_bottom_faces(grid, cell_indices=np.array([3, 0, 3]))
        assert result.top_depth[0] == pytest.approx(300.0) == pytest.approx(result.top_depth[2])
        assert result.top_depth[1] == pytest.approx(100.0)
        assert result.bottom_depth[1] == pytest.approx(110.0)

    def test_a_face_not_connected_to_its_cell_is_rejected(self) -> None:
        grid = make_mock_grid()
        grid.face_cell_indices = grid.face_cell_indices.copy()
        grid.face_cell_indices[0] = [9, -1]
        with pytest.raises(ValidationError):
            Grid.get_cell_top_bottom_faces(grid, cell_indices=np.array([0]))

    def test_an_out_of_range_cell_is_rejected_with_a_clear_error(self) -> None:
        grid = load_grdecl(DATA_DIR / "cp.grdecl", unit_system=UnitSystem.FIELD)
        for bad in (-1, grid.n_cells):
            with pytest.raises(CellNotFoundError):
                grid.get_cell_top_bottom_faces(cell_indices=np.array([bad]))


class TestInactiveCells:
    """Marking cells inactive on an existing grid."""

    def test_marking_cells_inactive_with_evolve_gives_the_same_result(self) -> None:
        full = voronoi_grid()
        statuses = np.ones(full.n_cells, dtype=np.int8)
        statuses[4] = 0
        via_evolve = attrs.evolve(full, cell_statuses=statuses)
        direct = voronoi_grid(statuses)
        assert via_evolve.n_faces == direct.n_faces
        assert np.array_equal(via_evolve.face_cell_indices, direct.face_cell_indices)
        assert_inactive_cells_are_isolated(via_evolve, np.array([4]))


class TestThicknessNextToInactiveCells:
    """A cell next to an inactive one keeps the thickness it would have with it active."""

    @pytest.mark.parametrize("inactive", [0, 1, 2], ids=["top", "middle", "bottom"])
    def test_active_cells_of_a_column_keep_their_own_thickness(self, inactive: int) -> None:
        full = make_cartesian_grid(nx=1, ny=1, nz=3, dx=10.0, dy=10.0, dz=5.0)
        statuses = np.ones(3, dtype=np.int8)
        statuses[inactive] = 0
        grid = attrs.evolve(full, cell_statuses=statuses)
        expected = np.where(statuses == 1, 5.0, 0.0)
        np.testing.assert_allclose(grid.cell_thickness, expected)

    def test_closed_cells_keep_the_thickness_the_two_face_sums_gave(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=2, nz=2, dx=10.0, dy=20.0, dz=[4.0, 6.0])
        projected = np.zeros(grid.n_cells)
        weights = grid.face_areas * np.abs(grid.face_unit_normals[:, 2])
        for column in (0, 1):
            cells = grid.face_cell_indices[:, column]
            present = cells >= 0
            projected += np.bincount(cells[present], weights=weights[present], minlength=12)
        np.testing.assert_allclose(grid.cell_thickness, grid.cell_volumes / (0.5 * projected))


class TestFacesNextToInactiveCells:
    """A face between an active and an inactive cell is a boundary face of the active cell."""

    @staticmethod
    def with_inactive(*, nx: int, ny: int, nz: int, inactive: list[int]) -> Grid:
        full = make_cartesian_grid(nx=nx, ny=ny, nz=nz, dx=10.0, dy=10.0, dz=5.0)
        statuses = np.ones(full.n_cells, dtype=np.int8)
        statuses[inactive] = 0
        return attrs.evolve(full, cell_statuses=statuses)

    @pytest.mark.parametrize("inactive", [0, 1], ids=["inactive-owner", "inactive-neighbour"])
    def test_the_shared_face_survives_as_a_boundary_face_of_the_active_cell(
        self, inactive: int
    ) -> None:
        grid = self.with_inactive(nx=1, ny=1, nz=2, inactive=[inactive])
        active = 1 - inactive
        shared = [
            face
            for face in grid.boundary_face_indices
            if grid.face_centroids[face, 2] == pytest.approx(5.0)
        ]
        assert len(shared) == 1
        face = shared[0]
        assert grid.face_cell_indices[face].tolist() == [active, -1]
        outward = grid.face_centroids[face] - grid.cell_centroids[active]
        assert grid.face_unit_normals[face] @ outward > 0.0

    def test_every_active_cell_stays_closed(self) -> None:
        grid = self.with_inactive(nx=3, ny=3, nz=3, inactive=[13])
        closure = np.zeros((grid.n_cells, 3))
        weighted = grid.face_areas[:, None] * grid.face_unit_normals
        for column, sign in ((0, 1.0), (1, -1.0)):
            cells = grid.face_cell_indices[:, column]
            present = cells >= 0
            np.add.at(closure, cells[present], sign * weighted[present])
        assert np.abs(closure[grid.cell_statuses == 1]).max() < 1e-9

    def test_the_faces_around_a_hole_are_classified_by_their_direction(self) -> None:
        grid = self.with_inactive(nx=3, ny=3, nz=3, inactive=[13])
        sides = classify_boundary_faces(grid)
        assert {side: len(faces) for side, faces in sides.items()} == dict.fromkeys(sides, 10)


class TestFaultFaces:
    """Removing faces renumbers named faults."""

    def test_removing_faces_renumbers_named_faults(self) -> None:
        base = make_cartesian_grid(
            nx=5,
            ny=1,
            nz=1,
            dx=10.0,
            dy=10.0,
            dz=5.0,
            fault_records=[FaultRecord("F", 4, 4, 1, 1, 1, 1, "X")],
        )
        statuses = np.ones(5, dtype=np.int8)
        statuses[0] = 0
        grid = attrs.evolve(base, cell_statuses=statuses)
        (face,) = grid.fault_face_indices["F"]
        assert sorted(int(c) for c in grid.face_cell_indices[face]) == [3, 4]


class TestConnectivityKernels:
    """The CSR builders and per-cell geometry kernels against NumPy references."""

    def test_csr_builders_match_the_numpy_reference_with_duplicate_and_boundary_faces(
        self,
    ) -> None:
        rng = np.random.default_rng(3)
        n_cells = 200
        pairs = rng.integers(0, n_cells, size=(1500, 2))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        pairs = np.concatenate([pairs, pairs[:300]])  # duplicate connections
        boundary = np.column_stack([rng.integers(0, n_cells, 100), np.full(100, -1)])
        face_cell_indices = np.concatenate([pairs, boundary]).astype(np.int32)
        rng.shuffle(face_cell_indices)

        expected = reference_csr(face_cell_indices, n_cells)
        face_indices, face_offsets = build_cell_face_csr(
            face_cell_indices=face_cell_indices, n_cells=n_cells
        )
        neighbour_indices, neighbour_offsets = build_cell_neighbor_csr(
            face_cell_indices=face_cell_indices, n_cells=n_cells
        )

        for result, reference in zip(
            (face_indices, face_offsets, neighbour_indices, neighbour_offsets),
            expected,
            strict=True,
        ):
            assert result.dtype == reference.dtype
            assert np.array_equal(result, reference)

    def test_csr_builders_handle_cells_without_faces(self) -> None:
        face_cell_indices = np.array([[0, 2]], dtype=np.int32)
        face_indices, face_offsets = build_cell_face_csr(
            face_cell_indices=face_cell_indices, n_cells=5
        )
        neighbour_indices, neighbour_offsets = build_cell_neighbor_csr(
            face_cell_indices=face_cell_indices, n_cells=5
        )
        assert face_offsets.tolist() == [0, 1, 1, 2, 2, 2]
        assert neighbour_indices.tolist() == [2, 0]
        assert neighbour_offsets.tolist() == [0, 1, 1, 2, 2, 2]
        assert face_indices.tolist() == [0, 0]

    def test_per_cell_geometry_kernels_match_the_face_scatter_kernels(self) -> None:
        from bores.grids.base import (
            compute_cell_bounding_boxes,
            compute_cell_bounding_boxes_by_cell,
            compute_cell_volumes_and_centroids,
            compute_cell_volumes_and_centroids_by_cell,
        )
        from bores.grids.factories.voronoi import make_voronoi_grid

        seeds = np.random.default_rng(2).random((60, 2)) * 500.0
        grid = make_voronoi_grid(seeds, z_top=100.0, layer_thickness=np.array([4.0, 6.0]))
        arguments = (
            grid.face_cell_indices,
            grid.face_vertex_indices,
            grid.face_vertex_offsets,
            grid.vertex_coordinates,
            grid.n_cells,
        )
        volumes, centroids = compute_cell_volumes_and_centroids(*arguments)
        by_cell_volumes, by_cell_centroids = compute_cell_volumes_and_centroids_by_cell(
            grid.cell_face_indices,
            grid.cell_face_offsets,
            grid.face_cell_indices,
            grid.face_vertex_indices,
            grid.face_vertex_offsets,
            grid.vertex_coordinates,
            grid.n_cells,
        )
        assert np.array_equal(volumes, by_cell_volumes)
        assert np.array_equal(centroids, by_cell_centroids)

        low, high = compute_cell_bounding_boxes(*arguments)
        by_cell_low, by_cell_high = compute_cell_bounding_boxes_by_cell(
            grid.cell_face_indices,
            grid.cell_face_offsets,
            grid.face_vertex_indices,
            grid.face_vertex_offsets,
            grid.vertex_coordinates,
            grid.n_cells,
        )
        assert np.array_equal(low, by_cell_low)
        assert np.array_equal(high, by_cell_high)


class TestGeometryPrecision:
    """Volumes stay accurate at large coordinate offsets."""

    def test_volume_precision_at_large_coordinate_offsets(self) -> None:
        ox, oy, oz = 4.5e5, 7.2e6, 2000.0
        rng = np.random.default_rng(5)
        seeds = rng.random((60, 3)) * np.array([1000, 800, 100]) + np.array([ox, oy, oz])
        grid = make_voronoi_grid(seeds, bounding_box=(ox, ox + 1000, oy, oy + 800, oz, oz + 100))
        assert grid.cell_volumes.sum() == pytest.approx(1000 * 800 * 100, rel=1e-12)


class TestCellBoundingBoxes:
    """Cell bounding boxes ignore connections across a layer gap."""

    def test_cell_bounding_boxes_ignore_the_connection_across_a_layer_gap(self) -> None:
        from bores.grids.factories.corner_point import make_corner_point_grid

        coord = np.zeros((2, 2, 6))
        for j in range(2):
            for i in range(2):
                coord[j, i] = [i * 10, j * 10, 0, i * 10, j * 10, 100]
        zcorn = np.zeros((4, 2, 2))
        zcorn[0], zcorn[1], zcorn[2], zcorn[3] = (
            0.0,
            10.0,
            14.0,
            24.0,
        )  # a 4-unit gap between layers
        grid = make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (1, 1, 2)})
        assert grid.cell_min_xyz[0, 2] == pytest.approx(0.0) and grid.cell_max_xyz[
            0, 2
        ] == pytest.approx(10.0)
        assert grid.cell_min_xyz[1, 2] == pytest.approx(14.0) and grid.cell_max_xyz[
            1, 2
        ] == pytest.approx(24.0)
        assert any(abs(grid.face_unit_normals[f][2]) > 0.9 for f in grid.interior_face_indices)


class TestConvert:
    """Converting a grid's units keeps every length-based array consistent."""

    def test_a_converted_cartesian_grid_has_the_converted_cell_sizes(self) -> None:
        metric = make_cartesian_grid(
            nx=4, ny=3, nz=2, dx=100.0, dy=50.0, dz=10.0, unit_system=UnitSystem.METRIC
        )
        field = metric.convert(UnitSystem.FIELD)
        assert np.allclose(field.cell_length_x, 100.0 / 0.3048)
        assert np.allclose(field.cell_length_y, 50.0 / 0.3048)
        assert np.allclose(field.cell_length_z, 10.0 / 0.3048)
        assert_lengths_follow_vertices(field)
        assert_lengths_follow_vertices(field.convert(UnitSystem.METRIC))

    @pytest.mark.parametrize("name", ["dome", "Johansen", "40X48X13_faults"])
    def test_a_loaded_corner_point_grid_is_consistent(self, name: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid = load_grdecl(DATA_DIR / f"{name}.grdecl", unit_system=UnitSystem.FIELD)
        assert_lengths_follow_vertices(grid)


class TestGridGeometry:
    """Inactive cells, NNCs, centroids and unit conversion on a `Grid`."""

    def test_inactive_cells_keep_their_flat_index(self) -> None:
        actnum = np.ones((2, 2, 3), dtype=np.int32)
        actnum[0, 0, 0] = 0
        grid = corner_point(3, 2, 2, actnum)
        assert grid.n_cells == 12
        assert grid.cell_statuses[0] == 0 and grid.cell_volumes[0] == pytest.approx(0.0)
        assert len(grid.get_cell_face_indices(0)) == 0
        for i, j, k in [(1, 0, 0), (2, 1, 1), (0, 1, 0)]:
            flat = grid.flat_index(i, j, k)
            assert flat == i + j * 3 + k * 6
            assert np.allclose(grid.cell_centroids[flat], [i * 10 + 5, j * 10 + 5, k * 10 + 5])
        assert grid.cell_volumes.sum() == pytest.approx(11 * 1000.0)

    def test_user_nnc_on_inactive_cell_is_dropped(self) -> None:
        actnum = np.ones((2, 2, 3), dtype=np.int32)
        actnum[0, 0, 0] = 0
        grid = corner_point(
            3,
            2,
            2,
            actnum,
            nnc_cell_indices=np.array([[0, 11], [1, 11]]),
            nnc_transmissibilities=np.array([1.0, 2.0]),
        )
        assert grid.nnc_cell_indices.tolist() == [[1, 11]]

    def test_face_centroid_is_area_weighted(self) -> None:
        # Trapezoid in the z=0 plane with parallel sides 4 and 1 (height 3); the area-weighted
        # centroid sits at y = 3 * (4 + 2 * 1) / (3 * (4 + 1)) = 1.2, not at the vertex mean 1.5.
        points = np.array(
            [
                [0, 0, 0],
                [4, 0, 0],
                [3, 3, 0],
                [2, 3, 0],
                [0, 0, 1],
                [4, 0, 1],
                [3, 3, 1],
                [2, 3, 1],
            ],
            float,
        )
        grid = make_polyhedral_grid(
            vertex_coordinates=points,
            cell_blocks=[{"cell_type": "hexahedron", "connectivity": [list(range(8))]}],
        )
        bottom = next(
            f for f in grid.get_cell_face_indices(0) if np.allclose(grid.face_centroids[f][2], 0.0)
        )
        assert grid.face_centroids[bottom][1] == pytest.approx(1.2)
        assert grid.face_areas[bottom] == pytest.approx(7.5)

    def test_cell_thickness_is_vertical_not_bounding_box_height(self) -> None:
        def dip(zcorn: FloatArray[ThreeDimensions]) -> FloatArray[ThreeDimensions]:
            zcorn = zcorn.copy()
            zcorn += (np.arange(zcorn.shape[2]) * 4.0)[None, None, :]  # dips 4 per half-cell in x
            return zcorn

        grid = corner_point(3, 2, 2, zcorn_edit=dip)
        assert np.allclose(grid.cell_thickness, 10.0)
        assert (grid.cell_length_z > 10.0).all()

    @pytest.mark.parametrize(
        "target, eclipse_darcy_constant",
        [(UnitSystem.METRIC, 0.00852702), (UnitSystem.LAB, 3.6)],
    )
    def test_convert_scales_explicit_nnc_flow_transmissibility(
        self, target: UnitSystem, eclipse_darcy_constant: Number
    ) -> None:
        from bores.units import get_conversion_factors

        grid = make_cartesian_grid(
            nx=4,
            ny=3,
            nz=2,
            dx=10.0,
            dy=10.0,
            dz=1.0,
            nnc_cell_indices=np.array([[0, 23], [1, 22]]),
            nnc_transmissibilities=np.array([5.0, 7.0]),
        )
        converted = grid.convert(target)
        factors = get_conversion_factors(UnitSystem.FIELD, target)
        # A deck value d in FIELD is d rb-based; internally it is d * 5.614583 (ft3-based). The
        # equivalent deck value in the target system follows from T_eclipse = constant * perm * length.
        from bores.constants import c

        deck_value = 5.0 / c.BARRELS_TO_CUBIC_FEET
        expected = (
            deck_value
            * (eclipse_darcy_constant / 0.00112712)
            * factors["permeability"]
            * factors["length"]
        )
        assert converted.nnc_transmissibilities[0] == pytest.approx(expected, rel=1e-4)
        assert converted.nnc_transmissibilities[1] == pytest.approx(expected * 7.0 / 5.0, rel=1e-4)


class TestValidation:
    """`Grid.validate` rejects inconsistent inputs."""

    def test_validation_rejects_inconsistent_inputs(self) -> None:
        good = make_cartesian_grid(nx=3, ny=2, nz=2, dx=1.0, dy=1.0, dz=1.0)
        import attrs

        with pytest.raises(ValidationError):
            attrs.evolve(good, positive_x_transmissibility_multipliers=np.ones(5))
        with pytest.raises(ValidationError):
            attrs.evolve(good, positive_x_transmissibility_multipliers=-np.ones(12))
        with pytest.raises(ValidationError):
            attrs.evolve(good, cell_statuses=np.full(12, 7, dtype=np.int8))
        with pytest.raises(InvalidFaceConnectivityError):
            attrs.evolve(good, nnc_cell_indices=np.array([[0, 99]]))
        with pytest.raises(InvalidFaceConnectivityError):
            attrs.evolve(good, nnc_cell_indices=np.array([[2, 2]]))
        with pytest.raises(ValidationError):
            attrs.evolve(good, dimensions=(5, 5, 5))
        with pytest.raises(InvalidPointArrayError):
            bad = good.vertex_coordinates.copy()
            bad[0, 0] = np.nan
            attrs.evolve(good, vertex_coordinates=bad)
