"""Tests for `bores.grids.factories.corner_point`."""

import itertools
import warnings

import numpy as np
import pytest

from bores.datastructures import MapAxes
from bores.errors import InvalidGridError, ValidationError
from bores.grids.base import Grid
from bores.grids.factories import corner_point as corner_point_module
from bores.grids.factories.base import FaultRecord
from bores.grids.factories.corner_point import (
    FACE_CORNER_TABLE,
    LATERAL_FACE_CORNERS,
    MINIMUM_RELATIVE_OVERLAP_AREA,
    VTK_TO_CORNER_ORDER,
    InvertedCellPolicy,
    clip_convex_polygon,
    compute_cell_corner_coordinates,
    compute_corner_bounds,
    compute_corner_centers,
    compute_hex_volumes_and_centroids,
    compute_polygon_signed_area,
    connect_unmatched_faces_kernel,
    find_distinct_points,
    make_corner_point_grid,
    merge_coincident_points,
    mix_hash,
    new_hash_seed,
    polygon_to_pillar_points,
    register_cell_faces,
    resolve_fault_face_indices,
    subtract_convex_polygon,
)
from bores.types import (
    FloatArray,
    IntArray,
    Number,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
    UnitSystem,
)


def faulted_pillar_grid(
    nx: int = 3, ny: int = 2, nz: int = 3, fault_throw: Number = 0.5
) -> tuple[FloatArray[ThreeDimensions], FloatArray[ThreeDimensions]]:
    """Vertical-pillar grid whose columns with `i >= 1` are shifted down by `fault_throw`."""
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [float(i), float(j), -10.0, float(i), float(j), 10.0]
    zcorn = np.zeros((2 * nz, 2 * ny, 2 * nx))
    for k in range(nz):
        zcorn[2 * k] = float(k)
        zcorn[2 * k + 1] = float(k + 1)
    zcorn[:, :, 2:] += fault_throw
    return coord, zcorn


def merged_corners(
    coord: FloatArray[ThreeDimensions], zcorn: FloatArray[ThreeDimensions]
) -> tuple[
    FloatArray[ThreeDimensions],
    FloatArray[TwoDimensions],
    IntArray[TwoDimensions],
    tuple[int, int, int],
]:
    nz, ny, nx = zcorn.shape[0] // 2, zcorn.shape[1] // 2, zcorn.shape[2] // 2
    cells = np.argwhere(np.ones((nz, ny, nx), dtype=bool)).astype(np.int32)
    corners = compute_cell_corner_coordinates(cells=cells, coord=coord, zcorn=zcorn)
    flat = corners.reshape(-1, 3)
    _, first, inverse = np.unique(
        np.round(flat / 1e-8).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    return corners, flat[first], inverse.reshape(-1, 8), (nx, ny, nz)


def _fault_resolution_setup(
    actnum: IntArray[ThreeDimensions],
) -> tuple[tuple[int, int, int], IntArray[TwoDimensions]]:
    nz, ny, nx = actnum.shape
    pairs = [
        (i + j * nx + k * nx * ny, (i + 1) + j * nx + k * nx * ny)
        for k in range(nz)
        for j in range(ny)
        for i in range(nx - 1)
    ]
    return (nx, ny, nz), np.asarray(pairs, dtype=np.int32)


def _resolve_recording_warnings(
    records: list[FaultRecord],
    actnum: IntArray[ThreeDimensions],
    face_cell_indices: IntArray[TwoDimensions],
    dimensions: tuple[int, int, int],
) -> tuple[dict, list] | tuple[dict[str, IntArray[OneDimension]], list]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = resolve_fault_face_indices(
            fault_records=records,
            dimensions=dimensions,
            actnum=actnum,
            face_cell_indices=face_cell_indices,
        )
    return resolved, [str(w.message) for w in caught]


def build_grid(
    top: FloatArray[ThreeDimensions],
    thickness: FloatArray[ThreeDimensions],
    widths_x: FloatArray[OneDimension] | list[Number],
    widths_y: FloatArray[OneDimension] | list[Number],
    **kwargs: IntArray[ThreeDimensions] | dict[str, Number] | list[FaultRecord],
) -> Grid:
    nz, ny, nx = top.shape
    x_edges = np.r_[0.0, np.cumsum(widths_x)]
    y_edges = np.r_[0.0, np.cumsum(widths_y)]
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [x_edges[i], y_edges[j], -100, x_edges[i], y_edges[j], 200]
    zcorn = np.zeros((2 * nz, 2 * ny, 2 * nx))
    for k in range(nz):
        for dj in (0, 1):
            for di in (0, 1):
                zcorn[2 * k, dj::2, di::2] = top[k]
                zcorn[2 * k + 1, dj::2, di::2] = top[k] + thickness[k]
    return make_corner_point_grid(
        coord=coord, zcorn=zcorn, metadata={"dimensions": (nx, ny, nz)}, **kwargs
    )


def tangent_corner_point_arrays(
    n_layers: int,
) -> tuple[FloatArray[ThreeDimensions], FloatArray[ThreeDimensions], IntArray[ThreeDimensions]]:
    """
    Two columns of one row: a single active cell on the left, and `n_layers` thick cells on the
    right whose tops are tangents of one curve, so that the part of the left cell's side that
    no neighbour covers gains an edge for each layer.
    """
    coord = np.zeros((2, 3, 6))
    for j in range(2):
        for i in range(3):
            coord[j, i] = [i * 100.0, j * 100.0, 0.0, i * 100.0, j * 100.0, 100.0]

    zcorn = np.zeros((2 * n_layers, 2, 4))
    zcorn[0, :, :2] = 0.0
    zcorn[1, :, :2] = 100.0
    zcorn[2:, :, :2] = 1000.0
    for k in range(n_layers):
        s = (k + 0.5) / n_layers
        height = 80.0 - 60.0 * (s - 0.5) ** 2
        slope = -120.0 * (s - 0.5)
        zcorn[2 * k, 0, 2:] = height - slope * s
        zcorn[2 * k, 1, 2:] = height + slope * (1.0 - s)
        zcorn[2 * k + 1, :, 2:] = 200.0

    actnum = np.ones((n_layers, 1, 2), dtype=np.int32)
    actnum[1:, :, 0] = 0
    return coord, zcorn, actnum


def lateral_connection_areas(grid: Grid) -> dict[tuple[int, int], Number]:
    areas = {}
    for face in range(grid.n_faces):
        owner, neighbour = (int(c) for c in grid.face_cell_indices[face])
        if owner < 0 or neighbour < 0:
            continue
        normal = grid.face_unit_normals[face]
        if max(abs(normal[0]), abs(normal[1])) > 0.9:
            key = tuple(sorted((owner, neighbour)))
            areas[key] = areas.get(key, 0.0) + float(grid.face_areas[face])
    return areas


def incident_area(grid: Grid, cell: int, axis: int) -> Number:
    total = 0.0
    for face in range(grid.n_faces):
        owner, neighbour = (int(c) for c in grid.face_cell_indices[face])
        if cell in (owner, neighbour) and abs(grid.face_unit_normals[face][axis]) > 0.9:
            total += float(grid.face_areas[face])
    return total


def vertical_pairs(grid: Grid) -> dict[tuple[int, int], Number]:
    pairs = {}
    for face in range(grid.n_faces):
        owner, neighbour = (int(c) for c in grid.face_cell_indices[face])
        if owner >= 0 and neighbour >= 0 and abs(grid.face_unit_normals[face][2]) > 0.9:
            pairs[tuple(sorted((owner, neighbour)))] = float(grid.face_areas[face])
    return pairs


def build_arrays(
    nx: int = 4, ny: int = 2, nz: int = 2, fault_offset: Number = 0.0
) -> tuple[FloatArray[ThreeDimensions], FloatArray[ThreeDimensions]]:
    x_edges = np.arange(nx + 1) * 100.0
    y_edges = np.arange(ny + 1) * 80.0
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [x_edges[i], y_edges[j], 0.0, x_edges[i], y_edges[j], 500.0]
    zcorn = np.zeros((2 * nz, 2 * ny, 2 * nx))
    for k in range(nz):
        zcorn[2 * k] = 1000.0 + 20.0 * k
        zcorn[2 * k + 1] = 1020.0 + 20.0 * k
    if fault_offset:
        zcorn[:, :, nx:] += fault_offset
    return coord, zcorn


def make_axes(angle_degrees: Number, y_points_south: bool) -> MapAxes:
    """Map axes whose X axis is rotated by `angle_degrees` from east."""
    origin = np.array([1000.0, 5000.0])
    angle = np.radians(angle_degrees)
    x_direction = np.array([np.cos(angle), np.sin(angle)])
    y_direction = np.array([x_direction[1], -x_direction[0]])
    if not y_points_south:
        y_direction = -y_direction
    return MapAxes(
        origin=origin,
        map_x_axis_point=origin + 100.0 * x_direction,
        map_y_axis_point=origin + 100.0 * y_direction,
        unit_system=UnitSystem.METRIC,
    )


def inward_face_count(grid: Grid) -> int:
    owner = grid.face_cell_indices[:, 0]
    has_owner = owner >= 0
    outward = np.einsum(
        "ij,ij->i",
        grid.face_unit_normals[has_owner],
        grid.face_centroids[has_owner] - grid.cell_centroids[owner[has_owner]],
    )
    return int((outward < 0.0).sum())


def build_grid_with_inverted_cell() -> None:
    coord, zcorn = build_arrays(nx=3, ny=1, nz=1)
    # Lift the bottom of the middle cell above its own top.
    zcorn[1, :, 2:4] = zcorn[0, :, 2:4] - 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_corner_point_grid(coord=coord, zcorn=zcorn, unit_system=UnitSystem.METRIC)


BOX = np.array(
    [
        [0, 0, 0],
        [10, 0, 0],
        [10, 10, 0],
        [0, 10, 0],
        [0, 0, 10],
        [10, 0, 10],
        [10, 10, 10],
        [0, 10, 10],
    ],
    dtype=float,
)

NODE_SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)


def reference_volume_and_centroid(
    corners: FloatArray[TwoDimensions],
) -> tuple[Number, FloatArray[OneDimension]]:
    """Exact trilinear volume and centroid by 2x2x2 Gauss quadrature, written independently."""
    points = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    volume, weighted = 0.0, np.zeros(3)
    for a, b, g in itertools.product(points, repeat=3):
        derivatives = np.array([
            [
                sx * (1 + sy * b) * (1 + sz * g) / 8,
                sy * (1 + sx * a) * (1 + sz * g) / 8,
                sz * (1 + sx * a) * (1 + sy * b) / 8,
            ]
            for sx, sy, sz in NODE_SIGNS
        ])
        shape = np.array([
            (1 + sx * a) * (1 + sy * b) * (1 + sz * g) / 8 for sx, sy, sz in NODE_SIGNS
        ])
        determinant = np.linalg.det(derivatives.T @ corners)
        volume += determinant
        weighted += determinant * (shape @ corners)
    return volume, weighted / volume


def skewed_corner_point_grid() -> Grid:
    nx, ny, nz = 3, 3, 2
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [i * 10, j * 10, 0, i * 10, j * 10, 100]
    zcorn = np.zeros((2 * nz, 2 * ny, 2 * nx))
    for k in range(nz):
        zcorn[2 * k] = k * 10
        zcorn[2 * k + 1] = (k + 1) * 10
    pillar_x = (np.arange(2 * nx) + 1) // 2
    pillar_y = (np.arange(2 * ny) + 1) // 2
    zcorn += 4.0 * pillar_x[None, None, :] + 2.5 * pillar_y[None, :, None]
    from bores.grids.factories.corner_point import make_corner_point_grid

    return make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (nx, ny, nz)})


class TestFaceRegistry:
    """Face matching and fault resolution in the corner-point factory."""

    def test_registry_matches_shared_faces_of_a_regular_grid(self) -> None:
        coord, zcorn = faulted_pillar_grid(fault_throw=0.0)
        _corners, vertices, corner_global, (nx, ny, nz) = merged_corners(coord, zcorn)
        n_cells = nx * ny * nz

        n_faces, _, owners, neighbours, _, degenerate, _, pinched, ignored = register_cell_faces(
            corner_global=corner_global,
            active_cells=np.arange(n_cells),
            vertex_coordinates=vertices,
            pinch_tolerance=0.0,
            mirrored=False,
            face_corner_table=FACE_CORNER_TABLE,
            vtk_to_corner=VTK_TO_CORNER_ORDER,
            seed=1,
        )
        interior = (nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1)
        boundary = 2 * (ny * nz + nx * nz + nx * ny)
        assert n_faces == interior + boundary
        assert int((neighbours >= 0).sum()) == interior
        assert len(degenerate) == 0 and not pinched.any() and ignored == 0
        assert len(owners) == n_faces

    def test_connect_kernel_reports_overflow_so_the_caller_can_retry(self) -> None:
        coord, zcorn = faulted_pillar_grid()
        corners, vertices, corner_global, (nx, ny, nz) = merged_corners(coord, zcorn)
        n_cells = nx * ny * nz
        n_faces, _, owners, neighbours, locals_, degenerate, degenerate_locals, pinched, _ = (
            register_cell_faces(
                corner_global=corner_global,
                active_cells=np.arange(n_cells),
                vertex_coordinates=vertices,
                pinch_tolerance=0.0,
                mirrored=False,
                face_corner_table=FACE_CORNER_TABLE,
                vtk_to_corner=VTK_TO_CORNER_ORDER,
                seed=1,
            )
        )
        arguments = {
            "registry_owners": owners,
            "registry_neighbours": neighbours,
            "registry_local_indices": locals_,
            "n_registered": n_faces,
            "degenerate_cells": degenerate,
            "degenerate_locals": degenerate_locals,
            "pinched": pinched,
            "active_mask": np.ones(n_cells, dtype=bool),
            "corner_coordinates": corners,
            "cell_centers": corners.mean(axis=1),
            "coord": coord,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "lateral_face_corners": LATERAL_FACE_CORNERS,
            "minimum_relative_overlap_area": MINIMUM_RELATIVE_OVERLAP_AREA,
            "polygon_capacity": 64,
            "max_polygon_pieces": 256,
        }
        assert (
            connect_unmatched_faces_kernel(**arguments, max_new_faces=1, max_new_points=6)[0] == 1
        )
        status, n_new, *_ = connect_unmatched_faces_kernel(
            **arguments, max_new_faces=500, max_new_points=3000
        )
        assert status == 0 and n_new > 0

    def test_faulted_grid_connects_each_column_pair_across_the_throw(self) -> None:
        coord, zcorn = faulted_pillar_grid(nx=2, ny=1, nz=3, fault_throw=0.5)
        grid = make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (2, 1, 3)})
        cross = {}
        for face in range(grid.n_faces):
            owner, neighbour = (int(c) for c in grid.face_cell_indices[face])
            if owner >= 0 and neighbour >= 0 and abs(grid.face_unit_normals[face, 0]) > 0.9:
                key = tuple(sorted((owner, neighbour)))
                cross[key] = cross.get(key, 0.0) + float(grid.face_areas[face])
        # Left cell k (flat 2k) overlaps right cells k-1 and k (flat 2k - 1 and 2k + 1) by half
        # a cell each, because the right column is thrown down by half a cell.
        for pair in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
            assert abs(cross[pair] - 0.5) < 1e-12

    def test_merge_coincident_points_matches_np_unique(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.uniform(-1e3, 1e3, size=(500, 3))
        points = np.concatenate([base, base[rng.integers(0, 500, 2000)], base[:50] + 1e-12])
        rng.shuffle(points)
        tolerance = 1e-8

        quantized = np.round(points / tolerance).astype(np.int64)
        _, expected_first, expected_inverse = np.unique(
            quantized, axis=0, return_index=True, return_inverse=True
        )
        first, merged = merge_coincident_points(points=points, tolerance=tolerance)

        assert np.array_equal(first, expected_first)
        assert np.array_equal(merged, expected_inverse.reshape(-1))

    def test_fault_resolution_matches_a_brute_force_search(self) -> None:
        rng = np.random.default_rng(5)
        nx, ny, nz = 4, 3, 5
        actnum = (rng.random((nz, ny, nx)) > 0.15).astype(np.int32)
        n_cells = nx * ny * nz
        cells = rng.integers(0, n_cells, 400)
        i, j = cells % nx, (cells // nx) % ny
        neighbours = (
            np.clip(i + rng.choice([-1, 0, 1], 400), 0, nx - 1)
            + np.clip(j + rng.choice([-1, 0, 1], 400), 0, ny - 1) * nx
            + rng.integers(0, nz, 400) * nx * ny
        )
        face_cell_indices = np.column_stack([cells, neighbours]).astype(np.int32)
        face_cell_indices[::7, 1] = -1
        records = [
            FaultRecord(name="A", i1=1, i2=3, j1=1, j2=3, k1=1, k2=5, face_direction="X"),
            FaultRecord(name="B", i1=2, i2=4, j1=1, j2=2, k1=2, k2=4, face_direction="Y-"),
            FaultRecord(name="B", i1=1, i2=4, j1=1, j2=3, k1=1, k2=2, face_direction="Z"),
        ]

        def brute_force(record: FaultRecord) -> set[int]:
            active = {(kk, jj, ii) for kk, jj, ii in np.argwhere(actnum > 0)}
            pair_to_face = {}
            for face, (a, b) in enumerate(face_cell_indices):
                if a >= 0 and b >= 0:
                    pair_to_face[frozenset((int(a), int(b)))] = face
            step = -1 if record.face_direction.endswith("-") else 1
            di, dj, dk = {"X": (step, 0, 0), "Y": (0, step, 0), "Z": (0, 0, step)}[
                record.face_direction[0]
            ]
            faces = set()
            for kk in range(record.k1 - 1, record.k2):
                for jj in range(record.j1 - 1, record.j2):
                    for ii in range(record.i1 - 1, record.i2):
                        if (kk, jj, ii) not in active:
                            continue
                        for nk in range(nz) if (di or dj) else [kk + dk]:
                            if (nk, jj + dj, ii + di) in active:
                                a = ii + jj * nx + kk * nx * ny
                                b = (ii + di) + (jj + dj) * nx + nk * nx * ny
                                face = pair_to_face.get(frozenset((a, b)))
                                if face is not None:
                                    faces.add(face)
            return faces

        expected = {
            "A": brute_force(records[0]),
            "B": brute_force(records[1]) | brute_force(records[2]),
        }
        resolved = resolve_fault_face_indices(
            fault_records=records,
            dimensions=(nx, ny, nz),
            actnum=actnum,
            face_cell_indices=face_cell_indices,
        )
        assert {name: set(faces.tolist()) for name, faces in resolved.items()} == {
            name: faces for name, faces in expected.items() if faces
        }

    def test_faults_bordering_inactive_cells_resolve_without_warning(self) -> None:
        actnum = np.ones((2, 2, 3), dtype=np.int32)
        actnum[0, 0, 2] = 0
        actnum[1, 1, 1] = 0
        dimensions, face_cell_indices = _fault_resolution_setup(actnum)
        record = FaultRecord(name="F", i1=1, i2=2, j1=1, j2=2, k1=1, k2=2, face_direction="X")

        resolved, messages = _resolve_recording_warnings(
            [record], actnum, face_cell_indices, dimensions
        )

        assert messages == []
        # Only active-active pairs are connected.
        active = actnum.ravel() > 0
        expected = {
            face
            for face, (a, b) in enumerate(face_cell_indices)
            if active[a] and active[b] and (a % 3, b % 3) in {(0, 1), (1, 2)}
        }
        assert set(resolved["F"].tolist()) == expected

    def test_fault_entirely_in_inactive_cells_resolves_to_nothing_without_warning(self) -> None:
        actnum = np.zeros((1, 2, 3), dtype=np.int32)
        dimensions, face_cell_indices = _fault_resolution_setup(actnum)
        record = FaultRecord(name="F", i1=1, i2=2, j1=1, j2=2, k1=1, k2=1, face_direction="X")

        resolved, messages = _resolve_recording_warnings(
            [record], actnum, face_cell_indices, dimensions
        )

        assert resolved == {}
        assert messages == []

    def test_fault_with_active_cells_but_no_shared_face_is_logged_not_warned(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        actnum = np.ones((1, 2, 3), dtype=np.int32)
        dimensions = (3, 2, 1)
        face_cell_indices = np.empty((0, 2), dtype=np.int32)
        record = FaultRecord(name="F", i1=1, i2=2, j1=1, j2=2, k1=1, k2=1, face_direction="X")

        with caplog.at_level("DEBUG", logger="bores.grids.factories.corner_point"):
            resolved, messages = _resolve_recording_warnings(
                [record], actnum, face_cell_indices, dimensions
            )

        assert resolved == {}
        assert messages == []
        assert any(
            "Fault 'F'" in r.getMessage() and "no effect on flow" in r.getMessage()
            for r in caplog.records
        )


class TestWedgeCellAtTheGridEdge:
    """A layer that pinches out towards the edge of the grid leaves triangular side faces."""

    @staticmethod
    def build_wedge(*, pillar: tuple[int, int]) -> Grid:
        coord = np.zeros((2, 2, 6))
        for j in range(2):
            for i in range(2):
                coord[j, i] = [100.0 * i, 100.0 * j, 0.0, 100.0 * i, 100.0 * j, 2000.0]
        zcorn = np.zeros((2, 2, 2))
        zcorn[0] = 1000.0
        zcorn[1] = 1010.0
        zcorn[1, pillar[0], pillar[1]] = 1000.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return make_corner_point_grid(
                coord=coord,
                zcorn=zcorn,
                metadata={"dimensions": (1, 1, 1)},
                unit_system=UnitSystem.FIELD,
            )

    @pytest.mark.parametrize("pillar", [(0, 0), (0, 1), (1, 0), (1, 1)])
    def test_the_cell_is_closed(self, pillar: tuple[int, int]) -> None:
        grid = self.build_wedge(pillar=pillar)
        assert grid.n_faces == 6
        outward = grid.face_areas[:, None] * grid.face_unit_normals
        assert np.abs(outward.sum(axis=0)).max() < 1e-9 * grid.face_areas.sum()

    def test_the_two_triangular_sides_keep_their_area(self) -> None:
        grid = self.build_wedge(pillar=(0, 0))
        triangles = np.isclose(grid.face_areas, 0.5 * 100.0 * 10.0)
        assert triangles.sum() == 2


class TestCornerBounds:
    """Per-cell corner bounds and centres match the numpy reductions they replace."""

    @pytest.mark.parametrize("kind", ["regular", "faulted", "random"])
    def test_bounds_and_centres_match_numpy(self, kind: str) -> None:
        if kind == "random":
            corners = np.random.default_rng(5).random((200, 8, 3)) * 1000.0
        else:
            coord, zcorn = build_arrays(fault_offset=15.0 if kind == "faulted" else 0.0)
            nz, ny, nx = zcorn.shape[0] // 2, zcorn.shape[1] // 2, zcorn.shape[2] // 2
            cells = np.argwhere(np.ones((nz, ny, nx), dtype=bool)).astype(np.int32)
            corners = compute_cell_corner_coordinates(cells=cells, coord=coord, zcorn=zcorn)
        lowest, highest = compute_corner_bounds(corner_coordinates=corners)
        np.testing.assert_array_equal(lowest, corners.min(axis=1))
        np.testing.assert_array_equal(highest, corners.max(axis=1))
        np.testing.assert_allclose(
            compute_corner_centers(corner_coordinates=corners), corners.mean(axis=1), rtol=1e-14
        )


class TestFaultOverlap:
    """Partial faces across offset faults, and vertical connections across gaps."""

    def test_polygon_clipping_returns_the_intersection(self) -> None:
        square = np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
        shifted = np.array([(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)])
        assert compute_polygon_signed_area(clip_convex_polygon(square, shifted)) == pytest.approx(
            1.0
        )
        far = np.array([(5.0, 5.0), (6.0, 5.0), (6.0, 6.0), (5.0, 6.0)])
        assert clip_convex_polygon(square, far).shape[0] == 0

    def test_polygon_subtraction_returns_the_remaining_pieces(self) -> None:
        square = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
        middle = np.array([(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)])
        pieces = subtract_convex_polygon(square, middle)
        assert sum(compute_polygon_signed_area(piece) for piece in pieces) == pytest.approx(12.0)

    def test_offset_fault_connects_cells_across_the_fault_with_partial_areas(self) -> None:
        top = np.zeros((2, 1, 2))
        top[0, 0] = [0.0, 5.0]
        top[1, 0] = [10.0, 15.0]
        grid = build_grid(top, np.full((2, 1, 2), 10.0), [10.0, 10.0], [10.0])
        areas = lateral_connection_areas(grid)
        assert set(areas) == {(0, 1), (1, 2), (2, 3)}
        assert all(area == pytest.approx(50.0) for area in areas.values())
        assert grid.cell_volumes.sum() == pytest.approx(4000.0)
        for face in range(grid.n_faces):
            owner = grid.face_cell_indices[face, 0]
            outward = grid.face_centroids[face] - grid.cell_centroids[owner]
            assert np.dot(grid.face_unit_normals[face], outward) > 0

    @pytest.mark.parametrize("seed", range(8))
    def test_random_faulted_grids_match_the_analytic_overlap(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        nx, ny, nz = (int(rng.integers(2, 5)), int(rng.integers(2, 4)), int(rng.integers(2, 5)))
        widths_x, widths_y = rng.uniform(5, 15, nx), rng.uniform(5, 15, ny)
        thickness = rng.uniform(3, 9, (nz, ny, nx))
        shift = np.round(rng.uniform(-6, 6, (ny, nx)), 1)
        top = np.stack([shift + (thickness[:k].sum(axis=0) if k else 0.0) for k in range(nz)])
        bottom = top + thickness
        grid = build_grid(top, thickness, widths_x, widths_y)

        def flat(i: int, j: int, k: int) -> int:
            return i + j * nx + k * nx * ny

        expected = {}
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    for di, dj, width in ((1, 0, widths_y[j]), (0, 1, widths_x[i])):
                        ii, jj = i + di, j + dj
                        if ii >= nx or jj >= ny:
                            continue
                        for k2 in range(nz):
                            overlap = min(bottom[k, j, i], bottom[k2, jj, ii]) - max(
                                top[k, j, i], top[k2, jj, ii]
                            )
                            if overlap > 1e-6:
                                expected[tuple(sorted((flat(i, j, k), flat(ii, jj, k2))))] = (
                                    overlap * width
                                )
        actual = lateral_connection_areas(grid)
        assert set(actual) == set(expected)
        for key, area in expected.items():
            assert actual[key] == pytest.approx(area, rel=1e-9)

    def test_named_fault_over_an_offset_uses_the_overlap_faces(self) -> None:
        top = np.zeros((2, 1, 2))
        top[0, 0] = [0.0, 5.0]
        top[1, 0] = [10.0, 15.0]
        grid = build_grid(
            top,
            np.full((2, 1, 2), 10.0),
            [10.0, 10.0],
            [10.0],
            fault_records=[FaultRecord("F", 1, 1, 1, 1, 1, 2, "X")],
            fault_transmissibility_multipliers={"F": 0.1},
        )
        assert len(grid.fault_face_indices["F"]) == 3

    @pytest.mark.parametrize("seed", range(6))
    def test_overlaps_and_uncovered_remainders_add_back_up_to_the_full_face(
        self, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        nx, ny, nz = (int(rng.integers(2, 4)), int(rng.integers(2, 4)), int(rng.integers(2, 4)))
        widths_x, widths_y = rng.uniform(5, 15, nx), rng.uniform(5, 15, ny)
        thickness = rng.uniform(3, 9, (nz, ny, nx))
        shift = np.round(rng.uniform(-6, 6, (ny, nx)), 1)
        top = np.stack([shift + (thickness[:k].sum(axis=0) if k else 0.0) for k in range(nz)])
        grid = build_grid(top, thickness, widths_x, widths_y)
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    cell = i + j * nx + k * nx * ny
                    assert incident_area(grid, cell, 0) == pytest.approx(
                        2 * widths_y[j] * thickness[k, j, i], rel=1e-9
                    )
                    assert incident_area(grid, cell, 1) == pytest.approx(
                        2 * widths_x[i] * thickness[k, j, i], rel=1e-9
                    )

    def test_uncovered_part_of_an_offset_face_stays_a_boundary_face(self) -> None:
        top = np.zeros((2, 1, 2))
        top[0, 0] = [0.0, 5.0]
        top[1, 0] = [10.0, 15.0]
        grid = build_grid(top, np.full((2, 1, 2), 10.0), [10.0, 10.0], [10.0])
        boundary_areas = sorted(
            round(float(grid.face_areas[face]), 6)
            for face in grid.boundary_face_indices
            if grid.face_cell_indices[face, 0] == 0 and grid.face_unit_normals[face][0] > 0.9
        )
        assert boundary_areas == [50.0]

    @pytest.mark.parametrize("second_top", [12.0, 8.0])
    def test_layers_with_a_gap_or_overlap_are_still_connected_vertically(
        self, second_top: Number
    ) -> None:
        top = np.array([[[0.0]], [[second_top]]])
        grid = build_grid(top, np.full((2, 1, 1), 10.0), [10.0], [10.0])
        assert vertical_pairs(grid) == {(0, 1): pytest.approx(100.0)}
        boundary_vertical = [
            face
            for face in grid.boundary_face_indices
            if abs(grid.face_unit_normals[face][2]) > 0.9
        ]
        assert len(boundary_vertical) == 2  # only the grid's own top and bottom

    def test_an_inactive_cell_blocks_the_vertical_connection(self) -> None:
        top = np.array([[[0.0]], [[12.0]], [[24.0]]])
        actnum = np.array([[[1]], [[0]], [[1]]], dtype=np.int32)
        grid = build_grid(top, np.full((3, 1, 1), 10.0), [10.0], [10.0], actnum=actnum)
        assert vertical_pairs(grid) == {}

    def test_a_zero_thickness_cell_is_connected_across(self) -> None:
        top = np.array([[[0.0]], [[10.0]], [[12.0]]])
        thickness = np.array([[[10.0]], [[0.0]], [[10.0]]])
        grid = build_grid(top, thickness, [10.0], [10.0])
        assert (0, 2) in vertical_pairs(grid)


class TestMapAxes:
    """`MAPAXES` rotates the grid without changing volumes or face orientation."""

    @pytest.mark.parametrize("fault_offset", [0.0, 7.0])
    @pytest.mark.parametrize(
        ("angle_degrees", "y_points_south"),
        [(0.0, True), (0.0, False), (30.0, True), (-30.0, False)],
    )
    def test_map_axes_do_not_change_volumes_or_face_orientation(
        self, angle_degrees: Number, y_points_south: bool, fault_offset: Number
    ) -> None:
        coord, zcorn = build_arrays(fault_offset=fault_offset)
        local = make_corner_point_grid(coord=coord, zcorn=zcorn, unit_system=UnitSystem.METRIC)
        placed = make_corner_point_grid(
            coord=coord,
            zcorn=zcorn,
            unit_system=UnitSystem.METRIC,
            map_axes=make_axes(angle_degrees, y_points_south),
        )

        assert (placed.cell_volumes > 0.0).all()
        np.testing.assert_allclose(placed.cell_volumes, local.cell_volumes, rtol=1e-9)
        assert placed.n_faces == local.n_faces
        assert inward_face_count(placed) == inward_face_count(local) == 0
        np.testing.assert_allclose(placed.face_areas, local.face_areas, rtol=1e-9)

    def test_map_axes_that_are_not_perpendicular_are_refused(self) -> None:
        coord, zcorn = build_arrays()
        shear = MapAxes(
            origin=np.array([1000.0, 5000.0]),
            map_x_axis_point=np.array([1100.0, 5000.0]),
            map_y_axis_point=np.array([1100.0, 4900.0]),
            unit_system=UnitSystem.METRIC,
        )
        with pytest.raises(ValidationError, match="perpendicular"):
            make_corner_point_grid(
                coord=coord, zcorn=zcorn, unit_system=UnitSystem.METRIC, map_axes=shear
            )


class TestInvertedCells:
    """What the factory does with cells whose volume is negative."""

    def test_inverted_cell_is_refused_by_default(self) -> None:
        with pytest.raises(InvalidGridError, match="negative volume"):
            build_grid_with_inverted_cell()

    def test_inverted_cell_can_be_deactivated(self) -> None:
        coord, zcorn = build_arrays(nx=3, ny=1, nz=1)
        zcorn[1, :, 2:4] = zcorn[0, :, 2:4] - 5.0
        with pytest.warns(UserWarning, match="1 active cell.*deactivated"):
            grid = make_corner_point_grid(
                coord=coord,
                zcorn=zcorn,
                unit_system=UnitSystem.METRIC,
                on_inverted_cells="deactivate",
            )
        assert grid.cell_statuses.tolist() == [1, 0, 1]
        assert (grid.cell_volumes[[0, 2]] > 0.0).all()
        assert grid.cell_volumes[1] == pytest.approx(0.0)

    def test_inverted_cell_can_keep_the_magnitude_of_its_volume(self) -> None:
        coord, zcorn = build_arrays(nx=3, ny=1, nz=1)
        zcorn[1, :, 2:4] = zcorn[0, :, 2:4] - 5.0
        with pytest.warns(UserWarning, match="1 active cell.*magnitude"):
            grid = make_corner_point_grid(
                coord=coord,
                zcorn=zcorn,
                unit_system=UnitSystem.METRIC,
                on_inverted_cells="absolute",
            )
        assert grid.cell_statuses.tolist() == [1, 1, 1]
        assert (grid.cell_volumes > 0.0).all()
        assert grid.cell_volumes[1] == pytest.approx(100.0 * 80.0 * 5.0)

    def test_absolute_policy_leaves_valid_grids_untouched(self) -> None:
        coord, zcorn = build_arrays()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kept = make_corner_point_grid(
                coord=coord,
                zcorn=zcorn,
                unit_system=UnitSystem.METRIC,
                on_inverted_cells="absolute",
            )
        default = make_corner_point_grid(coord=coord, zcorn=zcorn, unit_system=UnitSystem.METRIC)
        np.testing.assert_array_equal(kept.cell_volumes, default.cell_volumes)

    def test_inverted_cell_policy_accepts_any_letter_case_and_rejects_unknown_values(self) -> None:
        assert InvertedCellPolicy("DEACTIVATE") is InvertedCellPolicy.DEACTIVATE
        assert InvertedCellPolicy("Absolute") is InvertedCellPolicy.ABSOLUTE
        with pytest.raises(ValueError):
            InvertedCellPolicy("ignore")


class TestHexahedronVolumes:
    """The hexahedron volume kernel against the exact trilinear integral."""

    @pytest.mark.parametrize("seed", range(6))
    def test_hex_kernel_matches_the_exact_trilinear_integral_for_warped_cells(
        self, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        offset = np.array([4.5e5, 7.2e6, 2000.0])
        shifted = BOX + rng.uniform(-2.5, 2.5, (8, 3)) + offset
        # The reference sees the same (rounded) coordinates the kernel receives.
        expected_volume, expected_centroid = reference_volume_and_centroid(shifted - offset)
        volumes, centroids = compute_hex_volumes_and_centroids(
            np.arange(8, dtype=np.int32)[None, :], shifted
        )
        assert volumes[0] == pytest.approx(expected_volume, rel=1e-12)
        assert np.allclose(centroids[0], expected_centroid + offset, atol=1e-8)

    def test_hex_kernel_keeps_the_centroid_of_a_collapsed_cell_inside_its_corners(self) -> None:
        # Top and bottom corners coincide, so the true volume is zero. The quadrature returns a
        # volume of about 1e-15 (rounding noise) and the volume weighted centroid is a ratio of
        # two such numbers, which used to land hundreds of kilometres away.
        top = np.array([
            [461226.6857677247, 7327592.785550759, 2941.283],
            [461361.64861677936, 7327538.850736207, 2924.395],
            [461463.69567462424, 7327702.904687385, 2859.935],
            [461329.771104733, 7327759.847211365, 2875.772],
        ])
        collapsed = np.vstack([top, top])
        volumes, centroids = compute_hex_volumes_and_centroids(
            np.arange(8, dtype=np.int32)[None, :], collapsed
        )
        assert abs(volumes[0]) < 1e-6
        assert np.all(centroids[0] >= collapsed.min(axis=0))
        assert np.all(centroids[0] <= collapsed.max(axis=0))

    def test_hex_kernel_reports_an_inverted_cell_as_negative(self) -> None:
        volumes, _ = compute_hex_volumes_and_centroids(
            np.arange(8, dtype=np.int32)[None, :], BOX[[4, 5, 6, 7, 0, 1, 2, 3]]
        )
        assert volumes[0] == pytest.approx(-1000.0)

    def test_an_inverted_active_cell_is_rejected(self) -> None:
        coord = np.zeros((2, 2, 6))
        for j in range(2):
            for i in range(2):
                coord[j, i] = [i * 10, j * 10, 0, i * 10, j * 10, 100]
        zcorn = np.zeros((2, 2, 2))
        zcorn[0], zcorn[1] = 10.0, 0.0  # bottom above top
        with pytest.raises(InvalidGridError):
            make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (1, 1, 1)})


class TestReflectedIndexFrame:
    """A deck whose `j` runs towards -y or whose `k` runs upward is a reflected frame, not broken."""

    @staticmethod
    def build_reflected(*, towards: str, fault: bool) -> Grid:
        y_sign = -1.0 if towards == "j-south" else 1.0
        coord = np.zeros((3, 3, 6))
        for j in range(3):
            for i in range(3):
                coord[j, i] = [
                    100.0 * i,
                    y_sign * 100.0 * j,
                    0.0,
                    100.0 * i,
                    y_sign * 100.0 * j,
                    100.0,
                ]
        zcorn = np.empty((4, 4, 4))
        for k in range(2):
            zcorn[2 * k] = 1000.0 + 10.0 * k
            zcorn[2 * k + 1] = 1010.0 + 10.0 * k
        if fault:
            zcorn[:, :, 2:] += 5.0
        if towards == "k-up":
            zcorn = zcorn[::-1].copy()
        return make_corner_point_grid(coord=coord, zcorn=zcorn)

    @pytest.mark.parametrize("towards", ["j-south", "k-up"])
    @pytest.mark.parametrize("fault", [False, True], ids=["no-fault", "fault"])
    def test_it_builds_with_outward_normals(self, towards: str, fault: bool) -> None:
        grid = self.build_reflected(towards=towards, fault=fault)
        np.testing.assert_allclose(grid.cell_volumes, 100.0 * 100.0 * 10.0)
        np.testing.assert_allclose(grid.cell_thickness, 10.0)
        owners = grid.face_cell_indices[:, 0]
        neighbours = grid.face_cell_indices[:, 1]
        boundary = neighbours < 0
        outward = grid.face_centroids[boundary] - grid.cell_centroids[owners[boundary]]
        assert np.all(np.einsum("ij,ij->i", grid.face_unit_normals[boundary], outward) > 0.0)
        interior = ~boundary
        across = grid.cell_centroids[neighbours[interior]] - grid.cell_centroids[owners[interior]]
        assert np.all(np.einsum("ij,ij->i", grid.face_unit_normals[interior], across) > 0.0)

    def test_mirroring_axes_over_a_reflected_index_frame_are_not_flipped_twice(self) -> None:
        coord = np.zeros((3, 3, 6))
        for j in range(3):
            for i in range(3):
                coord[j, i] = [100.0 * i, -100.0 * j, 0.0, 100.0 * i, -100.0 * j, 100.0]
        zcorn = np.empty((4, 4, 4))
        for k in range(2):
            zcorn[2 * k] = 1000.0 + 10.0 * k
            zcorn[2 * k + 1] = 1010.0 + 10.0 * k
        axes = make_axes(0.0, y_points_south=True)
        grid = make_corner_point_grid(coord=coord, zcorn=zcorn, map_axes=axes)
        np.testing.assert_allclose(grid.cell_volumes, 100.0 * 100.0 * 10.0)


class TestPillarExtrapolation:
    """Depths beyond a tilted pillar extrapolate along the pillar."""

    def test_corner_point_depth_beyond_a_tilted_pillar_extrapolates_along_the_pillar(self) -> None:
        from bores.grids.factories.corner_point import _interpolate_pillar_point

        top = np.array([0.0, 0.0, 0.0])
        bottom = np.array([10.0, 0.0, 100.0])
        assert _interpolate_pillar_point(top, bottom, 150.0)[0] == pytest.approx(15.0)
        assert _interpolate_pillar_point(top, bottom, -50.0)[0] == pytest.approx(-5.0)
        assert _interpolate_pillar_point(top, bottom, 50.0)[0] == pytest.approx(5.0)

    @pytest.mark.parametrize("file_format", ["vtk", "vtu"])
    def test_meshio_exports_skewed_hexahedra_exactly(
        self, file_format: str, recwarn: pytest.WarningsRecorder
    ) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        grid = skewed_corner_point_grid()
        assert grid.cell_length_z[4] > grid.cell_thickness[4] + 1.0
        loaded = mesh_io.load_mesh(
            mesh_io.dump_mesh(grid, file_format=file_format), file_format=file_format
        )
        assert loaded.n_cells == grid.n_cells
        assert loaded.n_faces == grid.n_faces
        assert np.allclose(np.sort(loaded.cell_volumes), np.sort(grid.cell_volumes))
        assert not [w for w in recwarn if "bounding box" in str(w.message)]


class TestFaceSideOffsets:
    """Each face holds, per cell, the vector from the cell's centre to the centre of its own side."""

    @staticmethod
    def make_staggered_grid() -> Grid:
        top = np.array([[[0.0, 5.0]], [[10.0, 15.0]]])
        return build_grid(top, np.full_like(top, 10.0), [20.0, 20.0], [50.0])

    def test_a_whole_face_points_to_the_middle_of_each_cells_side(self) -> None:
        grid = build_grid(np.zeros((1, 1, 2)), np.full((1, 1, 2), 10.0), [20.0, 20.0], [50.0])
        face = next(
            face for face in range(grid.n_faces) if (grid.face_cell_indices[face] >= 0).all()
        )
        owner, neighbour = grid.face_cell_indices[face]
        offsets = grid.face_side_offsets[face]
        expected = 10.0 if owner < neighbour else -10.0
        assert offsets[0] == pytest.approx([expected, 0.0, 0.0])
        assert offsets[1] == pytest.approx([-expected, 0.0, 0.0])

    def test_a_partly_covered_side_has_the_vector_of_the_whole_side(self) -> None:
        grid = self.make_staggered_grid()
        for face in range(grid.n_faces):
            owner, neighbour = grid.face_cell_indices[face]
            if neighbour < 0 or owner % 2 == neighbour % 2:
                continue
            assert abs(grid.face_side_offsets[face, 0, 0]) == pytest.approx(10.0)
            assert grid.face_side_offsets[face, 0, 1:] == pytest.approx([0.0, 0.0])

    def test_a_boundary_face_has_no_neighbour_vector(self) -> None:
        grid = self.make_staggered_grid()
        assert (grid.face_side_offsets[grid.boundary_face_indices, 1] == 0.0).all()

    def test_converting_the_unit_system_scales_the_vectors(self) -> None:
        grid = self.make_staggered_grid()
        converted = grid.convert(UnitSystem.METRIC)
        np.testing.assert_allclose(
            converted.face_side_offsets, grid.face_side_offsets * 0.3048, rtol=1e-6
        )

    def test_a_stepped_grid_has_opposite_vectors_on_the_two_sides_of_a_face(self) -> None:
        grid = self.make_staggered_grid()
        interior = grid.interior_face_indices
        offsets = grid.face_side_offsets[interior]
        np.testing.assert_allclose(offsets[:, 0, 0], -offsets[:, 1, 0], atol=1e-9)


class TestOverlapBufferBounds:
    """The compiled overlap kernel never writes past a buffer, however many layers a face meets."""

    def test_a_polygon_longer_than_its_output_buffer_is_refused_with_a_value(self) -> None:
        coord = np.zeros((2, 2, 6))
        coord[:, :, 5] = 10.0
        polygon = np.column_stack([np.linspace(0.0, 1.0, 40), np.linspace(0.0, 5.0, 40)])
        points = np.full((32, 3), -1.0)

        written = polygon_to_pillar_points(
            polygon=polygon,
            coord=coord,
            pillars=np.array([0, 0, 0, 1], dtype=np.int64),
            points=points,
        )

        assert written == -1
        assert (points == -1.0).all()

    def test_a_polygon_that_fits_its_output_buffer_is_written(self) -> None:
        coord = np.zeros((2, 2, 6))
        coord[:, :, 5] = 10.0
        polygon = np.column_stack([np.linspace(0.0, 1.0, 5), np.linspace(0.0, 5.0, 5)])
        points = np.zeros((5, 3))

        written = polygon_to_pillar_points(
            polygon=polygon,
            coord=coord,
            pillars=np.array([0, 0, 0, 1], dtype=np.int64),
            points=points,
        )

        assert written == 5
        np.testing.assert_allclose(points[:, 2], polygon[:, 1])

    @pytest.mark.parametrize("n_layers", [28, 30, 55, 200])
    def test_a_face_met_by_many_layers_gives_a_grid_or_a_clean_refusal(
        self, n_layers: int
    ) -> None:
        coord, zcorn, actnum = tangent_corner_point_arrays(n_layers)

        try:
            grid = make_corner_point_grid(coord=coord, zcorn=zcorn, actnum=actnum)
        except InvalidGridError:
            return

        assert grid.n_cells == 2 * n_layers
        active = np.flatnonzero(grid.cell_volumes > 0)
        assert (grid.cell_volumes[active] > 0).all()

    def test_a_face_that_needs_a_larger_buffer_than_allowed_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(corner_point_module, "MAXIMUM_POLYGON_BUFFER_BYTES", 1)
        coord, zcorn, actnum = tangent_corner_point_arrays(30)

        with pytest.raises(InvalidGridError, match="too intricately"):
            make_corner_point_grid(coord=coord, zcorn=zcorn, actnum=actnum)


class TestFaceVertexEntryLimit:
    """A grid whose faces hold more vertex entries than a 32-bit offset can address is refused."""

    def test_a_grid_past_the_limit_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(corner_point_module, "MAXIMUM_FACE_VERTEX_ENTRIES", 20)
        coord, zcorn = faulted_pillar_grid(fault_throw=0.0)

        with pytest.raises(InvalidGridError, match="32-bit"):
            make_corner_point_grid(coord=coord, zcorn=zcorn)

    def test_a_grid_within_the_limit_loads(self) -> None:
        coord, zcorn = faulted_pillar_grid(fault_throw=0.0)

        assert make_corner_point_grid(coord=coord, zcorn=zcorn).n_cells == 18


class TestNonFiniteGeometry:
    """`COORD` and `ZCORN` hold finite numbers only."""

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("target", ["coord", "zcorn"])
    def test_a_non_finite_number_is_refused(self, target: str, value: float) -> None:
        coord, zcorn = faulted_pillar_grid(fault_throw=0.0)
        arrays = {"coord": coord, "zcorn": zcorn}
        arrays[target][0, 0, 0] = value

        with pytest.raises(ValidationError, match="finite"):
            make_corner_point_grid(coord=arrays["coord"], zcorn=arrays["zcorn"])


class TestFaultBoxClamping:
    """A fault record that reaches past the grid is clamped to it."""

    @pytest.mark.parametrize("direction", ["X", "Y", "Z"])
    def test_a_box_past_the_grid_resolves_like_the_clamped_box(self, direction: str) -> None:
        actnum = np.ones((2, 3, 4), dtype=np.int32)
        dimensions, pairs = _fault_resolution_setup(actnum)
        huge = 10**9
        records = [FaultRecord("F", 1, huge, 1, huge, 1, huge, direction)]
        clamped = [FaultRecord("F", 1, 4, 1, 3, 1, 2, direction)]

        resolved, messages = _resolve_recording_warnings(records, actnum, pairs, dimensions)
        expected, _ = _resolve_recording_warnings(clamped, actnum, pairs, dimensions)

        assert resolved.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(resolved[name], expected[name])
        assert sum("clamped" in message for message in messages) == 1

    def test_a_box_inside_the_grid_does_not_warn(self) -> None:
        actnum = np.ones((2, 3, 4), dtype=np.int32)
        dimensions, pairs = _fault_resolution_setup(actnum)
        records = [FaultRecord("F", 1, 4, 1, 3, 1, 2, "X")]

        _, messages = _resolve_recording_warnings(records, actnum, pairs, dimensions)

        assert messages == []


def _fixed_hash_slots(lattice: np.ndarray, mask: int) -> np.ndarray:
    """Slots of lattice points under the fixed FNV-style hash the kernels used before seeding."""
    with np.errstate(over="ignore"):
        h = np.full(len(lattice), 1469598103934665603, dtype=np.uint64)
        for column in range(3):
            h = (h ^ lattice[:, column].astype(np.uint64)) * np.uint64(1099511628211)
        h = h ^ (h >> np.uint64(29))
    return (h & np.uint64(mask)).astype(np.int64)


class TestPointHashSeeding:
    """Merging points cannot be slowed down by choosing coordinates."""

    def test_points_that_collide_under_the_fixed_hash_spread_under_a_seeded_one(self) -> None:
        capacity = 2048
        mask = capacity - 1
        candidates = np.zeros((400_000, 3), dtype=np.int64)
        candidates[:, 0] = np.arange(400_000)
        slots = _fixed_hash_slots(candidates, mask)
        crowded = candidates[slots == slots[0]]
        assert len(crowded) > 100
        assert len(np.unique(_fixed_hash_slots(crowded, mask))) == 1

        for _ in range(5):
            seed = new_hash_seed()
            seeded = []
            for point in crowded:
                h = np.uint64(seed)
                with np.errstate(over="ignore"):
                    for coordinate in point:
                        h = mix_hash.py_func(h, coordinate)
                seeded.append(int(h) & mask)
            assert np.bincount(seeded).max() <= 12

    def test_numbering_of_groups_does_not_depend_on_the_seed(self) -> None:
        rng = np.random.default_rng(3)
        points = rng.integers(0, 6, size=(500, 3)).astype(np.float64)

        results = [
            find_distinct_points(points=points, tolerance=1.0, seed=seed)
            for seed in (0, 1, 2**62, new_hash_seed())
        ]

        for result in results[1:]:
            assert result[0] == results[0][0]
            for got, expected in zip(result[1:], results[0][1:], strict=True):
                np.testing.assert_array_equal(got, expected)

    def test_seeds_are_drawn_afresh(self) -> None:
        assert len({new_hash_seed() for _ in range(20)}) == 20
