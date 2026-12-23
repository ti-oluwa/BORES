"""Tests for `bores.grids.traversal`: the cells a segment passes through, against testing
points of it in every cell."""

import math
import warnings

import attrs
import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.containment import cell_contains_point
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.io.grdecl import load_grdecl
from bores.grids.traversal import (
    check_point_in_polygon_2d,
    check_point_in_polygon_3d,
    check_point_on_segment,
    walk_segment_cells,
)
from bores.types import FloatArray, Number, OneDimension, TwoDimensions, UnitSystem
from tests.factories import DATA_DIR


def load(name: str) -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(DATA_DIR / f"{name}.grdecl", unit_system=UnitSystem.FIELD)


def reference_point_on_segment(
    px: Number, py: Number, x1: Number, y1: Number, x2: Number, y2: Number, tolerance: Number
) -> bool | np.bool_:
    length = math.hypot(x2 - x1, y2 - y1)
    if length < tolerance:
        return math.hypot(px - x1, py - y1) < tolerance
    cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    if abs(cross) / length > tolerance:
        return False
    dot = (px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)
    return -tolerance <= dot <= (length**2 + tolerance)


def reference_point_in_polygon(
    x: Number, y: Number, polygon: FloatArray[TwoDimensions], tolerance: Number = 1e-9
) -> bool:
    inside = False
    previous = len(polygon) - 1
    for current in range(len(polygon)):
        xi, yi = polygon[current]
        xj, yj = polygon[previous]
        if reference_point_on_segment(x, y, xi, yi, xj, yj, tolerance):
            return True
        if (yi > y) != (yj > y) and x < xi + (y - yi) * (xj - xi) / (yj - yi):
            inside = not inside
        previous = current
    return inside


def get_cells_around(grid: Grid, point: FloatArray[OneDimension], distance: Number) -> set[int]:
    """Tests every active cell of the grid for the point, or for being within `distance` of it."""
    near = np.flatnonzero(
        (np.diff(grid.cell_face_offsets) > 0)
        & (grid.cell_min_xyz <= point + distance).all(axis=1)
        & (grid.cell_max_xyz >= point - distance).all(axis=1)
    )
    return {
        int(cell)
        for cell in near
        if cell_contains_point(
            grid=grid,
            cell_index=int(cell),
            point=(float(point[0]), float(point[1]), float(point[2])),
            tolerance=distance,
        )
    }


def build_segments(
    grid: Grid, count: int
) -> list[tuple[FloatArray[OneDimension], FloatArray[OneDimension]]]:
    """
    Builds segments that start inside a cell, and others that run through its corners, the middles
    of its edges and points on its faces.
    """
    rng = np.random.default_rng(7)
    with_faces = np.flatnonzero(np.diff(grid.cell_face_offsets) > 0)
    segments = []
    for cell in rng.choice(with_faces, count):
        size = float(np.cbrt(grid.cell_volumes[cell]))
        center = np.array(grid.cell_centroids[cell])
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        segments.append((center, center + direction * rng.uniform(1.0, 15.0) * size))
        axis = np.eye(3)[rng.integers(3)]
        segments.append((center, center + axis * rng.uniform(1.0, 15.0) * size))

        faces = grid.get_cell_face_indices(int(cell))
        near, far = (grid.get_face_vertex_coordinates(int(face)) for face in rng.choice(faces, 2))
        for point in (near[0], (near[0] + near[1]) / 2, near[:3].mean(axis=0)):
            for target in (far[0], (far[0] + far[1]) / 2, center):
                if np.linalg.norm(target - point) > 1e-3 * size:
                    segments.append((point, point + 3.0 * (target - point)))
    return segments


def test_point_on_segment_matches_the_plain_formula() -> None:
    rng = np.random.default_rng(0)
    for _ in range(500):
        x1, y1, x2, y2 = rng.normal(size=4) * 5.0
        fraction = rng.uniform(-0.2, 1.2)
        px = x1 + fraction * (x2 - x1) + rng.choice([0.0, 1e-12, 1e-6, 0.3])
        py = y1 + fraction * (y2 - y1)
        for tolerance in (1e-9, 1e-3):
            assert check_point_on_segment(px, py, x1, y1, x2, y2, tolerance) == (
                reference_point_on_segment(px, py, x1, y1, x2, y2, tolerance)
            )
    assert check_point_on_segment(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-9)  # a segment of no length


def test_point_in_polygon_matches_the_plain_ray_cast() -> None:
    rng = np.random.default_rng(1)
    polygons = [
        np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]),
        np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0], [4.0, 3.0], [0.0, 3.0]]),  # not convex
        np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]),
    ]
    for polygon in polygons:
        points = list(rng.uniform(-1.0, 6.0, size=(300, 2)))
        points += [vertex for vertex in polygon] + [
            (a + b) / 2 for a, b in zip(polygon, np.roll(polygon, 1, axis=0), strict=True)
        ]
        for x, y in points:
            assert check_point_in_polygon_2d(x, y, polygon) == reference_point_in_polygon(
                x, y, polygon
            )


def test_point_in_a_tilted_polygon_uses_the_least_aligned_axes() -> None:
    # A steeply tilted square: dropping the wrong axis would collapse it to a line.
    corners = np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.2, 4.0, 4.0], [0.2, 0.0, 4.0]])
    normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
    normal /= np.linalg.norm(normal)
    assert check_point_in_polygon_3d((0.1, 2.0, 2.0), corners, normal)
    assert not check_point_in_polygon_3d((0.1, 5.0, 2.0), corners, normal)
    assert not check_point_in_polygon_3d((0.1, 2.0, 5.0), corners, normal)


class TestWalkSegmentCells:
    """The cells a segment passes through on a box grid."""

    @pytest.fixture
    def grid(self) -> Grid:
        return make_cartesian_grid(nx=4, ny=4, nz=4, dx=10.0, dy=10.0, dz=10.0)

    @pytest.mark.parametrize(
        ("start", "end", "cells", "fractions"),
        [
            pytest.param(
                (5.0, 5.0, 5.0),
                (35.0, 5.0, 5.0),
                [0, 1, 2, 3],
                [0.0, 1 / 6, 0.5, 5 / 6, 1.0],
                id="along a row",
            ),
            pytest.param(
                (5.0, 5.0, 20.0), (5.0, 5.0, 30.0), [32], [0.0, 1.0], id="from a face to the next"
            ),
            pytest.param(
                (5.0, 5.0, 30.0),
                (5.0, 5.0, 10.0),
                [32, 16],
                [0.0, 0.5, 1.0],
                id="up from a face",
            ),
            pytest.param(
                (5.0, 5.0, 5.0),
                (35.0, 35.0, 5.0),
                [0, 5, 10, 15],
                [0.0, 1 / 6, 0.5, 5 / 6, 1.0],
                id="through edges",
            ),
            pytest.param(
                (0.0, 0.0, 0.0),
                (40.0, 40.0, 40.0),
                [0, 21, 42, 63],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                id="through corners",
            ),
            pytest.param(
                (5.0, 10.0, 5.0),
                (15.0, 10.0, 5.0),
                [0, 1],
                [0.0, 0.5, 1.0],
                id="along the face between two rows",
            ),
        ],
    )
    def test_it_visits_the_cells_in_order(
        self,
        grid: Grid,
        start: tuple[Number, Number, Number],
        end: tuple[Number, Number, Number],
        cells: list[int],
        fractions: list[Number],
    ) -> None:
        visited, entries, exits = walk_segment_cells(grid=grid, start=start, end=end)
        assert visited.tolist() == cells
        assert entries.tolist() == pytest.approx(fractions[:-1])
        assert exits.tolist() == pytest.approx(fractions[1:])

    def test_the_stretches_outside_the_grid_are_left_out(self, grid: Grid) -> None:
        visited, entries, exits = walk_segment_cells(
            grid=grid, start=(-10.0, 5.0, 5.0), end=(90.0, 5.0, 5.0)
        )
        assert visited.tolist() == [0, 1, 2, 3]
        assert (entries[0], exits[-1]) == (pytest.approx(0.1), pytest.approx(0.5))

    def test_it_goes_on_past_an_inactive_cell(self, grid: Grid) -> None:
        statuses = np.ones(64, dtype=np.int8)
        statuses[16] = 0
        visited, entries, exits = walk_segment_cells(
            grid=attrs.evolve(grid, cell_statuses=statuses),
            start=(5.0, 5.0, 5.0),
            end=(5.0, 5.0, 25.0),
        )
        assert visited.tolist() == [0, 32]
        assert entries.tolist() == pytest.approx([0.0, 0.75])
        assert exits.tolist() == pytest.approx([0.25, 1.0])

    @pytest.mark.parametrize(
        "end", [(5.0, 5.0, 5.0), (5.0, 5.0, -20.0)], ids=["no length", "outside the grid"]
    )
    def test_it_visits_nothing(self, grid: Grid, end: tuple[Number, Number, Number]) -> None:
        start = (5.0, 5.0, 5.0) if end[2] > 0.0 else (5.0, 5.0, -10.0)
        visited, entries, exits = walk_segment_cells(grid=grid, start=start, end=end)
        assert len(visited) == len(entries) == len(exits) == 0

    @pytest.mark.parametrize(("depth", "cell"), [(25.0, 32), (20.0, 16)])
    def test_a_segment_of_nearly_no_length_visits_one_cell(
        self, grid: Grid, depth: Number, cell: int
    ) -> None:
        # On the face between two cells it is the one with the lower index
        visited, _, _ = walk_segment_cells(
            grid=grid, start=(5.0, 5.0, depth), end=(5.0, 5.0, depth + 1e-9)
        )
        assert visited.tolist() == [cell]

    def test_the_lengths_add_up_to_the_length_inside_the_grid(self, grid: Grid) -> None:
        rng = np.random.default_rng(5)
        for _ in range(300):
            # Multiples of half a cell put many of the segments through edges and corners
            start, end = 5.0 * rng.integers(-2, 11, size=(2, 3))
            crossings = [np.array([0.0, 1.0])]
            for axis in np.flatnonzero(end != start):
                crossings.append((np.array([0.0, 40.0]) - start[axis]) / (end - start)[axis])
            cuts = np.unique(np.clip(np.concatenate(crossings), 0.0, 1.0))
            middles = start + 0.5 * (cuts[1:] + cuts[:-1])[:, None] * (end - start)
            is_inside = ((middles >= 0.0) & (middles <= 40.0)).all(axis=1)
            _, entries, exits = walk_segment_cells(grid=grid, start=tuple(start), end=tuple(end))
            assert float((exits - entries).sum()) == pytest.approx(
                float(np.diff(cuts)[is_inside].sum())
            )


class TestWalkOnWarpedGrids:
    """The walk against testing points of the segment in every cell of real grids."""

    @pytest.fixture(
        scope="class",
        params=[
            "dome",
            "snarkgrid",
            "40X48X13_faults",
            "cp",
            "Simple10x10x3_FlatCross_Fault",
            "Johansen",
        ],
    )
    def grid(self, request: pytest.FixtureRequest) -> Grid:
        return load(request.param)

    def test_each_point_of_a_segment_is_in_the_cell_visited_there(self, grid: Grid) -> None:
        rng = np.random.default_rng(3)
        checked = 0
        for start, end in build_segments(grid=grid, count=10):
            length = float(np.linalg.norm(end - start))
            cells, entries, exits = walk_segment_cells(
                grid=grid, start=tuple(start), end=tuple(end)
            )
            middles = (0.5 * (entries + exits)).tolist()
            for fraction in [*middles, *rng.uniform(0.0, 1.0, size=8).tolist()]:
                ends = np.concatenate((entries, exits))
                if len(ends) and np.abs(ends - fraction).min() * length < 1e-4:
                    continue  # too near a face to say which side of it the point is on
                point = start + fraction * (end - start)
                around = get_cells_around(grid=grid, point=point, distance=1e-5)
                visited = cells[(entries < fraction) & (exits > fraction)].tolist()
                assert len(visited) <= 1
                assert set(visited) <= around
                if not visited:
                    assert not any(
                        cell_contains_point(
                            grid=grid, cell_index=cell, point=tuple(point), tolerance=0.0
                        )
                        for cell in around
                    )
                checked += 1
        assert checked > 300

    def test_a_reversed_segment_visits_the_same_cells_over_the_same_lengths(
        self, grid: Grid
    ) -> None:
        for start, end in build_segments(grid=grid, count=10):
            length = float(np.linalg.norm(end - start))
            cells, entries, exits = walk_segment_cells(
                grid=grid, start=tuple(start), end=tuple(end)
            )
            back_cells, back_entries, back_exits = walk_segment_cells(
                grid=grid, start=tuple(end), end=tuple(start)
            )
            assert cells.tolist() == back_cells[::-1].tolist()
            assert (length * entries).tolist() == pytest.approx(
                (length * (1.0 - back_exits[::-1])).tolist(), abs=1e-4
            )
            assert (length * exits).tolist() == pytest.approx(
                (length * (1.0 - back_entries[::-1])).tolist(), abs=1e-4
            )

    def test_a_warped_face_is_crossed_where_it_is_and_not_at_its_average_plane(self) -> None:
        # The corners of the face between these two cells are up to 33 ft off its average plane
        cells, entries, exits = walk_segment_cells(
            grid=load("dome"),
            start=(1929023.18978, 19511652.67876, 6916.76171),
            end=(1928990.29642, 19511344.49227, 6881.37610),
        )
        assert cells.tolist() == [532, 132]
        assert exits.tolist() == pytest.approx([0.17719, 0.32500], abs=1e-4)
        assert entries.tolist() == pytest.approx([0.0, 0.17719], abs=1e-4)
