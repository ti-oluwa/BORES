"""Tests for `bores.grids.factories.seeds`."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from bores.errors import ValidationError
from bores.grids.factories.seeds import (
    make_hexagonal_seeds,
    make_radial_seeds,
    merge_seeds,
    refine_seeds_around_wells,
)
from bores.grids.factories.voronoi import make_voronoi_grid

BOX = (0.0, 1000.0, 0.0, 600.0)


class TestHexagonalSeeds:
    """The hexagonal background."""

    def test_nearest_neighbours_are_one_spacing_apart_and_points_are_inside(self) -> None:
        seeds = make_hexagonal_seeds(BOX, spacing=100.0)
        distances, _ = cKDTree(seeds).query(seeds, k=2)
        np.testing.assert_allclose(distances[:, 1], 100.0)
        assert (seeds.min(axis=0) >= 25.0).all()
        assert (seeds.max(axis=0) <= [975.0, 575.0]).all()

    def test_a_spacing_wider_than_the_box_gives_one_central_point(self) -> None:
        np.testing.assert_allclose(make_hexagonal_seeds(BOX, spacing=5000.0), [[500.0, 300.0]])

    @pytest.mark.parametrize(
        ("box", "spacing"), [(BOX, 0.0), ((0.0, 0.0, 0.0, 1.0), 1.0), ((0.0, 1.0), 1.0)]
    )
    def test_bad_input_is_refused(self, box: tuple[float, ...], spacing: float) -> None:
        with pytest.raises(ValidationError):
            make_hexagonal_seeds(box, spacing=spacing)


class TestRadialSeeds:
    """Rings around a point."""

    def test_ring_radii_grow_geometrically(self) -> None:
        seeds = make_radial_seeds(
            [10.0, 20.0], inner_radius=5.0, outer_radius=45.0, n_rings=3, n_sectors=6
        )
        radii = np.linalg.norm(seeds - [10.0, 20.0], axis=1)
        np.testing.assert_allclose(radii, [0.0, *[5.0] * 6, *[15.0] * 6, *[45.0] * 6])

    def test_an_outer_radius_inside_the_inner_one_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="outer_radius"):
            make_radial_seeds((0.0, 0.0), inner_radius=5.0, outer_radius=4.0)


class TestMergeSeeds:
    """Joining seed sets."""

    def test_earlier_points_win_over_close_later_ones(self) -> None:
        merged = merge_seeds(
            [[0.0, 0.0], [10.0, 0.0]], [[0.0, 0.0], [10.5, 0.0], [20.0, 0.0]], minimum_distance=1.0
        )
        np.testing.assert_array_equal(merged, [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])

    def test_a_dropped_point_does_not_drop_its_neighbours(self) -> None:
        chain = [[0.0, 0.0], [0.8, 0.0], [1.6, 0.0]]
        np.testing.assert_array_equal(
            merge_seeds(chain, minimum_distance=1.0), [[0.0, 0.0], [1.6, 0.0]]
        )


class TestRefineAroundWells:
    """Radial refinement of a background."""

    def test_each_well_gets_a_seed_in_a_small_cell(self) -> None:
        wells = np.array([[250.0, 300.0], [750.0, 300.0]])
        background = make_hexagonal_seeds(BOX, spacing=120.0)
        seeds = refine_seeds_around_wells(
            background, wells, inner_radius=10.0, outer_radius=100.0, bounding_box=BOX
        )
        np.testing.assert_array_equal(seeds[:2], wells)
        distances, _ = cKDTree(seeds).query(seeds, k=2)
        assert distances[:, 1].min() > 4.0
        grid = make_voronoi_grid(seeds, bounding_box=BOX, layer_thickness=1.0)
        assert grid.cell_volumes[0] < 0.05 * np.median(grid.cell_volumes)
        assert grid.cell_volumes.sum() == pytest.approx(1000.0 * 600.0)

    def test_overlapping_rings_do_not_crowd_points(self) -> None:
        seeds = refine_seeds_around_wells(
            make_hexagonal_seeds(BOX, spacing=120.0),
            [[450.0, 300.0], [520.0, 300.0]],
            inner_radius=10.0,
            outer_radius=100.0,
        )
        distances, _ = cKDTree(seeds).query(seeds, k=2)
        assert distances[:, 1].min() > 2.0

    def test_a_well_outside_the_box_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="inside"):
            refine_seeds_around_wells(
                [[10.0, 10.0]],
                [[-5.0, 10.0]],
                inner_radius=1.0,
                outer_radius=5.0,
                bounding_box=BOX,
            )
