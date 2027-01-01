"""Tests for the multilinear interpolation kernels of `bores.blackoil.interpolation`."""

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator, interp1d

from bores.blackoil.interpolation import (
    PARALLEL_THRESHOLD,
    build_linear_2d_interpolator,
    build_linear_3d_interpolator,
)
from bores.errors import ValidationError

PRESSURES = np.array([14.7, 500.0, 1200.0, 2500.0, 4000.0])
TEMPERATURES = np.array([60.0, 120.0, 200.0, 300.0])
THIRDS = np.array([0.0, 50_000.0, 150_000.0])


def make_table(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.5, 2.0, size=shape)


def spread_queries(knots: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Queries inside, on, and well outside the knots, so every branch is hit."""
    span = knots[-1] - knots[0]
    inside = np.random.default_rng(seed).uniform(knots[0], knots[-1], count)
    outside = np.array([knots[0] - 0.3 * span, knots[-1] + 0.3 * span, knots[0] - 10 * span])
    return np.concatenate([inside, knots, 0.5 * (knots[1:] + knots[:-1]), outside])


def reference_2d_slope(table: np.ndarray, pressure: np.ndarray, temperature: np.ndarray):
    """What the per-pressure-interval `interp1d` blend of the bilinear slopes gave."""
    column_slopes = np.diff(table, axis=0) / np.diff(PRESSURES)[:, np.newaxis]
    out = np.empty(pressure.shape)
    for index, (p, t) in enumerate(zip(pressure, temperature, strict=True)):
        cell = np.clip(np.searchsorted(PRESSURES, p, side="right") - 1, 0, len(PRESSURES) - 2)
        blend = interp1d(
            TEMPERATURES,
            column_slopes[cell],
            bounds_error=False,
            fill_value=(column_slopes[cell, 0], column_slopes[cell, -1]),
        )
        out[index] = 0.0 if (p < PRESSURES[0] or p > PRESSURES[-1]) else float(blend(t))
    return out


class TestBilinear:
    @pytest.fixture(scope="class")
    def queries(self) -> tuple[np.ndarray, np.ndarray]:
        p = spread_queries(PRESSURES, 200, seed=1)
        t = spread_queries(TEMPERATURES, 200, seed=2)
        size = min(p.size, t.size)
        return p[:size], t[:size]

    def test_values_equal_the_spline_everywhere_including_outside_the_knots(self, queries) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size)
        reference = RectBivariateSpline(PRESSURES, TEMPERATURES, table, kx=1, ky=1).ev(*queries)
        found = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table)(*queries)
        np.testing.assert_allclose(found, reference, rtol=1e-13, atol=1e-13)

    def test_slopes_equal_the_blend_of_the_interval_slopes(self, queries) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, seed=3)
        found = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table, derivative=True)(
            *queries
        )
        np.testing.assert_allclose(
            found, reference_2d_slope(table, *queries), rtol=1e-12, atol=1e-12
        )

    def test_a_reciprocal_table_gives_b_and_its_slope_from_one_over_b(self, queries) -> None:
        inverse = make_table(PRESSURES.size, TEMPERATURES.size, seed=4)
        value = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, inverse)(*queries)
        slope = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, inverse, derivative=True)(
            *queries
        )
        np.testing.assert_allclose(
            build_linear_2d_interpolator(PRESSURES, TEMPERATURES, inverse, reciprocal=True)(
                *queries
            ),
            1.0 / value,
            rtol=1e-13,
        )
        np.testing.assert_allclose(
            build_linear_2d_interpolator(
                PRESSURES, TEMPERATURES, inverse, reciprocal=True, derivative=True
            )(*queries),
            -slope / (value * value),
            rtol=1e-12,
            atol=1e-14,
        )

    def test_the_slope_is_the_slope_of_the_value_between_knots(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, seed=5)
        value = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table)
        slope = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table, derivative=True)
        p = np.array([300.0, 900.0, 1800.0, 3100.0])
        t = np.array([90.0, 150.0, 250.0, 120.0])
        step = 1e-3
        numerical = (value(p + step, t) - value(p - step, t)) / (2 * step)
        np.testing.assert_allclose(slope(p, t), numerical, rtol=1e-8)

    def test_a_query_above_the_parallel_threshold_gives_what_a_small_one_gives(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, seed=6)
        interpolate = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table)
        rng = np.random.default_rng(7)
        count = PARALLEL_THRESHOLD + 17
        p = rng.uniform(0.0, 5000.0, count)
        t = rng.uniform(0.0, 400.0, count)
        big = interpolate(p, t)
        small = np.concatenate([
            interpolate(p[i : i + 100], t[i : i + 100]) for i in range(0, count, 100)
        ])
        np.testing.assert_array_equal(big, small)

    def test_scalars_arrays_and_broadcast_shapes_are_handled(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, seed=8)
        interpolate = build_linear_2d_interpolator(
            PRESSURES,
            TEMPERATURES,
            table,
        )
        assert interpolate(np.array([1000.0]), np.array([100.0])).shape == (1,)
        grid = interpolate(np.array([[500.0], [1000.0]]), np.array([[80.0, 160.0, 220.0]]))
        assert grid.shape == (2, 3)
        assert grid.dtype == np.float64

    def test_a_nan_coordinate_gives_nan(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size)
        out = build_linear_2d_interpolator(PRESSURES, TEMPERATURES, table)(
            np.array([np.nan, 1000.0]), np.array([100.0, np.nan])
        )
        assert np.isnan(out).all()

    @pytest.mark.parametrize(
        ("pressures", "temperatures", "shape"),
        [
            (PRESSURES[::-1], TEMPERATURES, (5, 4)),
            (PRESSURES, TEMPERATURES[:1], (5, 1)),
            (PRESSURES, TEMPERATURES, (5, 3)),
        ],
    )
    def test_unusable_axes_and_tables_are_refused(self, pressures, temperatures, shape) -> None:
        with pytest.raises(ValidationError):
            build_linear_2d_interpolator(pressures, temperatures, make_table(*shape))


class TestTrilinear:
    @pytest.fixture(scope="class")
    def points(self) -> np.ndarray:
        columns = [
            spread_queries(knots, 150, seed)[:150]
            for knots, seed in ((PRESSURES, 1), (TEMPERATURES, 2), (THIRDS, 3))
        ]
        return np.column_stack(columns)

    def test_values_equal_the_regular_grid_interpolator_with_extrapolation(self, points) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size)
        reference = RegularGridInterpolator(
            (PRESSURES, TEMPERATURES, THIRDS), table, bounds_error=False, fill_value=None
        )(points)
        found = build_linear_3d_interpolator(PRESSURES, TEMPERATURES, THIRDS, table)(points)
        np.testing.assert_allclose(found, reference, rtol=1e-13, atol=1e-13)

    def test_slopes_equal_the_blended_interval_slopes(self, points) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=9)
        column_slopes = np.diff(table, axis=0) / np.diff(PRESSURES)[:, None, None]
        reference = np.empty(len(points))
        for index, (p, t, s) in enumerate(points):
            cell = np.clip(np.searchsorted(PRESSURES, p, side="right") - 1, 0, len(PRESSURES) - 2)
            reference[index] = RegularGridInterpolator(
                (TEMPERATURES, THIRDS),
                column_slopes[cell],
                bounds_error=False,
                fill_value=None,
            )([[t, s]])[0]
        found = build_linear_3d_interpolator(
            PRESSURES, TEMPERATURES, THIRDS, table, derivative=True
        )(points)
        np.testing.assert_allclose(found, reference, rtol=1e-12, atol=1e-12)

    def test_a_reciprocal_table_gives_b_and_its_slope(self, points) -> None:
        inverse = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=10)
        args = (PRESSURES, TEMPERATURES, THIRDS, inverse)
        value = build_linear_3d_interpolator(*args)(points)
        slope = build_linear_3d_interpolator(*args, derivative=True)(points)
        np.testing.assert_allclose(
            build_linear_3d_interpolator(*args, reciprocal=True)(points), 1.0 / value, rtol=1e-13
        )
        np.testing.assert_allclose(
            build_linear_3d_interpolator(*args, reciprocal=True, derivative=True)(points),
            -slope / (value * value),
            rtol=1e-12,
            atol=1e-14,
        )

    def test_a_query_above_the_parallel_threshold_gives_what_a_small_one_gives(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=11)
        interpolate = build_linear_3d_interpolator(PRESSURES, TEMPERATURES, THIRDS, table)
        rng = np.random.default_rng(12)
        count = PARALLEL_THRESHOLD + 5
        points = np.column_stack([
            rng.uniform(0.0, 5000.0, count),
            rng.uniform(0.0, 400.0, count),
            rng.uniform(0.0, 200_000.0, count),
        ])
        np.testing.assert_array_equal(
            interpolate(points),
            np.concatenate([interpolate(points[i : i + 64]) for i in range(0, count, 64)]),
        )


class TestThirdAxisSlope:
    """The slope along the third axis is that of the value the table returns."""

    @pytest.mark.parametrize("reciprocal", [False, True])
    def test_it_equals_the_slope_of_the_value_inside_each_third_axis_interval(
        self, reciprocal: bool
    ) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=11) + 3.0
        value = build_linear_3d_interpolator(
            PRESSURES, TEMPERATURES, THIRDS, table, reciprocal=reciprocal
        )
        slope = build_linear_3d_interpolator(
            PRESSURES,
            TEMPERATURES,
            THIRDS,
            table,
            reciprocal=reciprocal,
            derivative=True,
            along_third=True,
        )
        random = np.random.default_rng(7)
        # Away from the third-axis knots, where the value is linear in the third coordinate
        middles = 0.5 * (THIRDS[:-1] + THIRDS[1:])
        points = np.column_stack([
            random.uniform(PRESSURES[0], PRESSURES[-1], 200),
            random.uniform(TEMPERATURES[0], TEMPERATURES[-1], 200),
            random.choice(middles, 200),
        ])
        step = 1e-6 * (THIRDS[-1] - THIRDS[0])
        shift = np.array([0.0, 0.0, step])
        numerical = (value(points + shift) - value(points - shift)) / (2.0 * step)
        np.testing.assert_allclose(slope(points), numerical, rtol=1e-6)

    def test_the_slope_beyond_the_last_knot_is_that_of_the_last_interval(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=12)
        slope = build_linear_3d_interpolator(
            PRESSURES, TEMPERATURES, THIRDS, table, derivative=True, along_third=True
        )
        inside = np.array([[PRESSURES[1], TEMPERATURES[1], 0.5 * (THIRDS[-2] + THIRDS[-1])]])
        outside = np.array([[PRESSURES[1], TEMPERATURES[1], THIRDS[-1] + 10.0]])
        np.testing.assert_allclose(slope(outside), slope(inside), rtol=1e-12)

    def test_on_an_interior_knot_it_is_the_mean_of_the_two_intervals(self) -> None:
        table = make_table(PRESSURES.size, TEMPERATURES.size, THIRDS.size, seed=13)
        slope = build_linear_3d_interpolator(
            PRESSURES, TEMPERATURES, THIRDS, table, derivative=True, along_third=True
        )
        knot = THIRDS[2]
        eps = 1e-3 * (THIRDS[-1] - THIRDS[0])

        def at(third: float) -> np.ndarray:
            return slope(np.array([[PRESSURES[1] + 1.0, TEMPERATURES[1] + 1.0, third]]))

        np.testing.assert_allclose(at(knot), 0.5 * (at(knot - eps) + at(knot + eps)), rtol=1e-12)
