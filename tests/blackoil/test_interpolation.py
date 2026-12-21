"""
The cubic table interpolators must reproduce SciPy's shape-preserving cubic (PCHIP), stage by
stage, and their derivative must be the exact pressure derivative of the interpolated surface.
"""

import typing
from collections.abc import Callable

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from bores.blackoil.interpolation import (
    build_pchip_2d_derivative_interpolator,
    build_pchip_2d_interpolator,
    build_pchip_3d_derivative_interpolator,
    build_pchip_3d_interpolator,
)
from bores.errors import ValidationError
from bores.types import FloatArray, Number, OneDimension, ThreeDimensions, TwoDimensions

PRESSURES = np.linspace(500.0, 6000.0, 23)


def reference_2d(
    pressures: FloatArray[OneDimension],
    temperatures: FloatArray[OneDimension],
    table: FloatArray[TwoDimensions],
    pressure: Number,
    temperature: Number,
) -> Number:
    over_pressure = [
        PchipInterpolator(pressures, table[:, j], extrapolate=True)(pressure)
        for j in range(len(temperatures))
    ]
    return float(PchipInterpolator(temperatures, over_pressure, extrapolate=True)(temperature))


def reference_3d(
    pressures: FloatArray[OneDimension],
    temperatures: FloatArray[OneDimension],
    third: FloatArray[OneDimension],
    table: FloatArray[ThreeDimensions],
    pressure: Number,
    temperature: Number,
    third_value: Number,
) -> Number:
    over_third = []
    for j in range(len(temperatures)):
        over_pressure = [
            PchipInterpolator(pressures, table[:, j, k], extrapolate=True)(pressure)
            for k in range(len(third))
        ]
        over_third.append(
            float(PchipInterpolator(third, over_pressure, extrapolate=True)(third_value))
        )
    return float(PchipInterpolator(temperatures, over_third, extrapolate=True)(temperature))


def tables(
    kind: str, rng: np.random.Generator, n_temperatures: int, n_third: int | None = None
) -> (
    tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[ThreeDimensions]]
    | tuple[FloatArray[OneDimension], FloatArray[TwoDimensions]]
):
    """Smooth, kinked and non-monotone data, so every branch of the slope rule is used."""
    temperatures = np.linspace(150.0, 250.0, n_temperatures)
    pressure, temperature = np.meshgrid(PRESSURES, temperatures, indexing="ij")
    base = 1.1 * np.exp(-1.5e-5 * pressure) * (1 + 1e-3 * (temperature - 150.0))
    if kind == "kinked":
        base = base + 0.02 * np.maximum(pressure - 3000.0, 0.0) / 3000.0
    elif kind == "non_monotone":
        base = base + 0.05 * np.sin(pressure / 700.0 + temperature / 40.0)
    elif kind == "flat_runs":
        base = np.where(pressure < 2500.0, 1.0, base)
    if n_third is None:
        return temperatures, base
    third = np.linspace(20.0, 800.0, n_third)
    return (
        temperatures,
        third,
        base[:, :, None] * (1.0 + 4e-4 * third)[None, None, :]
        + rng.normal(
            0.0, 1e-3 if kind == "non_monotone" else 0.0, (len(PRESSURES), n_temperatures, n_third)
        ),
    )


QUERIES = np.array([
    [500.0, 150.0],
    [6000.0, 250.0],
    [1234.5, 173.0],
    [4321.0, 226.0],
    [3000.0, 200.0],
    [300.0, 140.0],
    [6500.0, 260.0],
    [2750.0, 150.0],
])
"""Inside the table, on its edges and nodes, and outside it, where the end cubics are continued."""


@pytest.mark.parametrize("kind", ["smooth", "kinked", "non_monotone", "flat_runs"])
@pytest.mark.parametrize("n_temperatures", [2, 3, 5])
def test_2d_values_match_scipy(kind: str, n_temperatures: int) -> None:
    temperatures, table = tables(kind, np.random.default_rng(0), n_temperatures)
    interpolate = build_pchip_2d_interpolator(PRESSURES, temperatures, table, np.float64)
    for pressure, temperature in QUERIES:
        assert float(interpolate(pressure, temperature)) == pytest.approx(
            reference_2d(PRESSURES, temperatures, table, pressure, temperature),
            rel=1e-12,
            abs=1e-12,
        )


@pytest.mark.parametrize("kind", ["smooth", "kinked", "non_monotone", "flat_runs"])
@pytest.mark.parametrize("n_third", [2, 3, 9])
def test_3d_values_match_scipy(kind: str, n_third: int) -> None:
    rng = np.random.default_rng(1)
    temperatures, third, table = tables(kind, rng, 4, n_third)
    interpolate = build_pchip_3d_interpolator(PRESSURES, temperatures, third, table, np.float64)
    points = np.column_stack([QUERIES, rng.uniform(0.0, 900.0, len(QUERIES))])
    for pressure, temperature, value in points:
        expected = reference_3d(
            PRESSURES, temperatures, third, table, pressure, temperature, value
        )
        assert float(interpolate(np.array([[pressure, temperature, value]]))[0]) == pytest.approx(
            expected, rel=1e-12, abs=1e-12
        )


def central_difference(
    function: Callable[..., typing.Any], pressure: Number, temperature: Number, step: Number = 1e-3
) -> Number:
    return (function(pressure + step, temperature) - function(pressure - step, temperature)) / (
        2 * step
    )


@pytest.mark.parametrize("kind", ["smooth", "kinked", "non_monotone", "flat_runs"])
def test_2d_derivative_is_the_slope_of_the_interpolated_surface(kind: str) -> None:
    temperatures, table = tables(kind, np.random.default_rng(0), 5)
    value = build_pchip_2d_interpolator(PRESSURES, temperatures, table, np.float64)
    derivative = build_pchip_2d_derivative_interpolator(PRESSURES, temperatures, table, np.float64)
    # Away from nodes, where the surface is smooth enough for a difference to be a fair reference
    for pressure, temperature in [
        (1234.5, 173.0),
        (4321.0, 226.0),
        (3333.3, 161.0),
        (5777.7, 244.0),
    ]:
        expected = central_difference(value, pressure, temperature)
        assert float(derivative(pressure, temperature)) == pytest.approx(
            expected, rel=1e-6, abs=1e-12
        )


@pytest.mark.parametrize("kind", ["smooth", "kinked", "non_monotone"])
def test_3d_derivative_is_the_slope_of_the_interpolated_surface(kind: str) -> None:
    rng = np.random.default_rng(2)
    temperatures, third, table = tables(kind, rng, 5, 9)
    value = build_pchip_3d_interpolator(PRESSURES, temperatures, third, table, np.float64)
    derivative = build_pchip_3d_derivative_interpolator(
        PRESSURES, temperatures, third, table, np.float64
    )
    for pressure, temperature, quantity in [
        (1234.5, 173.0, 333.0),
        (4321.0, 226.0, 71.0),
        (3333.3, 161.0, 590.0),
    ]:
        step = 1e-3
        expected = (
            value(np.array([[pressure + step, temperature, quantity]]))
            - value(np.array([[pressure - step, temperature, quantity]]))
        )[0] / (2 * step)
        assert float(
            derivative(np.array([[pressure, temperature, quantity]]))[0]
        ) == pytest.approx(expected, rel=1e-6, abs=1e-12)


def test_results_take_the_shape_of_the_query_and_the_requested_dtype() -> None:
    temperatures, table = tables("smooth", np.random.default_rng(0), 5)
    interpolate = build_pchip_2d_interpolator(PRESSURES, temperatures, table, np.float32)
    pressure = np.full((3, 4), 2000.0)
    result = interpolate(pressure, np.full((3, 4), 190.0))
    assert result.shape == (3, 4) and result.dtype == np.float32
    assert np.shape(interpolate(2000.0, 190.0)) == ()
    assert interpolate(np.array([2000.0, 3000.0]), 190.0).shape == (2,)


def test_axes_must_be_increasing_and_the_table_must_fit_them() -> None:
    temperatures, table = tables("smooth", np.random.default_rng(0), 5)
    with pytest.raises(ValidationError, match="strictly increasing"):
        build_pchip_2d_interpolator(PRESSURES[::-1], temperatures, table, np.float64)
    with pytest.raises(ValidationError, match="at least two"):
        build_pchip_2d_interpolator(PRESSURES, temperatures[:1], table[:, :1], np.float64)
    with pytest.raises(ValidationError, match="shape"):
        build_pchip_2d_interpolator(PRESSURES, temperatures, table[:, :3], np.float64)


class TestCubicRuns:
    def test_a_large_query_gives_what_the_same_points_in_small_runs_give(self) -> None:
        from bores.blackoil.interpolation import PARALLEL_THRESHOLD

        rng = np.random.default_rng(3)
        temperatures = np.array([60.0, 120.0, 200.0, 300.0])
        table = np.cumsum(rng.uniform(0.1, 1.0, (PRESSURES.size, temperatures.size)), axis=0)
        value = build_pchip_2d_interpolator(PRESSURES, temperatures, table, np.float64)
        derivative = build_pchip_2d_derivative_interpolator(
            PRESSURES, temperatures, table, np.float64
        )
        count = PARALLEL_THRESHOLD + 33
        pressure = rng.uniform(0.0, 5000.0, count)
        temperature = rng.uniform(0.0, 400.0, count)
        for function in (value, derivative):
            whole = function(pressure, temperature)
            parts = np.concatenate([
                function(pressure[i : i + 200], temperature[i : i + 200])
                for i in range(0, count, 200)
            ])
            np.testing.assert_array_equal(whole, parts)

    def test_the_value_does_not_depend_on_the_derivative_being_computed(self) -> None:
        rng = np.random.default_rng(4)
        temperatures = np.array([60.0, 120.0, 200.0])
        thirds = np.array([0.0, 1.0, 3.0])
        table = np.cumsum(
            rng.uniform(0.1, 1.0, (PRESSURES.size, temperatures.size, thirds.size)), axis=0
        )
        points = np.column_stack([
            rng.uniform(0.0, 5000.0, 50),
            rng.uniform(40.0, 250.0, 50),
            rng.uniform(-1.0, 4.0, 50),
        ])
        value = build_pchip_3d_interpolator(PRESSURES, temperatures, thirds, table, np.float64)
        derivative = build_pchip_3d_derivative_interpolator(
            PRESSURES, temperatures, thirds, table, np.float64
        )
        step = 1e-5
        shift = np.array([step, 0.0, 0.0])
        numerical = (value(points + shift) - value(points - shift)) / (2 * step)
        np.testing.assert_allclose(derivative(points), numerical, rtol=1e-6, atol=1e-9)


class TestCubicCurve:
    KNOTS = np.array([14.7, 200.0, 800.0, 1500.0, 3000.0, 5000.0, 8000.0])
    VALUES = np.array([1.0, 4.0, 30.0, 90.0, 400.0, 900.0, 2500.0])

    def test_value_and_slope_match_scipy_pchip(self) -> None:
        from scipy.interpolate import PchipInterpolator

        from bores.blackoil.interpolation import CubicCurve

        reference = PchipInterpolator(self.KNOTS, self.VALUES)
        queries = np.random.default_rng(1).uniform(14.7, 8000.0, 400)
        value = CubicCurve(self.KNOTS, self.VALUES)
        slope = CubicCurve(self.KNOTS, self.VALUES, derivative=True)
        np.testing.assert_allclose(value(queries), reference(queries), rtol=1e-12)
        np.testing.assert_allclose(slope(queries), reference.derivative(1)(queries), rtol=1e-11)

    def test_a_flat_stretch_in_the_data_stays_flat(self) -> None:
        from bores.blackoil.interpolation import CubicCurve

        values = np.array([1.0, 2.0, 2.0, 2.0, 5.0, 6.0, 7.0])
        value = CubicCurve(self.KNOTS, values)
        between = np.linspace(200.0, 1500.0, 50)
        np.testing.assert_allclose(value(between), 2.0, rtol=1e-12)

    def test_the_inverse_returns_the_position_of_a_value(self) -> None:
        from bores.blackoil.interpolation import (
            CubicCurve,
            build_pchip_1d_inverse,
        )

        value = CubicCurve(self.KNOTS, self.VALUES)
        inverse = build_pchip_1d_inverse(self.KNOTS, self.VALUES)
        positions = np.random.default_rng(2).uniform(14.7, 8000.0, 500)
        np.testing.assert_allclose(inverse(value(positions)), positions, rtol=1e-9)

    def test_the_inverse_of_a_value_beyond_the_data_is_the_nearest_knot(self) -> None:
        from bores.blackoil.interpolation import build_pchip_1d_inverse

        inverse = build_pchip_1d_inverse(self.KNOTS, self.VALUES)
        np.testing.assert_array_equal(inverse(np.array([-5.0, 1e9])), [14.7, 8000.0])

    def test_data_that_decreases_cannot_be_inverted(self) -> None:
        from bores.blackoil.interpolation import build_pchip_1d_inverse
        from bores.errors import ValidationError

        with pytest.raises(ValidationError, match="not decrease"):
            build_pchip_1d_inverse(self.KNOTS, self.VALUES[::-1])


class TestBoundedCurve:
    KNOTS = np.array([0.2, 0.4, 0.6, 0.9])
    VALUES = np.array([0.0, 0.1, 0.4, 1.0])

    def test_outside_the_knots_the_value_is_the_end_value_and_the_slope_is_zero(self) -> None:
        from bores.blackoil.interpolation import CubicCurve

        outside = np.array([-1.0, 0.1, 0.95, 5.0])
        value = CubicCurve(self.KNOTS, self.VALUES, bounded=True)
        slope = CubicCurve(self.KNOTS, self.VALUES, derivative=True, bounded=True)
        np.testing.assert_array_equal(value(outside), [0.0, 0.0, 1.0, 1.0])
        np.testing.assert_array_equal(slope(outside), np.zeros(4))

    def test_inside_the_knots_it_is_the_unbounded_curve(self) -> None:
        from bores.blackoil.interpolation import CubicCurve

        inside = np.linspace(0.2, 0.9, 50)
        for derivative in (False, True):
            bounded = CubicCurve(self.KNOTS, self.VALUES, derivative=derivative, bounded=True)
            free = CubicCurve(self.KNOTS, self.VALUES, derivative=derivative)
            np.testing.assert_array_equal(bounded(inside), free(inside))

    def test_an_unbounded_curve_continues_past_the_knots(self) -> None:
        from bores.blackoil.interpolation import CubicCurve

        assert CubicCurve(self.KNOTS, self.VALUES)(np.array([1.2]))[0] > 1.0
