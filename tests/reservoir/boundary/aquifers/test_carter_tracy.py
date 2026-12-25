"""Tests for the dimensionless pressure functions and the recursion of `CarterTracyAquifer`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.reservoir.boundary.aquifers import CarterTracyAquifer
from bores.reservoir.boundary.aquifers import carter_tracy as ct
from bores.reservoir.boundary.aquifers.carter_tracy import AquiferInfluenceTable
from bores.types import Number

NO_TABLE = np.empty(0)


def make_bounded(*, radius_ratio: float) -> CarterTracyAquifer:
    return CarterTracyAquifer(
        initial_pressure=4000.0,
        aquifer_constant=1.0,
        dimensionless_time_scale=1.0,
        bounded_aquifer=True,
        dimensionless_radius_ratio=radius_ratio,
    )


def central_slope(function, time: float) -> float:
    step = 1e-5 * time
    return (function(time + step) - function(time - step)) / (2.0 * step)


class TestInfiniteAquifer:
    """The published polynomial fit and the large-time expansion join into one function."""

    @pytest.mark.parametrize("time", [1.0, 10.0, 100.0, 150.0, 250.0, 1000.0, 5000.0])
    def test_the_derivative_is_the_slope_of_the_pressure(self, time: float) -> None:
        # The derivative below a dimensionless time of 200 is a fit of its own, under a percent
        # from the slope of the pressure fit
        expected = central_slope(ct.compute_infinite_dimensionless_pressure, time)
        actual = ct.compute_infinite_dimensionless_pressure_derivative(time)
        assert actual == pytest.approx(expected, rel=1e-2)

    def test_the_pressure_is_continuous_where_the_expansion_takes_over(self) -> None:
        below = ct.compute_infinite_dimensionless_pressure(200.0)
        above = ct.compute_infinite_dimensionless_pressure(200.0 * (1.0 + 1e-9))
        assert above == pytest.approx(below, rel=1e-3)

    def test_no_time_has_no_pressure(self) -> None:
        assert ct.compute_infinite_dimensionless_pressure(0.0) == 0.0
        assert ct.compute_infinite_dimensionless_pressure_derivative(0.0) == 0.0


class TestBoundedAquifer:
    """The series of a finite aquifer, from the time it replaces the infinite function."""

    @pytest.mark.parametrize("radius_ratio", [3.0, 5.0, 10.0])
    def test_the_pressure_continues_the_infinite_one_at_the_switch(
        self, radius_ratio: float
    ) -> None:
        aquifer = make_bounded(radius_ratio=radius_ratio)
        switch = ct.compute_bounded_aquifer_threshold(radius_ratio)
        finite = ct.compute_finite_dimensionless_pressure(
            switch,
            aquifer.bessel_roots,
            aquifer.pd_coefficients,
            aquifer.linear_coefficient,
            aquifer.constant_coefficient,
        )
        infinite = ct.compute_infinite_dimensionless_pressure(switch)
        assert finite == pytest.approx(infinite, rel=1e-3)

    @pytest.mark.parametrize("radius_ratio", [3.0, 5.0, 10.0])
    @pytest.mark.parametrize("multiple", [1.5, 5.0, 20.0])
    def test_the_derivative_is_the_slope_of_the_pressure(
        self, radius_ratio: float, multiple: float
    ) -> None:
        aquifer = make_bounded(radius_ratio=radius_ratio)
        time = multiple * ct.compute_bounded_aquifer_threshold(radius_ratio)

        def pressure(at: float) -> float:
            return ct.compute_finite_dimensionless_pressure(
                at,
                aquifer.bessel_roots,
                aquifer.pd_coefficients,
                aquifer.linear_coefficient,
                aquifer.constant_coefficient,
            )

        derivative = ct.compute_finite_dimensionless_pressure_derivative(
            time, aquifer.bessel_roots, aquifer.pd_prime_coefficients, aquifer.linear_coefficient
        )
        assert derivative == pytest.approx(central_slope(pressure, time), rel=1e-6)

    @pytest.mark.parametrize("radius_ratio", [3.0, 5.0, 10.0])
    def test_a_constant_pressure_drop_brings_in_what_the_aquifer_holds_and_no_more(
        self, radius_ratio: float
    ) -> None:
        aquifer = make_bounded(radius_ratio=radius_ratio)
        influx, previous_time = 0.0, 0.0
        for step in range(1, 201):
            time = 5.0 * step
            influx, _ = ct.compute_incremental_influx(
                previous_cumulative_influx=influx,
                previous_dimensionless_time=previous_time,
                current_dimensionless_time=time,
                current_pressure_drop=1.0,
                aquifer_constant=1.0,
                bounded=True,
                dimensionless_radius_ratio=radius_ratio,
                betas=aquifer.bessel_roots,
                pd_coefficients=aquifer.pd_coefficients,
                pd_prime_coefficients=aquifer.pd_prime_coefficients,
                linear_coefficient=aquifer.linear_coefficient,
                constant_coefficient=aquifer.constant_coefficient,
                influence_times=NO_TABLE,
                influence_pressures=NO_TABLE,
            )
            previous_time = time
        assert influx == pytest.approx((radius_ratio**2 - 1.0) / 2.0, rel=1e-4)


class TestRecursionDerivative:
    """The derivative the Jacobian uses is the slope of the recursion in the pressure drop."""

    @pytest.mark.parametrize("kind", ["infinite", "bounded", "table"])
    def test_it_matches_a_difference_of_the_influx(self, kind: str) -> None:
        aquifer = make_bounded(radius_ratio=5.0)
        table = (
            ct.AquiferInfluenceTable(
                times=np.array([0.0, 1.0, 10.0]), pressures=np.array([0.0, 0.8, 2.0])
            )
            if kind == "table"
            else None
        )

        def influx(drop: float) -> tuple[float, float]:
            return ct.compute_incremental_influx(
                previous_cumulative_influx=3.0,
                previous_dimensionless_time=1.5,
                current_dimensionless_time=3.5,
                current_pressure_drop=drop,
                aquifer_constant=40.0,
                bounded=kind == "bounded",
                dimensionless_radius_ratio=5.0,
                betas=aquifer.bessel_roots,
                pd_coefficients=aquifer.pd_coefficients,
                pd_prime_coefficients=aquifer.pd_prime_coefficients,
                linear_coefficient=aquifer.linear_coefficient,
                constant_coefficient=aquifer.constant_coefficient,
                influence_times=table.times if table else NO_TABLE,
                influence_pressures=table.pressures if table else NO_TABLE,
            )

        slope = (influx(10.5)[0] - influx(9.5)[0]) / 1.0
        assert influx(10.0)[1] == pytest.approx(slope, rel=1e-9)


class TestParameters:
    """A Carter-Tracy aquifer must have a constant, a pressure and an influence table that make sense."""

    @pytest.mark.parametrize("value", [0.0, -3.0, np.nan])
    def test_a_calibrated_constant_that_is_not_positive_is_refused(self, value: Number) -> None:
        with pytest.raises(ValidationError, match="aquifer_constant"):
            CarterTracyAquifer(
                initial_pressure=4000.0, aquifer_constant=value, dimensionless_time_scale=1.0
            )

    def test_an_initial_pressure_that_is_not_finite_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="initial_pressure"):
            CarterTracyAquifer(
                initial_pressure=np.nan, aquifer_constant=300.0, dimensionless_time_scale=1.0
            )

    def test_an_influence_table_whose_pressure_falls_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="pD"):
            AquiferInfluenceTable(
                times=np.array([0.1, 1.0, 10.0]), pressures=np.array([0.5, 1.2, 0.9])
            )


def stehfest_weights(terms: int) -> list[float]:
    """The weights of the Gaver-Stehfest inversion of a Laplace transform, for an even number of terms."""
    from math import factorial

    half = terms // 2
    weights = []
    for i in range(1, terms + 1):
        total = 0.0
        for k in range((i + 1) // 2, min(i, half) + 1):
            total += (
                k**half
                * factorial(2 * k)
                / (
                    factorial(half - k)
                    * factorial(k)
                    * factorial(k - 1)
                    * factorial(i - k)
                    * factorial(2 * k - i)
                )
            )
        weights.append((-1) ** (half + i) * total)
    return weights


def influence_function(time: float) -> float:
    """
    `W_D(tD)`, the dimensionless influx of an infinite radial aquifer held at a constant pressure
    drop, by numerical inversion of its Laplace transform `K1(sqrt(s)) / (s^1.5 K0(sqrt(s)))`
    (van Everdingen and Hurst, 1949), independent of the recursion under test.
    """
    from scipy.special import k0, k1

    weights = stehfest_weights(12)
    total = 0.0
    for i, weight in enumerate(weights, start=1):
        s = i * np.log(2.0) / time
        total += weight * k1(np.sqrt(s)) / (s**1.5 * k0(np.sqrt(s)))
    return float(total * np.log(2.0) / time)


def recursion_influx(times: np.ndarray, drops: np.ndarray) -> np.ndarray:
    """The cumulative influx of an infinite aquifer with unit constant, step by step."""
    influx, previous = 0.0, 0.0
    result = np.zeros(times.shape[0])
    for index, (time, drop) in enumerate(zip(times, drops, strict=True)):
        influx, _ = ct.compute_incremental_influx(
            previous_cumulative_influx=influx,
            previous_dimensionless_time=previous,
            current_dimensionless_time=time,
            current_pressure_drop=drop,
            aquifer_constant=1.0,
            bounded=False,
            dimensionless_radius_ratio=10.0,
            betas=NO_TABLE,
            pd_coefficients=NO_TABLE,
            pd_prime_coefficients=NO_TABLE,
            linear_coefficient=0.0,
            constant_coefficient=0.0,
            influence_times=NO_TABLE,
            influence_pressures=NO_TABLE,
        )
        previous = time
        result[index] = influx
    return result


class TestAgainstSuperposition:
    """The recursion against the exact superposition of the influence function, at six times."""

    def test_the_reference_function_matches_its_small_time_limit(self) -> None:
        # W_D = 2 sqrt(tD / pi) as tD goes to 0, and the exact value at 0.01 is 0.112. The
        # Gaver-Stehfest inversion is the weakest at small times, so it is checked loosely there
        assert influence_function(1e-3) == pytest.approx(2.0 * np.sqrt(1e-3 / np.pi), rel=6e-2)
        assert influence_function(0.01) == pytest.approx(0.112, rel=6e-2)
        assert influence_function(0.1) == pytest.approx(0.404, rel=5e-3)

    @pytest.mark.parametrize(
        "final_time, tolerance",
        [(0.1, 5e-2), (1.0, 5e-2), (10.0, 5e-2), (100.0, 2e-2), (1000.0, 2e-2), (10000.0, 2e-2)],
    )
    def test_a_constant_pressure_drop_is_within_the_fits_error(
        self, final_time: float, tolerance: float
    ) -> None:
        # Carter and Tracy's rational fit of the influence function is a few percent high for
        # tD of 0.1 to 10 (4.5%, 3.9% and 2.9% measured) and within 2% beyond
        times = np.geomspace(final_time / 400.0, final_time, 80)
        influx = recursion_influx(times, np.ones_like(times))
        assert influx[-1] == pytest.approx(influence_function(final_time), rel=tolerance)

    @pytest.mark.parametrize("final_time", [1.0, 100.0, 10000.0])
    def test_a_steadily_growing_drop_is_low_by_under_ten_percent(self, final_time: float) -> None:
        times = np.linspace(final_time / 400.0, final_time, 400)
        drops = times / final_time
        influx = recursion_influx(times, drops)[-1]
        # The exact influx is the sum of the increments of the drop, each acting from its own time
        steps = np.diff(np.concatenate([[0.0], drops]))
        starts = np.concatenate([[0.0], times[:-1]])
        exact = sum(
            step * influence_function(final_time - start)
            for step, start in zip(steps, starts, strict=True)
            if final_time - start > 0.0
        )
        assert influx < exact
        assert influx == pytest.approx(exact, rel=0.10)


class TestValidityWarning:
    """An infinite-acting aquifer is outside the limits of the recursion, and says so once."""

    def test_an_infinite_aquifer_warns_once_with_the_documented_error(self) -> None:
        with pytest.warns(UserWarning) as caught:
            CarterTracyAquifer(
                initial_pressure=4000.0, aquifer_constant=1.0, dimensionless_time_scale=1.0
            )
        messages = [str(item.message) for item in caught if "infinite-acting" in str(item.message)]
        assert len(messages) == 1
        assert f"{ct.INFINITE_AQUIFER_GROWING_DROP_ERROR:.0%}" in messages[0]

    def test_a_bounded_aquifer_does_not(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            make_bounded(radius_ratio=5.0)
