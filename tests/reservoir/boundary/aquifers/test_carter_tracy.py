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
