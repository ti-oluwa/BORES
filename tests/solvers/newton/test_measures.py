"""Tests for `bores.solvers.newton.measures`."""

import numpy as np
import pytest

from bores.solvers.newton.measures import largest_pressure_change, largest_saturation_change


class TestLargestPressureChange:
    def test_it_is_the_largest_change_of_the_first_column(self) -> None:
        generator = np.random.default_rng(seed=1)
        start = generator.normal(size=(500, 3))
        x = start + generator.normal(size=(500, 3))
        expected = np.abs(x[:, 0] - start[:, 0]).max()
        assert largest_pressure_change(x=x, start_x=start) == expected

    def test_a_change_that_is_not_a_number_is_reported_as_one(self) -> None:
        start = np.zeros((4, 2))
        x = start.copy()
        x[2, 0] = np.nan
        assert np.isnan(largest_pressure_change(x=x, start_x=start))


class TestLargestSaturationChange:
    def test_it_is_the_largest_of_the_water_gas_and_oil_changes(self) -> None:
        generator = np.random.default_rng(seed=2)
        start_water, start_gas = generator.uniform(0.0, 0.4, size=(2, 1000))
        water = start_water + generator.normal(scale=0.05, size=1000)
        gas = start_gas + generator.normal(scale=0.05, size=1000)
        dw, dg = water - start_water, gas - start_gas
        expected = max(np.abs(dw).max(), np.abs(dg).max(), np.abs(dw + dg).max())
        measured = largest_saturation_change(
            water=water, gas=gas, start_water=start_water, start_gas=start_gas
        )
        assert measured == pytest.approx(expected, rel=0.0, abs=0.0)

    def test_oil_can_be_the_phase_that_moves_most(self) -> None:
        zeros = np.zeros(3)
        measured = largest_saturation_change(
            water=np.array([0.0, 0.2, 0.0]),
            gas=np.array([0.0, 0.2, 0.0]),
            start_water=zeros,
            start_gas=zeros,
        )
        assert measured == pytest.approx(0.4)
