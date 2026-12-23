"""Tests for the derivatives of undersaturated properties with respect to `Rs` and `Rv`."""

import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.types import UnitSystem
from tests.factories import SPE1_DECK, SPE3_DECK


def load_tables(deck, *, phase: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(
            DeckFile(deck, encoding="utf-8", unit_system=UnitSystem.FIELD), temperature=200.0
        )
    return getattr(case.model.fluid.pvt.region(1).tables, phase)


def without_analytic(table):
    """A copy of the table's lookup state that differences every derivative."""
    saved = table._third_derivative_interpolatants
    table._third_derivative_interpolatants = {}
    return saved


def undersaturated_states(table, axis, *, count: int = 60):
    """Random states away from the knots of the state axis, at pressures above the saturation."""
    random = np.random.default_rng(3)
    pressures = np.asarray(table._data.pressures)
    temperatures = np.asarray(table._data.temperatures)
    middles = 0.5 * (axis[:-1] + axis[1:])
    state = random.choice(middles, count) * random.uniform(0.9, 1.1, count)
    pressure = random.uniform(pressures[len(pressures) // 2], pressures[-1], count)
    temperature = np.full(count, float(temperatures[0]))
    return pressure, temperature, state


@pytest.mark.integration
class TestOilStateDerivatives:
    @pytest.fixture(scope="class")
    def oil(self):
        return load_tables(SPE1_DECK, phase="oil")

    @pytest.mark.parametrize("name", ["db_drs", "dμ_drs", "dρ_drs"])
    def test_the_exact_derivative_equals_the_difference_of_the_value(self, oil, name) -> None:
        axis = np.asarray(oil._data.solution_gas_to_oil_ratios)
        pressure, temperature, state = undersaturated_states(oil, axis)
        regime = np.zeros(pressure.shape, dtype=np.bool_)

        exact = getattr(oil, name)(pressure, temperature, state, saturated=regime)
        saved = without_analytic(oil)
        try:
            differenced = getattr(oil, name)(pressure, temperature, state, saturated=regime)
        finally:
            oil._third_derivative_interpolatants = saved

        assert not np.array_equal(exact, differenced)  # the exact path ran
        np.testing.assert_allclose(
            exact, differenced, rtol=1e-5, atol=1e-6 * np.nanmax(np.abs(differenced))
        )

    def test_a_saturated_cell_has_no_derivative(self, oil) -> None:
        axis = np.asarray(oil._data.solution_gas_to_oil_ratios)
        pressure, temperature, state = undersaturated_states(oil, axis, count=4)
        regime = np.array([True, False, True, False])

        result = oil.db_drs(pressure, temperature, state, saturated=regime)

        assert np.isnan(result[regime]).all()
        assert np.isfinite(result[~regime]).all()


@pytest.mark.integration
class TestGasStateDerivatives:
    @pytest.fixture(scope="class")
    def gas(self):
        return load_tables(SPE3_DECK, phase="gas")

    @pytest.mark.parametrize("name", ["db_drv", "dμ_drv", "dρ_drv"])
    def test_the_exact_derivative_equals_the_difference_of_the_value(self, gas, name) -> None:
        axis = np.asarray(gas._data.vaporized_oil_ratios)
        pressure, temperature, state = undersaturated_states(gas, axis)
        regime = np.zeros(pressure.shape, dtype=np.bool_)

        exact = getattr(gas, name)(pressure, temperature, state, saturated=regime)
        saved = without_analytic(gas)
        try:
            differenced = getattr(gas, name)(pressure, temperature, state, saturated=regime)
        finally:
            gas._third_derivative_interpolatants = saved

        assert not np.array_equal(exact, differenced)  # the exact path ran
        np.testing.assert_allclose(
            exact, differenced, rtol=1e-5, atol=1e-6 * np.nanmax(np.abs(differenced))
        )
