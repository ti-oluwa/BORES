"""Tests of the rule that reads oil and gas viscosity between table rows."""

import itertools

import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTable
from tests.blackoil.pvt.synthetic_tables import (
    PRESSURES,
    RS_AXIS,
    RV_AXIS,
    TEMPERATURES,
    build_dead_oil_table,
    build_dry_gas_table,
    build_gas_table,
    build_oil_table,
)

TEMPERATURE = float(TEMPERATURES[1])


def quotient_rule(
    pressure: float,
    knots: np.ndarray,
    fvf: np.ndarray,
    viscosity: np.ndarray,
) -> float:
    """`μ` where `1/B` and `1/(B·μ)` are each linear between the rows."""
    inverse_fvf = np.interp(pressure, knots, 1.0 / fvf)
    inverse_product = np.interp(pressure, knots, 1.0 / (fvf * viscosity))
    return inverse_fvf / inverse_product


@pytest.mark.parametrize("build", [build_dead_oil_table, build_dry_gas_table])
class TestViscosityBetweenRows:
    def test_a_row_gives_its_own_viscosity(self, build) -> None:
        table = build()
        column = 1
        rows = np.asarray(table._data.viscosity_table)[:, column]
        read = table.viscosity(PRESSURES, np.full_like(PRESSURES, TEMPERATURE))
        np.testing.assert_allclose(read, rows, rtol=1e-12)

    def test_between_rows_it_is_the_ratio_of_the_linear_inverses(self, build) -> None:
        table = build()
        fvf = np.asarray(table._data.formation_volume_factor_table)[:, 1]
        viscosity = np.asarray(table._data.viscosity_table)[:, 1]
        pressures = np.array([0.5 * (low + high) for low, high in itertools.pairwise(PRESSURES)])
        pressures = np.concatenate([pressures, 0.2 * PRESSURES[:-1] + 0.8 * PRESSURES[1:]])
        expected = [quotient_rule(p, PRESSURES, fvf, viscosity) for p in pressures]
        read = table.viscosity(pressures, np.full_like(pressures, TEMPERATURE))
        np.testing.assert_allclose(read, expected, rtol=1e-12)

    def test_its_slope_matches_finite_differences(self, build) -> None:
        table = build()
        pressures = np.array([0.5 * (a + b) for a, b in itertools.pairwise(PRESSURES)])
        pressures = pressures[2:-2]
        step = 1e-3
        temperature = np.full_like(pressures, TEMPERATURE)
        slope = table.dμ_dp(pressures, temperature)
        difference = (
            table.viscosity(pressures + step, temperature)
            - table.viscosity(pressures - step, temperature)
        ) / (2.0 * step)
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-12)

    def test_outside_the_rows_it_holds_the_end_value(self, build) -> None:
        built = build()
        table = PVTTable(built._data, pvt=built._pvt, validate=False, pvt_extrapolation="hold")
        viscosity = np.asarray(table._data.viscosity_table)[:, 1]
        below = float(table.viscosity(PRESSURES[0] - 100.0, TEMPERATURE))
        above = float(table.viscosity(PRESSURES[-1] + 100.0, TEMPERATURE))
        assert below == pytest.approx(viscosity[0], rel=1e-12)
        assert above == pytest.approx(viscosity[-1], rel=1e-12)


class TestViscosityOfLiveOil:
    @pytest.fixture(scope="class")
    def oil(self):
        return build_oil_table(with_undersaturated_tables=True)

    def undersaturated_points(self, oil, count: int = 40):
        random = np.random.default_rng(7)
        middles = 0.5 * (RS_AXIS[:-1] + RS_AXIS[1:])
        state = random.choice(middles, count) * random.uniform(0.95, 1.05, count)
        pressure = random.uniform(PRESSURES[len(PRESSURES) // 2] + 7.0, PRESSURES[-1] - 7.0, count)
        return pressure, np.full(count, TEMPERATURE), state

    def test_the_pressure_slope_matches_finite_differences(self, oil) -> None:
        pressure, temperature, state = self.undersaturated_points(oil)
        regime = np.zeros(pressure.shape, dtype=np.bool_)
        step = 1e-3
        slope = oil.dμ_dp(pressure, temperature, solution_gor=state, saturated=regime)
        difference = (
            oil.viscosity(pressure + step, temperature, solution_gor=state, saturated=regime)
            - oil.viscosity(pressure - step, temperature, solution_gor=state, saturated=regime)
        ) / (2.0 * step)
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-12)

    def test_the_solution_ratio_slope_matches_finite_differences(self, oil) -> None:
        pressure, temperature, state = self.undersaturated_points(oil)
        regime = np.zeros(pressure.shape, dtype=np.bool_)
        step = 1e-4
        slope = oil.dμ_drs(pressure, temperature, state, saturated=regime)
        difference = (
            oil.viscosity(pressure, temperature, solution_gor=state + step, saturated=regime)
            - oil.viscosity(pressure, temperature, solution_gor=state - step, saturated=regime)
        ) / (2.0 * step)
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-12)


class TestViscosityOfWetGas:
    @pytest.fixture(scope="class")
    def gas(self):
        return build_gas_table()

    def points(self, count: int = 40):
        random = np.random.default_rng(11)
        middles = 0.5 * (RV_AXIS[:-1] + RV_AXIS[1:])
        state = random.choice(middles, count) * random.uniform(0.95, 1.05, count)
        pressure = random.uniform(PRESSURES[len(PRESSURES) // 2] + 7.0, PRESSURES[-1] - 7.0, count)
        return pressure, np.full(count, TEMPERATURE), state

    def test_the_pressure_slope_matches_finite_differences(self, gas) -> None:
        pressure, temperature, state = self.points()
        regime = np.zeros(pressure.shape, dtype=np.bool_)
        step = 1e-3
        slope = gas.dμ_dp(pressure, temperature, vaporized_oil_ratio=state, saturated=regime)
        difference = (
            gas.viscosity(
                pressure + step, temperature, vaporized_oil_ratio=state, saturated=regime
            )
            - gas.viscosity(
                pressure - step, temperature, vaporized_oil_ratio=state, saturated=regime
            )
        ) / (2.0 * step)
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-12)
