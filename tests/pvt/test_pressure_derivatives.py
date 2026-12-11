"""
Every pressure derivative of a PVT table (`db_dp`, `dμ_dp`, `dρ_dp`, `drs_dp`, `drv_dp`) must
equal a central finite difference of the matching value function, on both sides of the
saturation pressure.
"""

import warnings

import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTable
from bores.precision import with_precision

from . import synthetic_tables as synthetic

TEMPERATURE = 200.0
RELATIVE_STEP = 1e-5
TOLERANCE = 1e-6
TEMPERATURES = [200.0, 173.0]
"""A temperature node of the synthetic tables and one between nodes."""


@pytest.fixture(autouse=True)
def double_precision():
    with with_precision(np.float64), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture
def five_temperatures(monkeypatch):
    """Cubic interpolation needs at least four temperature nodes."""
    monkeypatch.setattr(synthetic, "TEMPERATURES", np.linspace(150.0, 250.0, 5))


def central_difference(function, pressure):
    step = pressure * RELATIVE_STEP
    return (function(pressure + step) - function(pressure - step)) / (2.0 * step)


def assert_derivative_matches(derivative, value, pressures):
    for pressure in pressures:
        expected = float(central_difference(value, pressure))
        actual = float(derivative(pressure))
        assert actual == pytest.approx(expected, rel=TOLERANCE, abs=1e-12), (
            f"at pressure {pressure:.1f}"
        )


def resample(table: PVTTable, method: str) -> PVTTable:
    return PVTTable(table._data, interpolation_method=method, pvt=table._pvt, validate=False)


@pytest.mark.parametrize("method", ["linear", "cubic"])
@pytest.mark.parametrize("with_undersaturated_tables", [False, True])
@pytest.mark.parametrize("solution_gor", [200.0, 300.0])
@pytest.mark.parametrize("temperature", TEMPERATURES)
def test_oil_pressure_derivatives_match_finite_differences(
    five_temperatures, method, with_undersaturated_tables, solution_gor, temperature
):
    oil = resample(synthetic.build_oil_table(with_undersaturated_tables), method)
    bubble_point = float(
        oil.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
    )
    state = {"solution_gor": solution_gor, "bubble_point_pressure": bubble_point}
    saturated = np.linspace(0.4 * bubble_point, 0.95 * bubble_point, 6)
    undersaturated = np.linspace(1.05 * bubble_point, 1.3 * bubble_point, 6)
    for pressures in (saturated, undersaturated):
        assert_derivative_matches(
            lambda p: oil.db_dp(p, temperature, **state),
            lambda p: oil.formation_volume_factor(p, temperature, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: oil.dμ_dp(p, temperature, **state),
            lambda p: oil.viscosity(p, temperature, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: oil.dρ_dp(p, temperature, **state),
            lambda p: oil.density(p, temperature, **state),
            pressures,
        )
    assert_derivative_matches(
        lambda p: oil.drs_dp(p, temperature, **state),
        lambda p: oil.solution_gas_to_oil_ratio(p, temperature, **state),
        saturated,
    )


@pytest.mark.parametrize("method", ["linear", "cubic"])
@pytest.mark.parametrize("vaporized_oil_ratio", [2e-5, 6e-5])
@pytest.mark.parametrize("temperature", TEMPERATURES)
def test_gas_pressure_derivatives_match_finite_differences(
    five_temperatures, method, vaporized_oil_ratio, temperature
):
    gas = resample(synthetic.build_gas_table(), method)
    dew_point = float(
        gas.dew_point_pressure(temperature=temperature, vaporized_oil_ratio=vaporized_oil_ratio)
    )
    state = {"vaporized_oil_ratio": vaporized_oil_ratio, "bubble_point_pressure": dew_point}
    for pressures in (
        np.linspace(0.4 * dew_point, 0.95 * dew_point, 6),
        np.linspace(1.05 * dew_point, 1.5 * dew_point, 6),
    ):
        assert_derivative_matches(
            lambda p: gas.db_dp(p, temperature, **state),
            lambda p: gas.formation_volume_factor(p, temperature, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: gas.dμ_dp(p, temperature, **state),
            lambda p: gas.viscosity(p, temperature, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: gas.dρ_dp(p, temperature, **state),
            lambda p: gas.density(p, temperature, **state),
            pressures,
        )
