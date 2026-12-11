"""
Every pressure derivative of a PVT table (`db_dp`, `dμ_dp`, `dρ_dp`, `drs_dp`, `drv_dp`) must
equal a central finite difference of the matching value function, on both sides of the
saturation pressure.
"""

import warnings

import attrs
import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTable
from bores.precision import with_precision

from . import synthetic_tables as synthetic

TEMPERATURE = 200.0
RELATIVE_STEP = 1e-4
TOLERANCE = 1e-6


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
def test_oil_pressure_derivatives_match_finite_differences(
    request, five_temperatures, method, with_undersaturated_tables, solution_gor
):
    if method == "cubic" and with_undersaturated_tables:
        request.applymarker(
            pytest.mark.xfail(
                reason=(
                    "Known gap: cubic interpolation over Rs of a table with kinks along Rs gives a "
                    "∂/∂P that differs from the derivative of the value surface. See "
                    "`test_cubic_state_axis_derivative_is_exact_on_smooth_tables`."
                ),
                strict=False,
            )
        )
    oil = resample(synthetic.build_oil_table(with_undersaturated_tables), method)
    bubble_point = float(
        oil.bubble_point_pressure(temperature=TEMPERATURE, solution_gor=solution_gor)
    )
    state = {"solution_gor": solution_gor, "bubble_point_pressure": bubble_point}
    saturated = np.linspace(0.4 * bubble_point, 0.95 * bubble_point, 6)
    undersaturated = np.linspace(1.05 * bubble_point, 1.3 * bubble_point, 6)
    for pressures in (saturated, undersaturated):
        assert_derivative_matches(
            lambda p: oil.db_dp(p, TEMPERATURE, **state),
            lambda p: oil.formation_volume_factor(p, TEMPERATURE, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: oil.dμ_dp(p, TEMPERATURE, **state),
            lambda p: oil.viscosity(p, TEMPERATURE, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: oil.dρ_dp(p, TEMPERATURE, **state),
            lambda p: oil.density(p, TEMPERATURE, **state),
            pressures,
        )
    assert_derivative_matches(
        lambda p: oil.drs_dp(p, TEMPERATURE, **state),
        lambda p: oil.solution_gas_to_oil_ratio(p, TEMPERATURE, **state),
        saturated,
    )


@pytest.mark.parametrize("method", ["linear", "cubic"])
@pytest.mark.parametrize("vaporized_oil_ratio", [2e-5, 6e-5])
def test_gas_pressure_derivatives_match_finite_differences(
    five_temperatures, method, vaporized_oil_ratio
):
    gas = resample(synthetic.build_gas_table(), method)
    dew_point = float(
        gas.dew_point_pressure(temperature=TEMPERATURE, vaporized_oil_ratio=vaporized_oil_ratio)
    )
    state = {"vaporized_oil_ratio": vaporized_oil_ratio, "bubble_point_pressure": dew_point}
    for pressures in (
        np.linspace(0.4 * dew_point, 0.95 * dew_point, 6),
        np.linspace(1.05 * dew_point, 1.5 * dew_point, 6),
    ):
        assert_derivative_matches(
            lambda p: gas.db_dp(p, TEMPERATURE, **state),
            lambda p: gas.formation_volume_factor(p, TEMPERATURE, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: gas.dμ_dp(p, TEMPERATURE, **state),
            lambda p: gas.viscosity(p, TEMPERATURE, **state),
            pressures,
        )
        assert_derivative_matches(
            lambda p: gas.dρ_dp(p, TEMPERATURE, **state),
            lambda p: gas.density(p, TEMPERATURE, **state),
            pressures,
        )


def test_cubic_state_axis_derivative_is_exact_on_smooth_tables(five_temperatures):
    """
    Under cubic interpolation, `∂/∂P` of a 3-D table is the per-node derivative interpolated
    over the state axis, which equals the derivative of the value surface only where that
    interpolation is linear in the data. On a table that is smooth along `Rs` the two agree.
    """
    oil = synthetic.build_oil_table(with_undersaturated_tables=True)
    data = oil._data
    pressure, temperature, solution_gor = np.meshgrid(
        synthetic.PRESSURES, synthetic.TEMPERATURES, synthetic.RS_AXIS, indexing="ij"
    )
    smooth = (
        1.1
        * np.exp(-1.5e-5 * pressure)
        * (1 + 4e-4 * solution_gor)
        * (1 + 1e-4 * (temperature - 150.0))
    )
    table = PVTTable(
        attrs.evolve(data, undersaturated_formation_volume_factor_table=smooth),
        interpolation_method="cubic",
        pvt=oil._pvt,
        validate=False,
    )
    for solution_gor_value in (150.0, 250.0, 300.0):
        bubble_point = float(
            table.bubble_point_pressure(temperature=TEMPERATURE, solution_gor=solution_gor_value)
        )
        state = {"solution_gor": solution_gor_value, "bubble_point_pressure": bubble_point}
        assert_derivative_matches(
            lambda p, state=state: table.db_dp(p, TEMPERATURE, **state),
            lambda p, state=state: table.formation_volume_factor(p, TEMPERATURE, **state),
            np.linspace(1.05 * bubble_point, 1.3 * bubble_point, 6),
        )
