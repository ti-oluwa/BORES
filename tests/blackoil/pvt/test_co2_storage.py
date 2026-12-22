"""Tests for `bores.blackoil.pvt.co2_storage`."""

import numpy as np
import pytest

from bores.blackoil.pvt.co2_storage import build_co2_storage_tables
from bores.constants import c

PRESSURES = np.linspace(500.0, 4000.0, 15)
TEMPERATURES = np.linspace(100.0, 200.0, 5)
SALINITIES = np.array([20000.0])


def build(*, vaporized_water: bool):
    return build_co2_storage_tables(
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        salinities=SALINITIES,
        reference_salinity=20000.0,
        vaporized_water=vaporized_water,
    )


class TestVaporizedWaterTables:
    """Water vapor in the CO2: a saturated ratio, and a wet formation volume factor."""

    def test_a_dry_gas_has_no_vaporized_water_ratio(self) -> None:
        _, tables = build(vaporized_water=False)
        assert tables.gas is not None and not tables.gas.has_vaporized_water

    def test_the_vapor_adds_a_fraction_of_a_percent_to_the_gas_volume(self) -> None:
        _, dry = build(vaporized_water=False)
        _, wet = build(vaporized_water=True)
        assert dry.gas is not None and wet.gas is not None
        ratio = wet.gas.formation_volume_factor(2000.0, 150.0) / dry.gas.formation_volume_factor(
            2000.0, 150.0
        )
        assert 1.0005 < ratio < 1.02

    def test_the_gas_and_its_vapor_add_up_to_the_density_of_the_CO2(self) -> None:
        static, tables = build(vaporized_water=True)
        gas = tables.gas
        assert gas is not None
        pressure, temperature = 2000.0, 150.0
        ratio = gas.vaporized_water_gas_ratio(pressure, temperature)
        assert ratio is not None
        mass_per_standard_volume = (
            static.stock_tank_gas_density
            + ratio * c.STB_TO_CUBIC_FEET * static.stock_tank_water_density
        )
        reservoir_density = mass_per_standard_volume / gas.formation_volume_factor(
            pressure, temperature
        )
        assert reservoir_density == pytest.approx(gas.density(pressure, temperature), rel=1e-9)

    def test_the_ratio_grows_with_temperature_and_its_slope_is_reported(self) -> None:
        _, tables = build(vaporized_water=True)
        gas = tables.gas
        assert gas is not None
        cool = gas.vaporized_water_gas_ratio(2000.0, 110.0)
        warm = gas.vaporized_water_gas_ratio(2000.0, 190.0)
        assert cool is not None and warm is not None and warm > cool > 0.0
        assert gas.drvw_dp(2000.0, 150.0) is not None
