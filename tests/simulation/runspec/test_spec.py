"""Tests for the unit-aware defaults and conversions of the run settings."""

import pytest

from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.simulation.runspec.spec import RunSpec
from bores.types import UnitSystem
from bores.units import get_conversion_factors, get_minimum_valid_pressure
from bores.wells.resolution.spec import WellControlSpec

ALL_SYSTEMS = list(UnitSystem)


class TestPressureDefaultsFollowTheUnitSystem:
    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_lowest_valid_pressure_is_the_field_one_in_the_systems_unit(
        self, unit_system: UnitSystem
    ) -> None:
        factor = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
        assert get_minimum_valid_pressure(unit_system) == pytest.approx(14.5 * factor)

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_producer_floor_default_is_the_lowest_valid_pressure(
        self, unit_system: UnitSystem
    ) -> None:
        spec = WellControlSpec(unit_system=unit_system)
        assert spec.producer_bhp_floor == pytest.approx(get_minimum_valid_pressure(unit_system))

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_a_converted_floor_equals_the_default_of_the_target(
        self, unit_system: UnitSystem
    ) -> None:
        converted = WellControlSpec().convert(unit_system)
        assert converted.producer_bhp_floor == pytest.approx(
            WellControlSpec(unit_system=unit_system).producer_bhp_floor
        )

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_step_pressure_limit_default_is_a_thousand_psi_in_the_systems_unit(
        self, unit_system: UnitSystem
    ) -> None:
        factor = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
        spec = RunSpec(unit_system=unit_system)
        assert spec.step_limit_options.maximum_pressure_change == pytest.approx(1000.0 * factor)


class TestLimitsOnTheRiseOfRatiosConvert:
    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_a_rate_of_rise_is_converted_with_the_ratio_and_the_time(
        self, unit_system: UnitSystem
    ) -> None:
        factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
        spec = RunSpec(
            physics_options=PhysicsOptions(
                maximum_solution_gor_increase_rate=100.0,
                maximum_vaporized_oil_gas_ratio_increase_rate=0.002,
            )
        ).convert(unit_system)
        assert spec.physics_options.maximum_solution_gor_increase_rate == pytest.approx(
            100.0 * factors["gas_oil_ratio"] / factors["time"]
        )
        assert spec.physics_options.maximum_vaporized_oil_gas_ratio_increase_rate == pytest.approx(
            0.002 * factors["oil_gas_ratio"] / factors["time"]
        )

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_converting_there_and_back_gives_the_limits_again(
        self, unit_system: UnitSystem
    ) -> None:
        spec = RunSpec(
            physics_options=PhysicsOptions(
                maximum_solution_gor_increase_rate=100.0,
                maximum_vaporized_oil_gas_ratio_increase_rate=0.002,
            )
        )
        back = spec.convert(unit_system).convert(UnitSystem.FIELD).physics_options
        assert back.maximum_solution_gor_increase_rate == pytest.approx(100.0)
        assert back.maximum_vaporized_oil_gas_ratio_increase_rate == pytest.approx(0.002)
