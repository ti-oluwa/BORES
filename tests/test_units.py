"""Tests for `bores.units`."""

import itertools

import pytest

from bores.errors import ValidationError
from bores.types import Number, UnitConversionFactors, UnitConversionTable, UnitSystem
from bores.units import (
    IDENTITY_FACTORS,
    UNIT_CONVERSION_TABLE,
    UnitSystemContext,
    build_unit_conversion_table,
    get_conversion_factors,
    get_unit_system,
    set_unit_system,
    u,
)

MULTIPLICATIVE = [name for name in IDENTITY_FACTORS if name != "temperature_offset"]
PAIRS = list(itertools.permutations(UnitSystem, 2))


class TestConversionTable:
    """The table covers every ordered pair of distinct unit systems."""

    def test_has_an_entry_for_every_ordered_pair(self) -> None:
        assert set(UNIT_CONVERSION_TABLE) == set(PAIRS)

    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_converting_to_the_same_system_is_the_identity(self, unit_system: UnitSystem) -> None:
        assert get_conversion_factors(unit_system, unit_system) == IDENTITY_FACTORS

    @pytest.mark.parametrize(("source", "target"), PAIRS)
    def test_every_factor_is_positive_and_finite(
        self, source: UnitSystem, target: UnitSystem
    ) -> None:
        factors = get_conversion_factors(source, target)
        for name in MULTIPLICATIVE:
            assert 0.0 < factors[name] < float("inf"), name

    @pytest.mark.parametrize(("source", "target"), PAIRS)
    def test_a_round_trip_returns_the_original_factor(
        self, source: UnitSystem, target: UnitSystem
    ) -> None:
        there = get_conversion_factors(source, target)
        back = get_conversion_factors(target, source)
        for name in MULTIPLICATIVE:
            assert there[name] * back[name] == pytest.approx(1.0, rel=1e-9), name

    @pytest.mark.parametrize(("source", "target"), PAIRS)
    def test_a_temperature_round_trip_returns_the_original_temperature(
        self, source: UnitSystem, target: UnitSystem
    ) -> None:
        there = get_conversion_factors(source, target)
        back = get_conversion_factors(target, source)
        temperature = 123.4
        converted = temperature * there["temperature"] + there["temperature_offset"]
        restored = converted * back["temperature"] + back["temperature_offset"]
        assert restored == pytest.approx(temperature)

    @pytest.mark.parametrize(("source", "target"), PAIRS)
    def test_a_conversion_through_a_third_system_matches_the_direct_one(
        self, source: UnitSystem, target: UnitSystem
    ) -> None:
        via = next(system for system in UnitSystem if system not in (source, target))
        first = get_conversion_factors(source, via)
        second = get_conversion_factors(via, target)
        direct = get_conversion_factors(source, target)
        for name in MULTIPLICATIVE:
            assert first[name] * second[name] == pytest.approx(direct[name], rel=1e-9), name

    def test_a_missing_pair_is_reported_with_the_supported_ones(self) -> None:
        table: UnitConversionTable = {(UnitSystem.FIELD, UnitSystem.METRIC): IDENTITY_FACTORS}
        with pytest.raises(KeyError, match="Supported pairs"):
            get_conversion_factors(UnitSystem.SI, UnitSystem.LAB, table=table)

    def test_the_default_table_is_rebuilt_on_demand(self) -> None:
        assert build_unit_conversion_table() == UNIT_CONVERSION_TABLE


class TestFieldToMetric:
    """Spot checks of field to metric factors against the known conversions."""

    @pytest.fixture
    def factors(self) -> UnitConversionFactors:
        return get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)

    def test_length_is_feet_to_metres(self, factors: UnitConversionFactors) -> None:
        assert factors["length"] == pytest.approx(0.3048)

    def test_pressure_is_psi_to_bar(self, factors: UnitConversionFactors) -> None:
        assert factors["pressure"] == pytest.approx(0.0689476, rel=1e-5)

    def test_mass_is_pounds_to_kilograms(self, factors: UnitConversionFactors) -> None:
        assert factors["mass"] == pytest.approx(0.45359237)

    def test_area_and_volume_follow_the_length_factor(
        self, factors: UnitConversionFactors
    ) -> None:
        assert factors["area"] == pytest.approx(factors["length"] ** 2)
        assert factors["volume"] == pytest.approx(factors["length"] ** 3)

    def test_oil_volume_is_stock_tank_barrels_to_cubic_metres(
        self, factors: UnitConversionFactors
    ) -> None:
        assert factors["liquid_surface_volume"] == pytest.approx(0.158987, rel=1e-5)

    @pytest.mark.parametrize(
        ("fahrenheit", "celsius"), [(32.0, 0.0), (212.0, 100.0), (-40.0, -40.0)]
    )
    def test_temperature_is_fahrenheit_to_celsius(
        self, factors: UnitConversionFactors, fahrenheit: Number, celsius: Number
    ) -> None:
        converted = fahrenheit * factors["temperature"] + factors["temperature_offset"]
        assert converted == pytest.approx(celsius)


class TestUnitSystemContext:
    """A `UnitSystemContext` overrides the active unit system for the length of a block."""

    def test_the_default_is_field(self) -> None:
        assert get_unit_system() is UnitSystem.FIELD

    def test_overrides_inside_and_restores_after(self) -> None:
        with UnitSystemContext(UnitSystem.SI) as active:
            assert active is UnitSystem.SI
            assert get_unit_system() is UnitSystem.SI
        assert get_unit_system() is UnitSystem.FIELD

    def test_restores_after_an_error(self) -> None:
        with pytest.raises(RuntimeError):
            with UnitSystemContext(UnitSystem.LAB):
                raise RuntimeError
        assert get_unit_system() is UnitSystem.FIELD

    def test_contexts_nest(self) -> None:
        with UnitSystemContext(UnitSystem.METRIC):
            with UnitSystemContext(UnitSystem.SI):
                assert get_unit_system() is UnitSystem.SI
            assert get_unit_system() is UnitSystem.METRIC

    def test_re_entering_the_active_context_warns(self) -> None:
        context = UnitSystemContext(UnitSystem.METRIC)
        with context:
            with pytest.warns(UserWarning, match="already active"):
                with context:
                    pass

    def test_accepts_the_unit_systems_value(self) -> None:
        assert UnitSystemContext("si").unit_system is UnitSystem.SI

    def test_the_proxy_follows_the_active_context(self) -> None:
        assert u == UnitSystem.FIELD
        with UnitSystemContext(UnitSystem.SI):
            assert u == UnitSystem.SI
            assert not u.in_default_context()
        assert u.in_default_context()


class TestSetUnitSystem:
    """`set_unit_system` replaces the default, but never inside a context."""

    def test_is_refused_inside_a_context(self) -> None:
        with UnitSystemContext(UnitSystem.SI):
            with pytest.raises(ValidationError, match="UnitSystemContext"):
                set_unit_system(UnitSystem.METRIC)

    def test_replaces_the_default(self) -> None:
        try:
            set_unit_system(UnitSystem.METRIC)
            assert get_unit_system() is UnitSystem.METRIC
        finally:
            set_unit_system(UnitSystem.FIELD)
        assert get_unit_system() is UnitSystem.FIELD
