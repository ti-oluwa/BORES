"""Tests for `bores.units`."""

import itertools
from datetime import datetime, timedelta

import numpy as np
import pytest

from bores.constants import c
from bores.errors import ValidationError
from bores.types import (
    Number,
    UnitConversionFactors,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import (
    IDENTITY_FACTORS,
    TIME_UNIT_PER_UNIT_SYSTEM,
    UNIT_CONVERSION_TABLE,
    UnitSystemContext,
    build_unit_conversion_table,
    get_conversion_factors,
    get_current_date,
    get_current_time,
    get_darcy_flow_constant,
    get_hydrostatic_gradient_factor,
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

    def test_top_level_api_sets_the_default(self) -> None:
        import bores

        try:
            bores.set_unit_system("metric")
            assert bores.get_unit_system() is UnitSystem.METRIC
        finally:
            bores.set_unit_system(UnitSystem.FIELD)


class TestHydrostaticGradientFactor:
    """The factor turns a density into a pressure gradient in the unit system's units."""

    @pytest.mark.parametrize(
        ("unit_system", "constant"),
        [
            (UnitSystem.FIELD, "HYDROSTATIC_GRADIENT_FACTOR_FIELD"),
            (UnitSystem.METRIC, "HYDROSTATIC_GRADIENT_FACTOR_METRIC"),
            (UnitSystem.LAB, "HYDROSTATIC_GRADIENT_FACTOR_LAB"),
            (UnitSystem.SI, "HYDROSTATIC_GRADIENT_FACTOR_SI"),
        ],
    )
    def test_reads_the_constant_of_the_unit_system(
        self, unit_system: UnitSystem, constant: str
    ) -> None:
        assert get_hydrostatic_gradient_factor(unit_system) == getattr(c, constant)

    def test_fresh_water_gradient_in_field_units_is_about_0_433_psi_per_ft(self) -> None:
        assert 62.4 * get_hydrostatic_gradient_factor(UnitSystem.FIELD) == pytest.approx(
            0.433, rel=1e-2
        )

    def test_fresh_water_gradient_in_si_units_is_about_9806_pa_per_m(self) -> None:
        assert 1000.0 * get_hydrostatic_gradient_factor(UnitSystem.SI) == pytest.approx(
            9806.65, rel=1e-3
        )


class TestDates:
    """Elapsed time and calendar dates convert each way in the unit system's time unit."""

    START = datetime(2020, 1, 1)

    def test_each_unit_system_has_a_time_unit(self) -> None:
        assert set(TIME_UNIT_PER_UNIT_SYSTEM) == set(UnitSystem)

    @pytest.mark.parametrize(
        ("unit_system", "elapsed", "expected"),
        [
            (UnitSystem.FIELD, 10.0, timedelta(days=10)),
            (UnitSystem.METRIC, 1.5, timedelta(days=1, hours=12)),
            (UnitSystem.LAB, 36.0, timedelta(days=1, hours=12)),
            (UnitSystem.SI, 3600.0, timedelta(hours=1)),
        ],
    )
    def test_get_current_date(
        self, unit_system: UnitSystem, elapsed: Number, expected: timedelta
    ) -> None:
        date = get_current_date(
            start_date=self.START, elapsed_time=elapsed, unit_system=unit_system
        )
        assert date == self.START + expected

    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_the_two_conversions_are_inverses(self, unit_system: UnitSystem) -> None:
        date = get_current_date(start_date=self.START, elapsed_time=7.25, unit_system=unit_system)
        elapsed = get_current_time(
            start_date=self.START, current_date=date, unit_system=unit_system
        )
        assert elapsed == pytest.approx(7.25)

    def test_get_current_time_in_days(self) -> None:
        elapsed = get_current_time(
            start_date=self.START,
            current_date=self.START + timedelta(days=3, hours=12),
            unit_system=UnitSystem.FIELD,
        )
        assert elapsed == pytest.approx(3.5)


class TestDarcyFlowConstant:
    """The constant that turns `k A / L * dp / mu` into a reservoir rate, in each unit system."""

    @pytest.mark.parametrize(
        ("unit_system", "expected"),
        [
            # Textbook values: ft3/day per mD ft/cP/psi, m3/day per mD m/cP/bar, cm3/hr per
            # mD cm/cP/atm, and the SI constant, which is 1
            (UnitSystem.FIELD, 6.3283e-3),
            (UnitSystem.METRIC, 8.5270e-3),
            (UnitSystem.LAB, 3.6),
            (UnitSystem.SI, 1.0),
        ],
    )
    def test_it_matches_the_textbook_value(self, unit_system: UnitSystem, expected: float) -> None:
        assert get_darcy_flow_constant(unit_system) == pytest.approx(expected, rel=1e-4)

    def test_a_face_and_an_nnc_carrying_the_scaled_value_give_the_same_flux(self) -> None:
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.reservoir.transmissibility import ConnectionTransmissibilities
        from bores.solvers.assembly.topology import build_active_cell_map, build_connections

        geometric = 12.5
        constant = get_darcy_flow_constant(UnitSystem.FIELD)
        active = build_active_cell_map(active_mask=np.ones(2, dtype=bool))

        def rate(*, grid: object, transmissibilities: ConnectionTransmissibilities) -> float:
            connections = build_connections(
                grid=grid,  # type: ignore[arg-type]
                transmissibilities=transmissibilities,
                active=active,
                darcy_constant=constant,
                gravity_constant=0.0,
            )
            assert connections.get_count() == 1
            return float(connections.transmissibility[0] * 100.0 / 2.0)

        by_face = rate(
            grid=make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0),
            transmissibilities=ConnectionTransmissibilities(
                interior=np.array([geometric]),
                boundary=np.zeros(0),
                nnc=None,
                unit_system=UnitSystem.FIELD,
            ),
        )
        by_nnc = rate(
            grid=make_cartesian_grid(
                nx=2,
                ny=1,
                nz=1,
                dx=10.0,
                dy=10.0,
                dz=5.0,
                nnc_cell_indices=np.array([[0, 1]]),
                nnc_transmissibilities=np.array([constant * geometric]),
            ),
            transmissibilities=ConnectionTransmissibilities(
                interior=np.zeros(1),
                boundary=np.zeros(0),
                nnc=np.array([constant * geometric]),
                unit_system=UnitSystem.FIELD,
            ),
        )
        assert by_nnc == pytest.approx(by_face, rel=1e-12)
