"""Tests for `bores.blackoil.pseudo_pressure`."""

import typing

import numpy as np
import pytest

from bores.blackoil import pseudo_pressure as module
from bores.blackoil.pseudo_pressure import (
    PseudoPressureTable,
    build_pseudo_pressure_table,
    clear_pseudo_pressure_table_cache,
    compute_gas_pseudo_pressure,
    compute_pseudo_pressures,
    compute_pseudo_pressures_scalar,
    compute_pseudo_pressures_vectorized,
    get_pseudo_pressure_table_cache_info,
)
from bores.errors import ValidationError
from bores.types import FloatArray, Number, NumberOrArray, OneDimension, UnitSystem
from bores.units import get_conversion_factors

FIELD_TO_METRIC = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)
Z_FACTOR = 0.9
VISCOSITY = 0.02
PRESSURES = np.linspace(100.0, 5000.0, 50)


def z_factor(pressure: NumberOrArray[typing.Any]) -> NumberOrArray[typing.Any]:
    return pressure * 0.0 + Z_FACTOR


def viscosity(pressure: NumberOrArray[typing.Any]) -> NumberOrArray[typing.Any]:
    return pressure * 0.0 + VISCOSITY


z_factor._supports_arrays = True  # type: ignore[attr-defined]
viscosity._supports_arrays = True  # type: ignore[attr-defined]


def constant_pseudo_pressure(pressure: Number, reference: Number) -> Number:
    """`m(P)` for a constant `z` and `μ`, where 2P/(μz) integrates to `(P² - Pref²)/(μz)`."""
    return (pressure**2 - reference**2) / (VISCOSITY * Z_FACTOR)


class TestComputeGasPseudoPressure:
    """The Al-Hussainy integral of 2P/(μz) from the reference pressure."""

    @pytest.mark.parametrize("pressure", [200.0, 1500.0, 4000.0])
    def test_it_is_the_closed_form_for_a_constant_z_and_viscosity(self, pressure: Number) -> None:
        value = compute_gas_pseudo_pressure(
            pressure=pressure,
            z_factor_func=z_factor,  # type: ignore[arg-type]
            viscosity_func=viscosity,  # type: ignore[arg-type]
            reference_pressure=100.0,
        )
        assert value == pytest.approx(constant_pseudo_pressure(pressure, 100.0), rel=1e-4)

    def test_it_is_zero_at_the_reference_pressure(self) -> None:
        assert (
            compute_gas_pseudo_pressure(
                pressure=500.0,
                z_factor_func=z_factor,  # type: ignore[arg-type]
                viscosity_func=viscosity,  # type: ignore[arg-type]
                reference_pressure=500.0,
            )
            == 0.0
        )

    def test_it_is_negative_below_the_reference_pressure(self) -> None:
        value = compute_gas_pseudo_pressure(
            pressure=200.0,
            z_factor_func=z_factor,  # type: ignore[arg-type]
            viscosity_func=viscosity,  # type: ignore[arg-type]
            reference_pressure=1000.0,
        )
        assert value == pytest.approx(constant_pseudo_pressure(200.0, 1000.0), rel=1e-4)
        assert value < 0.0

    @pytest.mark.parametrize("pressure, reference", [(0.0, 100.0), (-5.0, 100.0), (100.0, 0.0)])
    def test_a_pressure_that_is_not_positive_is_rejected(
        self, pressure: Number, reference: Number
    ) -> None:
        with pytest.raises(ValidationError, match="must be positive"):
            compute_gas_pseudo_pressure(
                pressure=pressure,
                z_factor_func=z_factor,  # type: ignore[arg-type]
                viscosity_func=viscosity,  # type: ignore[arg-type]
                reference_pressure=reference,
            )

    def test_a_larger_pressure_range_is_integrated_in_segments_to_the_same_value(self) -> None:
        value = compute_gas_pseudo_pressure(
            pressure=9000.0,
            z_factor_func=z_factor,  # type: ignore[arg-type]
            viscosity_func=viscosity,  # type: ignore[arg-type]
            reference_pressure=15.0,
        )
        assert value == pytest.approx(constant_pseudo_pressure(9000.0, 15.0), rel=1e-3)


class TestComputePseudoPressures:
    """A table of `m(P)` over ascending pressures, zero at the reference pressure."""

    @pytest.mark.parametrize("reference", [100.0, 1234.5, 2600.0, 5000.0, 50.0, 6000.0])
    def test_the_vectorized_values_are_exact_for_a_linear_integrand(
        self, reference: Number
    ) -> None:
        values = compute_pseudo_pressures_vectorized(PRESSURES, z_factor, viscosity, reference)
        if reference <= PRESSURES[0]:
            # The first point is the zero when the reference is not inside the table
            expected = constant_pseudo_pressure(PRESSURES, PRESSURES[0])  # type: ignore[arg-type]
        elif reference >= PRESSURES[-1]:
            expected = constant_pseudo_pressure(PRESSURES, PRESSURES[-1])  # type: ignore[arg-type]
        else:
            expected = constant_pseudo_pressure(PRESSURES, reference)  # type: ignore[arg-type]
        assert values == pytest.approx(expected, rel=1e-9, abs=1e-6)

    @pytest.mark.parametrize("reference", [100.0, 1234.5, 5000.0])
    def test_the_vectorized_and_the_threaded_scalar_builds_agree(self, reference: Number) -> None:
        vectorized = compute_pseudo_pressures_vectorized(PRESSURES, z_factor, viscosity, reference)
        scalar = compute_pseudo_pressures_scalar(
            PRESSURES,
            z_factor,  # type: ignore[arg-type]
            viscosity,  # type: ignore[arg-type]
            reference,
            max_workers=2,  # type: ignore[arg-type]
        )
        assert vectorized == pytest.approx(scalar, rel=1e-3, abs=1e-3 * np.abs(scalar).max())

    def test_the_pseudo_pressure_rises_with_pressure_whatever_the_reference(self) -> None:
        for reference in (100.0, 2600.0, 5000.0):
            values = compute_pseudo_pressures_vectorized(PRESSURES, z_factor, viscosity, reference)
            assert (np.diff(values) > 0.0).all()

    def test_it_is_negative_below_a_reference_inside_the_table(self) -> None:
        values = compute_pseudo_pressures_vectorized(PRESSURES, z_factor, viscosity, 2600.0)
        assert (values[PRESSURES < 2600.0] < 0.0).all()
        assert (values[PRESSURES > 2600.0] > 0.0).all()

    def test_functions_that_cannot_take_arrays_are_built_one_pressure_at_a_time(self) -> None:
        def scalar_z_factor(pressure: Number) -> Number:
            return Z_FACTOR

        def scalar_viscosity(pressure: Number) -> Number:
            return VISCOSITY

        values = compute_pseudo_pressures(
            PRESSURES[:10],
            scalar_z_factor,  # type: ignore[arg-type]
            scalar_viscosity,  # type: ignore[arg-type]
            reference_pressure=PRESSURES[0],  # type: ignore[arg-type]
        )
        assert values == pytest.approx(
            constant_pseudo_pressure(PRESSURES[:10], PRESSURES[0]),  # type: ignore[arg-type]
            rel=1e-3,
            abs=1.0,  # type: ignore[arg-type]
        )

    def test_invalid_z_factors_and_viscosities_are_clamped_not_propagated(self) -> None:
        def bad_z_factor(pressure: FloatArray[OneDimension]) -> FloatArray[OneDimension]:
            return np.where(pressure > 3000.0, -1.0, Z_FACTOR)  # type: ignore[return-value]

        def bad_viscosity(pressure: FloatArray[OneDimension]) -> FloatArray[OneDimension]:
            return np.where(pressure > 4000.0, np.nan, VISCOSITY)  # type: ignore[return-value]

        values = compute_pseudo_pressures_vectorized(PRESSURES, bad_z_factor, bad_viscosity, 100.0)  # type: ignore[arg-type]
        assert np.isfinite(values).all()


class TestPseudoPressureTable:
    """Lookup, inversion and slope of a table built from functions or from values."""

    @pytest.fixture(scope="class")
    def table(self) -> PseudoPressureTable:
        return PseudoPressureTable(
            z_factor_func=z_factor,
            viscosity_func=viscosity,
            pressure_range=(100.0, 5000.0),
            points=60,
            reference_pressure=100.0,
            dtype=np.float64,
        )

    @pytest.mark.parametrize("pressure", [100.0, 750.0, 2500.0, 4999.0])
    def test_a_query_is_the_pseudo_pressure_of_the_pressure(
        self, table: PseudoPressureTable, pressure: Number
    ) -> None:
        assert table.query(pressure) == pytest.approx(
            constant_pseudo_pressure(pressure, 100.0), rel=1e-3
        )

    def test_an_array_query_gives_an_array_of_the_same_shape(
        self, table: PseudoPressureTable
    ) -> None:
        pressure = np.array([[500.0, 1000.0], [2000.0, 3000.0]])
        result = table.query(pressure)
        assert result.shape == pressure.shape  # type: ignore[attr-defined]
        assert result == pytest.approx(constant_pseudo_pressure(pressure, 100.0), rel=1e-3)  # type: ignore[arg-type]

    def test_calling_the_table_is_a_query(self, table: PseudoPressureTable) -> None:
        assert table(1234.0) == table.query(1234.0)

    def test_outside_the_table_the_value_is_held_at_the_end(
        self, table: PseudoPressureTable
    ) -> None:
        assert table.query(10.0) == pytest.approx(table.query(100.0))
        assert table.query(1e5) == pytest.approx(table.query(5000.0))

    @pytest.mark.parametrize("pressure", [150.0, 1000.0, 3200.0, 4900.0])
    def test_the_inverse_recovers_the_pressure(
        self, table: PseudoPressureTable, pressure: Number
    ) -> None:
        assert table.inverse(table.query(pressure)) == pytest.approx(pressure, rel=1e-5)

    def test_the_inverse_of_an_array_is_an_array(self, table: PseudoPressureTable) -> None:
        pressure = np.array([300.0, 1500.0, 4000.0])
        assert table.inverse(table.query(pressure)) == pytest.approx(pressure, rel=1e-5)

    def test_the_inverse_is_held_at_the_ends_outside_the_table(
        self, table: PseudoPressureTable
    ) -> None:
        assert table.inverse(-1.0e12) == pytest.approx(100.0)
        assert table.inverse(1.0e12) == pytest.approx(5000.0)

    @pytest.mark.parametrize("pressure", [300.0, 2000.0, 4500.0])
    def test_the_gradient_is_the_integrand(
        self, table: PseudoPressureTable, pressure: Number
    ) -> None:
        assert table.gradient(pressure) == pytest.approx(
            2.0 * pressure / (VISCOSITY * Z_FACTOR), rel=2e-3
        )

    def test_the_gradient_is_zero_outside_the_table(self, table: PseudoPressureTable) -> None:
        assert table.gradient(50.0) == 0.0
        assert table.gradient(9000.0) == 0.0

    def test_the_gradient_is_the_slope_of_the_query(self, table: PseudoPressureTable) -> None:
        step = 0.5
        slope = (table.query(2000.0 + step) - table.query(2000.0 - step)) / (2.0 * step)
        assert table.gradient(2000.0) == pytest.approx(slope, rel=1e-3)

    def test_a_reference_inside_the_table_is_where_the_pseudo_pressure_is_zero(self) -> None:
        table = PseudoPressureTable(
            z_factor_func=z_factor,
            viscosity_func=viscosity,
            pressure_range=(100.0, 5000.0),
            points=60,
            reference_pressure=2500.0,
            dtype=np.float64,
        )
        # Zero to the accuracy of the interpolant, against values of the order of 1e8
        assert table.query(2500.0) == pytest.approx(0.0, abs=1e-5 * table.query(5000.0))
        assert table.query(1000.0) < 0.0 < table.query(4000.0)
        assert table.query(4000.0) == pytest.approx(
            constant_pseudo_pressure(4000.0, 2500.0), rel=1e-3
        )

    def test_a_table_from_values_interpolates_them(self) -> None:
        pressures = np.linspace(500.0, 5000.0, 10)
        values = pressures**2 / 0.02
        table = PseudoPressureTable(
            pressures=pressures, pseudo_pressures=values, reference_pressure=500.0
        )
        assert table.query(pressures) == pytest.approx(values, rel=1e-5)
        assert table.query(2750.0) == pytest.approx(2750.0**2 / 0.02, rel=1e-3)


class TestPseudoPressureTableConstruction:
    """The two construction modes are exclusive, and each needs all of its inputs."""

    def test_the_modes_cannot_be_mixed(self) -> None:
        with pytest.raises(ValidationError, match="Cannot mix"):
            PseudoPressureTable(  # type: ignore[call-arg]
                z_factor_func=z_factor, pressures=PRESSURES, pseudo_pressures=PRESSURES
            )

    def test_one_mode_is_required(self) -> None:
        with pytest.raises(ValidationError, match="Must provide"):
            PseudoPressureTable()  # type: ignore[call-arg]

    def test_function_mode_needs_both_functions(self) -> None:
        with pytest.raises(ValidationError, match="requires both"):
            PseudoPressureTable(z_factor_func=z_factor)  # type: ignore[call-arg]

    def test_value_mode_needs_both_arrays(self) -> None:
        with pytest.raises(ValidationError, match="requires both"):
            PseudoPressureTable(pressures=PRESSURES)  # type: ignore[call-arg]

    def test_the_arrays_must_have_the_same_shape(self) -> None:
        with pytest.raises(ValidationError, match="same shape"):
            PseudoPressureTable(pressures=PRESSURES, pseudo_pressures=PRESSURES[:-1])

    def test_at_least_two_points_are_needed(self) -> None:
        with pytest.raises(ValidationError, match="at least 2 points"):
            PseudoPressureTable(pressures=np.array([500.0]), pseudo_pressures=np.array([1.0]))


class TestPseudoPressureTableConvert:
    """`PseudoPressureTable.convert` scales pressures and pseudo-pressures separately."""

    def test_pseudo_pressure_table_scales_pressures_and_pseudo_pressures_separately(self) -> None:
        pressures = np.linspace(500.0, 5000.0, 20)
        table = PseudoPressureTable(
            pressures=pressures,
            pseudo_pressures=pressures**2 / 0.02,
            reference_pressure=500.0,
            unit_system=UnitSystem.FIELD,
        )
        converted = table.convert(UnitSystem.METRIC)
        factors = FIELD_TO_METRIC
        assert np.allclose(converted.pressures, pressures * factors["pressure"])
        assert np.isclose(converted.reference_pressure, 500.0 * factors["pressure"])
        assert np.allclose(
            converted.pseudo_pressures,
            table.pseudo_pressures * factors["pressure"] ** 2 / factors["viscosity"],
        )

    def test_converting_to_its_own_unit_system_returns_the_table(self) -> None:
        table = PseudoPressureTable(
            pressures=PRESSURES, pseudo_pressures=PRESSURES**2, unit_system=UnitSystem.FIELD
        )
        assert table.convert(UnitSystem.FIELD) is table

    def test_converting_there_and_back_gives_the_same_table(self) -> None:
        table = PseudoPressureTable(
            pressures=PRESSURES,
            pseudo_pressures=PRESSURES**2 / 0.02,
            reference_pressure=PRESSURES[0],
            unit_system=UnitSystem.FIELD,
            dtype=np.float64,
        )
        back = table.convert(UnitSystem.METRIC).convert(UnitSystem.FIELD)
        assert back.pressures == pytest.approx(table.pressures)
        assert back.pseudo_pressures == pytest.approx(table.pseudo_pressures)

    def test_a_converted_table_answers_in_the_new_units(self) -> None:
        table = PseudoPressureTable(
            z_factor_func=z_factor,
            viscosity_func=viscosity,
            pressure_range=(100.0, 5000.0),
            points=60,
            reference_pressure=100.0,
            unit_system=UnitSystem.FIELD,
            dtype=np.float64,
        )
        converted = table.convert(UnitSystem.METRIC)
        pressure = 2000.0
        scale = FIELD_TO_METRIC["pressure"] ** 2 / FIELD_TO_METRIC["viscosity"]
        assert converted.query(pressure * FIELD_TO_METRIC["pressure"]) == pytest.approx(
            table.query(pressure) * scale, rel=1e-3
        )


class TestBuildPseudoPressureTable:
    """Tables built with a cache key are built once."""

    @pytest.fixture(autouse=True)
    def empty_cache(self) -> typing.Iterator[None]:
        clear_pseudo_pressure_table_cache()
        yield
        clear_pseudo_pressure_table_cache()

    def build(self, **options: typing.Hashable) -> PseudoPressureTable:
        return build_pseudo_pressure_table(
            z_factor_func=z_factor,
            viscosity_func=viscosity,
            pressure_range=(100.0, 5000.0),
            points=20,
            dtype=np.float64,
            **options,  # type: ignore[arg-type]
        )

    def test_the_same_key_gives_the_same_table(self) -> None:
        assert self.build(cache_key="gas-a") is self.build(cache_key="gas-a")
        assert get_pseudo_pressure_table_cache_info()["cache_size"] == 1

    def test_different_keys_give_different_tables(self) -> None:
        assert self.build(cache_key="gas-a") is not self.build(cache_key="gas-b")
        assert get_pseudo_pressure_table_cache_info()["cache_size"] == 2

    def test_without_a_key_nothing_is_cached(self) -> None:
        assert self.build() is not self.build()
        assert get_pseudo_pressure_table_cache_info()["cache_size"] == 0

    def test_clearing_the_cache_forgets_the_tables(self) -> None:
        first = self.build(cache_key="gas-a")
        clear_pseudo_pressure_table_cache()
        assert get_pseudo_pressure_table_cache_info()["cached_keys"] == []
        assert self.build(cache_key="gas-a") is not first

    def test_the_cache_is_the_module_level_one(self) -> None:
        self.build(cache_key="gas-a")
        assert "gas-a" in module.PSEUDO_PRESSURE_TABLE_CACHE
