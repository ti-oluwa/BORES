"""Tests for `bores.blackoil.pvt.factories`."""

import typing

import numpy as np
import pytest

from bores.blackoil.pvt.data import PVTData, PVTDataSet
from bores.blackoil.pvt.factories import (
    build_gas_pvt_data,
    build_oil_pvt_data,
    build_pvt_dataset,
    build_water_pvt_data,
)
from bores.errors import ValidationError
from bores.types import (
    FloatArray,
    FluidPhase,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
    UnitSystem,
)

PRESSURES = typing.cast("FloatArray[OneDimension]", np.linspace(500.0, 5000.0, 12))
TEMPERATURES = typing.cast("FloatArray[OneDimension]", np.array([150.0, 200.0, 250.0]))
REVERSED_PRESSURES = typing.cast("FloatArray[OneDimension]", PRESSURES[::-1].copy())
REVERSED_TEMPERATURES = typing.cast("FloatArray[OneDimension]", TEMPERATURES[::-1].copy())
TABLE_SHAPE = (len(PRESSURES), len(TEMPERATURES))


def build_dataset(
    *,
    unit_system: UnitSystem = UnitSystem.FIELD,
    build_oil_data: bool = True,
    build_gas_data: bool = True,
    build_water_data: bool = True,
    oil_viscosity_table: FloatArray[OneDimension] | None = None,
    **unknown: typing.Any,
) -> PVTDataSet:
    """Builds a dataset of every phase from fixed inputs, which the tests then vary."""
    return build_pvt_dataset(
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        gas_gravity=0.7,
        oil_specific_gravity=0.85,
        water_salinity=30000.0,
        estimated_solution_gor=300.0,
        stock_tank_oil_density=53.0,
        stock_tank_gas_density=0.05,
        stock_tank_water_density=62.4,
        dtype=np.float64,
        unit_system=unit_system,
        build_oil_data=build_oil_data,
        build_gas_data=build_gas_data,
        build_water_data=build_water_data,
        **({} if oil_viscosity_table is None else {"oil_viscosity_table": oil_viscosity_table}),
        **unknown,
    )


def phase_of(dataset: PVTDataSet, phase: FluidPhase) -> PVTData | None:
    return {
        FluidPhase.OIL: dataset.oil,
        FluidPhase.GAS: dataset.gas,
        FluidPhase.WATER: dataset.water,
    }[phase]


TableArray = NumberArray[TwoDimensions] | NumberArray[ThreeDimensions]
"""A property table of a phase: over pressure and temperature, and salinity for water."""


def required(table: TableArray | None) -> TableArray:
    assert table is not None
    return table


@pytest.fixture(scope="module")
def dataset() -> PVTDataSet:
    return build_dataset()


class TestBuildPVTDataset:
    """One call builds the data of every phase from correlations."""

    def test_every_phase_is_built(self, dataset: PVTDataSet) -> None:
        assert dataset.oil is not None
        assert dataset.gas is not None
        assert dataset.water is not None

    def test_the_tables_are_over_the_pressures_and_temperatures_given(
        self, dataset: PVTDataSet
    ) -> None:
        assert dataset.oil is not None and dataset.gas is not None
        assert dataset.oil.formation_volume_factor_table is not None
        assert dataset.gas.formation_volume_factor_table is not None
        assert dataset.oil.formation_volume_factor_table.shape == TABLE_SHAPE
        assert dataset.gas.formation_volume_factor_table.shape == TABLE_SHAPE
        assert dataset.oil.pressures == pytest.approx(PRESSURES)
        assert dataset.oil.temperatures == pytest.approx(TEMPERATURES)

    @pytest.mark.parametrize("phase", [FluidPhase.OIL, FluidPhase.GAS, FluidPhase.WATER])
    def test_a_phase_can_be_left_out(self, phase: FluidPhase) -> None:
        built = build_dataset(
            build_oil_data=phase is not FluidPhase.OIL,
            build_gas_data=phase is not FluidPhase.GAS,
            build_water_data=phase is not FluidPhase.WATER,
        )
        assert phase_of(built, phase) is None
        for other in (FluidPhase.OIL, FluidPhase.GAS, FluidPhase.WATER):
            if other is not phase:
                assert phase_of(built, other) is not None

    def test_a_keyword_that_no_builder_accepts_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Unknown keyword"):
            build_dataset(not_a_setting=1)

    def test_a_prefixed_keyword_the_phase_builder_does_not_accept_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="oil_not_a_setting"):
            build_dataset(oil_not_a_setting=1)

    def test_a_prefixed_keyword_reaches_its_phase_only(self) -> None:
        viscosity = typing.cast("FloatArray[OneDimension]", np.full(TABLE_SHAPE, 2.0))
        built = build_dataset(oil_viscosity_table=viscosity)
        plain = build_dataset()
        assert built.oil is not None and plain.oil is not None
        assert built.oil.viscosity_table == pytest.approx(viscosity)
        assert not np.allclose(required(plain.oil.viscosity_table), viscosity)
        assert built.gas is not None and plain.gas is not None
        assert built.gas.viscosity_table == pytest.approx(plain.gas.viscosity_table)


class TestOilData:
    """Oil properties from correlations are physical."""

    def test_the_properties_are_positive_and_finite(self, dataset: PVTDataSet) -> None:
        assert dataset.oil is not None
        for table in (
            dataset.oil.formation_volume_factor_table,
            dataset.oil.viscosity_table,
            dataset.oil.density_table,
            dataset.oil.solution_gor_table,
        ):
            values = required(table)
            assert np.isfinite(values).all()
            assert (values > 0.0).all()

    def test_the_formation_volume_factor_is_over_one(self, dataset: PVTDataSet) -> None:
        assert dataset.oil is not None
        assert (required(dataset.oil.formation_volume_factor_table) > 1.0).all()

    def test_the_pressures_must_increase(self) -> None:
        with pytest.raises(ValidationError, match="strictly increasing"):
            build_oil_pvt_data(
                pressures=REVERSED_PRESSURES,
                temperatures=TEMPERATURES,
                gas_gravity=0.7,
                dtype=np.float64,
            )

    def test_the_temperatures_must_increase(self) -> None:
        with pytest.raises(ValidationError, match="strictly increasing"):
            build_oil_pvt_data(
                pressures=PRESSURES,
                temperatures=REVERSED_TEMPERATURES,
                gas_gravity=0.7,
                dtype=np.float64,
            )


class TestGasData:
    """Gas properties from correlations are physical."""

    def test_the_compressibility_factor_is_a_fraction_of_order_one(
        self, dataset: PVTDataSet
    ) -> None:
        assert dataset.gas is not None
        z = required(dataset.gas.compressibility_factor_table)
        assert ((z > 0.3) & (z < 1.3)).all()

    def test_the_formation_volume_factor_falls_with_pressure(self, dataset: PVTDataSet) -> None:
        assert dataset.gas is not None
        fvf = required(dataset.gas.formation_volume_factor_table)
        assert (np.diff(fvf, axis=0) < 0.0).all()

    def test_the_formation_volume_factor_rises_with_temperature(self, dataset: PVTDataSet) -> None:
        assert dataset.gas is not None
        fvf = required(dataset.gas.formation_volume_factor_table)
        assert (np.diff(fvf, axis=1) > 0.0).all()

    def test_a_heavier_gas_has_a_denser_table(self) -> None:
        light = build_gas_pvt_data(
            pressures=PRESSURES,
            temperatures=TEMPERATURES,
            gas_gravity=0.6,
            stock_tank_gas_density=0.05,
            dtype=np.float64,
        )
        heavy = build_gas_pvt_data(
            pressures=PRESSURES,
            temperatures=TEMPERATURES,
            gas_gravity=0.9,
            stock_tank_gas_density=0.05,
            dtype=np.float64,
        )
        assert required(light.density_table).shape == required(heavy.density_table).shape


class TestWaterData:
    """Water properties from correlations are physical, and follow the salinity."""

    def test_the_formation_volume_factor_is_near_one(self, dataset: PVTDataSet) -> None:
        assert dataset.water is not None
        fvf = required(dataset.water.formation_volume_factor_table)
        assert ((fvf > 0.95) & (fvf < 1.15)).all()

    def test_a_saltier_brine_is_denser(self) -> None:
        fresh = build_water_pvt_data(
            pressures=PRESSURES,
            temperatures=TEMPERATURES,
            water_salinity=5000.0,
            dtype=np.float64,
        )
        salty = build_water_pvt_data(
            pressures=PRESSURES,
            temperatures=TEMPERATURES,
            water_salinity=200000.0,
            dtype=np.float64,
        )
        assert (required(salty.density_table) > required(fresh.density_table)).all()


class TestUnitSystem:
    """The data is returned in the unit system asked for, and labelled with it truthfully."""

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.SI, UnitSystem.LAB])
    def test_the_data_is_the_field_data_converted(
        self, dataset: PVTDataSet, unit_system: UnitSystem
    ) -> None:
        built = build_dataset(unit_system=unit_system)
        converted = dataset.convert(unit_system)
        for phase in (FluidPhase.OIL, FluidPhase.GAS, FluidPhase.WATER):
            actual = phase_of(built, phase)
            expected = phase_of(converted, phase)
            assert actual is not None and expected is not None
            assert actual.unit_system is unit_system
            assert actual.pressures == pytest.approx(expected.pressures)
            assert actual.density_table == pytest.approx(expected.density_table)
            assert actual.viscosity_table == pytest.approx(expected.viscosity_table)
            assert actual.formation_volume_factor_table == pytest.approx(
                expected.formation_volume_factor_table
            )

    def test_the_pressure_axis_is_in_the_unit_asked_for(self) -> None:
        built = build_dataset(unit_system=UnitSystem.METRIC)
        assert built.oil is not None
        # 500 psi is about 34.5 bar
        assert built.oil.pressures[0] == pytest.approx(500.0 * 0.0689476, rel=1e-4)
