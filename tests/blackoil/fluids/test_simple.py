"""Tests for `bores.blackoil.fluids.simple`."""

import attrs
import numpy as np
import pytest

from bores.blackoil.fluids.simple import Fluid, fingerprint_gas_properties
from bores.blackoil.pseudo_pressure import PseudoPressureTable, clear_pseudo_pressure_table_cache
from bores.blackoil.pvt.tables import PVTTable
from bores.errors import ValidationError
from bores.types import FluidPhase, Number, UnitSystem
from tests.blackoil.pvt.synthetic_tables import build_gas_table

TEMPERATURE = 200.0
TABLE_OPTIONS = dict(
    temperature=TEMPERATURE, pressure_range=(500.0, 6000.0), points=30, dtype=np.float64
)


@attrs.frozen(slots=True)
class GasWithGravity(Fluid):
    """A gas fluid that describes itself for the correlations, as the wells' fluids do."""

    specific_gravity: float = 0.7
    molecular_weight: float = 20.3


@pytest.fixture(autouse=True)
def empty_cache() -> None:
    clear_pseudo_pressure_table_cache()


@pytest.fixture(scope="module")
def gas_table() -> PVTTable:
    return build_gas_table(dtype=np.dtype(np.float64))


class TestFluid:
    """A fluid is a name, a phase and optional tables."""

    def test_the_phase_is_given_as_a_name_or_as_the_phase(self) -> None:
        assert Fluid(name="CH4", phase="gas").phase is FluidPhase.GAS
        assert Fluid(name="CH4", phase=FluidPhase.GAS).phase is FluidPhase.GAS

    @pytest.mark.parametrize("phase", [FluidPhase.OIL, FluidPhase.WATER])
    def test_a_pseudo_pressure_table_only_belongs_to_a_gas(self, phase: FluidPhase) -> None:
        table = PseudoPressureTable(
            pressures=np.array([1.0, 2.0]), pseudo_pressures=np.array([1.0, 2.0])
        )
        with pytest.raises(ValidationError, match="only be set on gas"):
            Fluid(name="liquid", phase=phase, pseudo_pressure=table)

    @pytest.mark.parametrize("phase", [FluidPhase.OIL, FluidPhase.WATER])
    def test_only_a_gas_has_a_pseudo_pressure_table_to_build(self, phase: FluidPhase) -> None:
        with pytest.raises(ValidationError, match="only applicable for gas"):
            Fluid(name="liquid", phase=phase).get_pseudo_pressure_table(temperature=TEMPERATURE)


class TestGetPseudoPressureTable:
    """The table comes from the explicit table, the fluid's PVT table or the correlations."""

    def test_an_explicit_table_is_returned_as_it_is(self) -> None:
        table = PseudoPressureTable(
            pressures=np.array([1.0, 2.0]), pseudo_pressures=np.array([1.0, 2.0])
        )
        fluid = Fluid(name="gas", phase="gas", pseudo_pressure=table)
        assert fluid.get_pseudo_pressure_table(temperature=TEMPERATURE) is table

    def test_a_table_from_the_pvt_table_has_its_z_factor_and_viscosity(
        self, gas_table: PVTTable
    ) -> None:
        fluid = Fluid(name="gas", phase="gas", pvt=gas_table)
        table = fluid.get_pseudo_pressure_table(**TABLE_OPTIONS)  # type: ignore[arg-type]
        pressure = 3000.0
        z = float(
            np.squeeze(  # type: ignore[call-arg]
                gas_table.compressibility_factor(np.array([pressure]), np.array([TEMPERATURE]))  # type: ignore[arg-type]
            )
        )
        viscosity = float(
            np.squeeze(gas_table.viscosity(np.array([pressure]), np.array([TEMPERATURE])))  # type: ignore[arg-type,call-arg]
        )
        assert table.gradient(pressure) == pytest.approx(
            2.0 * pressure / (viscosity * z), rel=5e-3
        )

    def test_the_table_of_a_shared_bundle_is_used_when_the_fluid_has_no_pvt(
        self, gas_table: PVTTable
    ) -> None:
        from bores.blackoil.pvt.tables import PVTTables

        own = Fluid(name="gas", phase="gas", pvt=gas_table).get_pseudo_pressure_table(
            use_cache=False,
            **TABLE_OPTIONS,  # type: ignore[arg-type]
        )
        shared = Fluid(name="gas", phase="gas").get_pseudo_pressure_table(
            pvt_tables=PVTTables(gas=gas_table),
            use_cache=False,
            **TABLE_OPTIONS,  # type: ignore[arg-type]
        )
        assert shared.query(4000.0) == pytest.approx(own.query(4000.0))

    def test_the_correlations_are_used_for_a_fluid_with_a_gravity_and_no_tables(self) -> None:
        table = GasWithGravity(name="gas", phase="gas").get_pseudo_pressure_table(**TABLE_OPTIONS)  # type: ignore[arg-type]
        assert table.query(5000.0) > table.query(1000.0) > 0.0

    def test_a_denser_gas_has_a_different_pseudo_pressure(self) -> None:
        light = GasWithGravity(
            name="gas", phase="gas", specific_gravity=0.6, molecular_weight=17.4
        )
        heavy = GasWithGravity(
            name="gas", phase="gas", specific_gravity=0.9, molecular_weight=26.0
        )
        assert light.get_pseudo_pressure_table(**TABLE_OPTIONS).query(4000.0) != pytest.approx(  # type: ignore[arg-type]
            heavy.get_pseudo_pressure_table(**TABLE_OPTIONS).query(4000.0),  # type: ignore[arg-type]
            rel=1e-2,  # type: ignore[arg-type]
        )

    def test_without_tables_or_a_gravity_it_cannot_be_built(self) -> None:
        with pytest.raises(ValidationError, match="Cannot build pseudo-pressure table"):
            Fluid(name="gas", phase="gas").get_pseudo_pressure_table(temperature=TEMPERATURE)

    def test_the_unit_system_is_the_one_asked_for(self, gas_table: PVTTable) -> None:
        table = Fluid(name="gas", phase="gas", pvt=gas_table).get_pseudo_pressure_table(
            unit_system=UnitSystem.FIELD,
            **TABLE_OPTIONS,  # type: ignore[arg-type]
        )
        assert table.unit_system is UnitSystem.FIELD


class TestPseudoPressureCache:
    """A table built with the same inputs is built once, and tables of different fluids are not mixed."""

    def test_the_same_fluid_and_options_give_the_same_table(self, gas_table: PVTTable) -> None:
        fluid = Fluid(name="gas", phase="gas", pvt=gas_table)
        assert fluid.get_pseudo_pressure_table(**TABLE_OPTIONS) is fluid.get_pseudo_pressure_table(  # type: ignore[arg-type]
            **TABLE_OPTIONS  # type: ignore[arg-type]
        )

    def test_the_cache_can_be_bypassed(self, gas_table: PVTTable) -> None:
        fluid = Fluid(name="gas", phase="gas", pvt=gas_table)
        first = fluid.get_pseudo_pressure_table(use_cache=False, **TABLE_OPTIONS)  # type: ignore[arg-type]
        assert fluid.get_pseudo_pressure_table(use_cache=False, **TABLE_OPTIONS) is not first  # type: ignore[arg-type]

    def test_another_temperature_gives_another_table(self, gas_table: PVTTable) -> None:
        fluid = Fluid(name="gas", phase="gas", pvt=gas_table)
        options = dict(TABLE_OPTIONS)
        options["temperature"] = 150.0
        assert fluid.get_pseudo_pressure_table(**options) is not fluid.get_pseudo_pressure_table(  # type: ignore[arg-type]
            **TABLE_OPTIONS  # type: ignore[arg-type]
        )

    @pytest.mark.parametrize("second_slope", [1e-4, 2e-5])
    def test_two_gases_of_one_name_and_range_do_not_share_a_table(
        self, second_slope: Number
    ) -> None:
        """Their tables span the same pressures and temperatures and differ only in the values."""
        first = Fluid(name="gas", phase="gas", pvt=build_gas_table(z_slope=4e-5))
        second = Fluid(name="gas", phase="gas", pvt=build_gas_table(z_slope=second_slope))  # type: ignore[arg-type]
        a = first.get_pseudo_pressure_table(**TABLE_OPTIONS)  # type: ignore[arg-type]
        b = second.get_pseudo_pressure_table(**TABLE_OPTIONS)  # type: ignore[arg-type]
        assert a is not b
        assert a.query(5000.0) != pytest.approx(b.query(5000.0), rel=1e-3)


class TestFingerprintGasProperties:
    """A few samples of Z and viscosity that tell two gases apart."""

    @staticmethod
    def z_factor(pressure: np.ndarray) -> np.ndarray:
        return 1.0 - 1e-5 * pressure

    @staticmethod
    def viscosity(pressure: np.ndarray) -> np.ndarray:
        return 0.01 + 1e-6 * pressure

    def test_the_same_functions_give_the_same_fingerprint(self) -> None:
        assert fingerprint_gas_properties(self.z_factor, self.viscosity) == (
            fingerprint_gas_properties(self.z_factor, self.viscosity)
        )

    def test_a_different_z_factor_or_viscosity_gives_a_different_one(self) -> None:
        base = fingerprint_gas_properties(self.z_factor, self.viscosity)
        assert base != fingerprint_gas_properties(lambda p: 0.9 - 1e-5 * p, self.viscosity)
        assert base != fingerprint_gas_properties(self.z_factor, lambda p: 0.02 + 1e-6 * p)

    def test_it_is_hashable(self) -> None:
        hash(
            fingerprint_gas_properties(
                self.z_factor, self.viscosity, pressure_range=(100.0, 5000.0)
            )
        )
