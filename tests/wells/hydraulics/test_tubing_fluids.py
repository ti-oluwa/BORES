"""Tests for `bores.wells.hydraulics.tubing_fluids`: gas dissolved in water in the tubing."""

import numpy as np
import pytest

from bores.blackoil.pvt.regions import PVT
from bores.deck.file import DeckFile
from bores.wells.hydraulics.tubing_fluids import (
    TubingFluidTable,
    build_tubing_fluid_table,
    compute_connection_surface_rates,
    evaluate_tubing_state,
)
from tests.wells.hydraulics.test_dispatch import tubing_fluids  # noqa: F401


class TestGasDissolvedInWaterInTheTubing:
    PRESSURE = 1500.0
    WATER_RATE = 400.0
    GAS_RATE = 3.0e5
    RATIO = 12.0

    def evaluate(self, table: TubingFluidTable, ratio: float) -> float:
        table = table._replace(solution_gas_water_ratios=np.full_like(table.pressures, ratio))
        state = evaluate_tubing_state(table, self.PRESSURE, 0.0, self.WATER_RATE, self.GAS_RATE)
        return float(state.rates.gas / state.sample.formation_volume_factors.gas)

    def test_the_water_keeps_the_gas_it_holds_out_of_the_free_gas(
        self,
        tubing_fluids: TubingFluidTable,  # noqa: F811
    ) -> None:
        dry = self.evaluate(tubing_fluids, 0.0)
        wet = self.evaluate(tubing_fluids, self.RATIO)
        assert dry == pytest.approx(self.GAS_RATE)
        assert dry - wet == pytest.approx(self.RATIO * self.WATER_RATE)

    def test_a_producing_connection_brings_the_water_gas_to_the_surface(self) -> None:
        def surface_gas(ratio: float, *, is_injector: bool) -> float:
            _, _, gas = compute_connection_surface_rates(
                connection_oil_rates=np.array([0.0]),
                connection_water_rates=np.array([100.0]),
                connection_gas_rates=np.array([0.0]),
                oil_formation_volume_factors=np.array([1.0]),
                water_formation_volume_factors=np.array([1.0]),
                gas_formation_volume_factors=np.array([0.01]),
                solution_gas_oil_ratios=np.array([0.0]),
                vaporized_oil_gas_ratios=np.array([0.0]),
                solution_gas_water_ratios=np.array([ratio]),
                vaporized_water_gas_ratios=np.array([0.0]),
                stb_to_volume_factor=1.0,
                is_injector=is_injector,
            )
            return float(gas[0])

        assert surface_gas(10.0, is_injector=False) == pytest.approx(1000.0)
        assert surface_gas(10.0, is_injector=True) == 0.0


class TestWaterVaporInTheTubing:
    """The tubing carries the water that the gas holds as vapor."""

    PRESSURE = 1500.0
    GAS_RATE = 1.0e6
    RATIO = 1.0e-5
    WATER_DENSITY = 62.4

    @pytest.fixture
    def table(self, tubing_fluids: TubingFluidTable) -> TubingFluidTable:  # noqa: F811
        zeros = np.zeros_like(tubing_fluids.pressures)
        return tubing_fluids._replace(
            solution_gas_water_ratios=zeros,
            vaporized_oil_gas_ratios=zeros,
            vaporized_water_gas_ratios=np.full_like(zeros, self.RATIO),
            water_surface_density=self.WATER_DENSITY,
        )

    def test_a_surface_water_rate_above_the_vapor_flows_as_liquid_water(
        self, table: TubingFluidTable
    ) -> None:
        state = evaluate_tubing_state(table, self.PRESSURE, 0.0, 50.0, self.GAS_RATE)
        sample = state.sample.formation_volume_factors

        liquid_water = 50.0 - self.RATIO * self.GAS_RATE
        assert state.rates.water == pytest.approx(
            liquid_water * sample.water * table.stb_to_volume_factor
        )
        assert state.rates.gas == pytest.approx(self.GAS_RATE * sample.gas)

    def test_a_surface_water_rate_below_the_vapor_is_all_carried_by_a_gas_that_holds_less(
        self, table: TubingFluidTable
    ) -> None:
        water_rate = 5.0
        state = evaluate_tubing_state(table, self.PRESSURE, 0.0, water_rate, self.GAS_RATE)

        carried = water_rate / self.GAS_RATE
        vapor_volume = table.stb_to_volume_factor * self.WATER_DENSITY / table.gas_surface_density
        scale = (1.0 + vapor_volume * carried) / (1.0 + vapor_volume * self.RATIO)
        assert state.rates.water == 0.0
        assert state.rates.gas == pytest.approx(
            self.GAS_RATE * state.sample.formation_volume_factors.gas * scale
        )

    def test_a_gas_that_holds_all_the_oil_carries_the_water_it_can_hold_in_its_density(
        self, table: TubingFluidTable
    ) -> None:
        # The oil is all vaporized, so the free gas is all of the gas and the water it can carry
        # is found again from it
        table = table._replace(vaporized_oil_gas_ratios=np.full_like(table.pressures, 1.0e-3))
        oil_rate, water_rate = 100.0, 50.0
        state = evaluate_tubing_state(
            table=table,
            pressure=self.PRESSURE,
            surface_oil_rate=oil_rate,
            surface_water_rate=water_rate,
            surface_gas_rate=self.GAS_RATE,
        )

        factor = table.stb_to_volume_factor
        carried = (water_rate - (water_rate - self.RATIO * self.GAS_RATE)) / self.GAS_RATE
        expected = (
            table.gas_surface_density
            + oil_rate / self.GAS_RATE * table.oil_surface_density * factor
            + carried * self.WATER_DENSITY * factor
        ) / state.sample.formation_volume_factors.gas
        assert state.rates.oil == 0.0
        assert state.sample.densities.gas == pytest.approx(expected)
        assert state.rates.water == pytest.approx(
            (water_rate - self.RATIO * self.GAS_RATE)
            * state.sample.formation_volume_factors.water
            * factor
        )

    def test_a_producing_connection_brings_the_vapor_to_the_surface_as_water(self) -> None:
        def surface_water(*, is_injector: bool) -> float:
            _, water, _ = compute_connection_surface_rates(
                connection_oil_rates=np.array([0.0]),
                connection_water_rates=np.array([100.0]),
                connection_gas_rates=np.array([10.0]),
                oil_formation_volume_factors=np.array([1.0]),
                water_formation_volume_factors=np.array([1.0]),
                gas_formation_volume_factors=np.array([0.01]),
                solution_gas_oil_ratios=np.array([0.0]),
                vaporized_oil_gas_ratios=np.array([0.0]),
                solution_gas_water_ratios=np.array([0.0]),
                vaporized_water_gas_ratios=np.array([1.0e-3]),
                stb_to_volume_factor=1.0,
                is_injector=is_injector,
            )
            return float(water[0])

        assert surface_water(is_injector=False) == pytest.approx(100.0 + 1.0e-3 * 10.0 / 0.01)
        assert surface_water(is_injector=True) == pytest.approx(100.0)


DEAD_OIL_DECK = """RUNSPEC
FIELD
OIL
GAS
WATER
GRID
PROPS
PVDO
 400 1.012 1.16
 1600 1.004 1.164
 6000 0.99 1.18 /
PVDG
 400 5.9 0.013
 1600 1.3 0.0158
 6000 0.4 0.026 /
PVTW
 4000 1.03 3e-6 0.3 2e-6 /
DENSITY
 53 64 0.05 /
"""


class TestDeadOil:
    """Oil with no bubble points builds a column with no gas in the oil."""

    @pytest.fixture(scope="class")
    def table(self) -> TubingFluidTable:
        pvt = PVT.from_deck(DeckFile(DEAD_OIL_DECK), temperature=200.0, dtype=np.float64)
        return build_tubing_fluid_table(
            pvt_tables=pvt.region(1).tables, temperature=200.0, gas_liquid_surface_tension=20.0
        )

    def test_every_column_is_finite(self, table: TubingFluidTable) -> None:
        for name in table._fields:
            assert np.all(np.isfinite(np.asarray(getattr(table, name)))), name

    def test_the_oil_is_read_at_each_pressure_and_holds_no_gas(
        self, table: TubingFluidTable
    ) -> None:
        assert not np.any(table.solution_gas_oil_ratios)
        state = evaluate_tubing_state(table, 1600.0, 500.0, 0.0, 0.0)
        assert state.sample.dissolved_gas_oil_ratio == 0.0
        assert state.sample.formation_volume_factors.oil == pytest.approx(1.004, rel=1e-3)
