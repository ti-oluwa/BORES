"""Tests for `bores.wells.hydraulics.tubing_fluids`: gas dissolved in water in the tubing."""

import numpy as np
import pytest

from bores.wells.hydraulics.tubing_fluids import (
    TubingFluidTable,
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
                stb_to_volume_factor=1.0,
                is_injector=is_injector,
            )
            return float(gas[0])

        assert surface_gas(10.0, is_injector=False) == pytest.approx(1000.0)
        assert surface_gas(10.0, is_injector=True) == 0.0
