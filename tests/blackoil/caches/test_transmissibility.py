"""Tests for `bores.blackoil.caches.transmissibility`."""

import numpy as np
import pytest

from bores.blackoil.caches.transmissibility import compute_phase_pressures
from bores.types import FloatArray, FluidPhase, OneDimension


class TestComputePhasePressures:
    pressure = np.array([100.0, 200.0, 300.0])
    pcow = np.array([1.0, 2.0, 3.0])
    pcgo = np.array([10.0, 20.0, 30.0])
    pcgw = np.array([5.0, 6.0, 7.0])

    def compute(
        self, reference_phase: FluidPhase, *, capillary: bool = True
    ) -> (
        tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]] | None
    ):
        return compute_phase_pressures(
            pressure=self.pressure,
            reference_phase=reference_phase,
            oil_water_capillary_pressure=self.pcow,
            gas_oil_capillary_pressure=self.pcgo,
            gas_water_capillary_pressure=self.pcgw,
            capillary_effects_enabled=capillary,
        )

    def test_an_oil_reference_subtracts_pcow_and_adds_pcgo(self) -> None:
        water, oil, gas = self.compute(FluidPhase.OIL)
        np.testing.assert_array_equal(water, self.pressure - self.pcow)
        np.testing.assert_array_equal(oil, self.pressure)
        np.testing.assert_array_equal(gas, self.pressure + self.pcgo)

    def test_a_water_reference_adds_pcgw_to_gas_only(self) -> None:
        water, oil, gas = self.compute(FluidPhase.WATER)
        np.testing.assert_array_equal(water, self.pressure)
        np.testing.assert_array_equal(oil, self.pressure)
        np.testing.assert_array_equal(gas, self.pressure + self.pcgw)

    @pytest.mark.parametrize("reference_phase", [FluidPhase.OIL, FluidPhase.WATER])
    def test_without_capillary_effects_all_phases_share_the_pressure(
        self, reference_phase: FluidPhase
    ) -> None:
        for phase_pressure in self.compute(reference_phase, capillary=False):
            np.testing.assert_array_equal(phase_pressure, self.pressure)

    def test_gas_cannot_be_the_reference(self) -> None:
        with pytest.raises(ValueError, match="oil or water"):
            self.compute(FluidPhase.GAS)

    def test_the_reference_pressure_is_not_modified(self) -> None:
        before = self.pressure.copy()
        self.compute(FluidPhase.OIL)
        self.compute(FluidPhase.WATER)
        np.testing.assert_array_equal(self.pressure, before)
