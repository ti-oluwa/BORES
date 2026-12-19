"""Tests for `bores.blackoil.satfunc.capillary_pressure.tables`."""

import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.types import FluidPhase, NumberArray, OneDimension, UnitSystem
from tests.blackoil.satfunc.capillary_pressure.test_scaled import make_gas_water


class TestTwoPhaseCapillaryPressureTable:
    """A two-phase capillary pressure table accepts lists and evaluates arrays."""

    def test_capillary_pressure_table_accepts_lists_and_evaluates_arrays(self) -> None:
        table = TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=[0.2, 0.5, 0.8],
            capillary_pressure=[5.0, 1.0, 0.0],
            reference_phase="wetting",
        )
        values = table.get_capillary_pressure(np.array([[0.3, 0.6], [0.4, 0.7]]))
        assert values.shape == (2, 2)


class TestTabularCurveBehaviour:
    """A tabulated curve passes through its rows, keeps their shape and converts with its units."""

    SATURATIONS = np.array([0.2, 0.3, 0.4, 0.6, 0.8])
    PRESSURES = np.array([8.0, 3.0, 1.5, 0.4, 0.0])

    def make(self) -> TwoPhaseCapillaryPressureTable:
        return TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=self.SATURATIONS,
            capillary_pressure=self.PRESSURES,
            reference_phase="wetting",
            dtype=np.float64,
        )

    def test_it_passes_through_every_row_of_the_table(self) -> None:
        values = self.make().get_capillary_pressure(self.SATURATIONS)
        np.testing.assert_allclose(values, self.PRESSURES, atol=1e-3)

    def test_a_table_that_falls_with_water_saturation_never_rises_between_rows(self) -> None:
        values = self.make().get_capillary_pressure(np.linspace(0.2, 0.8, 601))
        assert (np.diff(values) <= 1e-12).all()

    def test_it_holds_the_end_values_outside_the_table(self) -> None:
        values = self.make().get_capillary_pressure(np.array([0.0, 0.1, 0.95, 1.0]))
        np.testing.assert_allclose(values, [8.0, 8.0, 0.0, 0.0], atol=1e-9)

    def test_its_derivative_matches_finite_differences(self) -> None:
        table = self.make()
        points = np.array([0.25, 0.35, 0.5, 0.7])
        step = 1e-6
        expected = (
            table.get_capillary_pressure(points + step)
            - table.get_capillary_pressure(points - step)
        ) / (2.0 * step)
        np.testing.assert_allclose(
            table.get_capillary_pressure_derivative(points), expected, rtol=1e-5
        )

    def test_converting_units_rescales_the_pressures_and_leaves_the_saturations(self) -> None:
        metric = self.make().convert(UnitSystem.METRIC)
        np.testing.assert_allclose(
            metric.get_capillary_pressure(self.SATURATIONS),
            self.PRESSURES * 0.0689475729,
            atol=1e-4,
        )
        np.testing.assert_allclose(metric.reference_saturation, self.SATURATIONS)


class TestGasWaterCapillaryDerivative:
    """`dpcgw_dsg` is the total derivative of `Pcgw` along `Sw = 1 - Sg`, whichever axis the table has."""

    @pytest.mark.parametrize("axis", ["gas", "water"])
    def test_it_matches_a_finite_difference_over_gas_saturation(self, axis: str) -> None:
        table = make_gas_water(axis)
        sg = np.array([0.13, 0.27, 0.41, 0.55])
        step = 1e-6

        def pressure(gas: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
            return table.evaluate(
                water_saturation=1.0 - gas, oil_saturation=0.0 * gas, gas_saturation=gas
            )["gas_water"]

        slope = table.derivatives(
            water_saturation=1.0 - sg, oil_saturation=0.0 * sg, gas_saturation=sg
        )["dpcgw_dsg"]
        numerical = (pressure(sg + step) - pressure(sg - step)) / (2.0 * step)
        np.testing.assert_allclose(slope, numerical, rtol=1e-6)
