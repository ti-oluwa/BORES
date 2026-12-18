"""Tests for `bores.blackoil.satfunc.relperm.tables`."""

import numpy as np

from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
from bores.types import FluidPhase


class TestTwoPhaseRelPermTable:
    """A two-phase relative permeability table accepts lists and evaluates arrays."""

    def test_relperm_table_accepts_lists_and_evaluates_arrays(self) -> None:
        table = TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=[0.2, 0.5, 0.8],
            wetting_phase_relative_permeability=[0.0, 0.3, 1.0],
            non_wetting_phase_relative_permeability=[1.0, 0.4, 0.0],
            reference_phase="wetting",
        )
        values = table.get_wetting_phase_relative_permeability(np.array([[0.3, 0.6], [0.4, 0.7]]))
        assert values.shape == (2, 2)


class TestTabularCurveBehaviour:
    """A tabulated curve passes through its rows and keeps their shape."""

    SATURATIONS = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    WATER = np.array([0.0, 0.02, 0.07, 0.15, 0.28, 0.45, 0.8])
    OIL = np.array([1.0, 0.7, 0.42, 0.22, 0.08, 0.02, 0.0])

    def make(self) -> TwoPhaseRelPermTable:
        return TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=self.SATURATIONS,
            wetting_phase_relative_permeability=self.WATER,
            non_wetting_phase_relative_permeability=self.OIL,
            reference_phase="wetting",
            dtype=np.float64,
        )

    def test_it_passes_through_every_row_of_both_curves(self) -> None:
        table = self.make()
        np.testing.assert_allclose(
            table.get_wetting_phase_relative_permeability(self.SATURATIONS), self.WATER, atol=1e-4
        )
        np.testing.assert_allclose(
            table.get_non_wetting_phase_relative_permeability(self.SATURATIONS),
            self.OIL,
            atol=1e-4,
        )

    def test_a_rising_curve_never_falls_and_a_falling_one_never_rises(self) -> None:
        table = self.make()
        grid = np.linspace(0.2, 0.8, 1201)
        assert (np.diff(table.get_wetting_phase_relative_permeability(grid)) >= -1e-12).all()
        assert (np.diff(table.get_non_wetting_phase_relative_permeability(grid)) <= 1e-12).all()

    def test_the_curves_stay_between_zero_and_their_table_maxima(self) -> None:
        table = self.make()
        grid = np.linspace(0.2, 0.8, 1201)
        water = table.get_wetting_phase_relative_permeability(grid)
        oil = table.get_non_wetting_phase_relative_permeability(grid)
        assert water.min() >= -1e-12 and water.max() <= self.WATER.max() + 1e-12
        assert oil.min() >= -1e-12 and oil.max() <= self.OIL.max() + 1e-12

    def test_it_holds_the_end_values_outside_the_table(self) -> None:
        table = self.make()
        outside = np.array([0.0, 0.1, 0.9, 1.0])
        np.testing.assert_allclose(
            table.get_wetting_phase_relative_permeability(outside), [0.0, 0.0, 0.8, 0.8], atol=1e-9
        )
        np.testing.assert_allclose(
            table.get_non_wetting_phase_relative_permeability(outside),
            [1.0, 1.0, 0.0, 0.0],
            atol=1e-9,
        )

    def test_the_derivative_of_the_non_wetting_curve_matches_finite_differences(self) -> None:
        table = self.make()
        points = np.array([0.25, 0.35, 0.55, 0.75])
        step = 1e-6
        expected = (
            table.get_non_wetting_phase_relative_permeability(points + step)
            - table.get_non_wetting_phase_relative_permeability(points - step)
        ) / (2.0 * step)
        np.testing.assert_allclose(
            table.get_non_wetting_phase_relative_permeability_derivative(points),
            expected,
            rtol=1e-5,
        )
