"""Tests for `bores.blackoil.satfunc.relperm.tables`."""

import numpy as np
import pytest

from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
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


class TestCriticalSaturationsOfTabulatedCurves:
    """Critical saturations are where the relative permeabilities stop or start, not the axis ends."""

    @staticmethod
    def water_oil_table() -> TwoPhaseRelPermTable:
        # A `SWOF`-shaped table: connate water 0.2, oil immobile above Sw = 0.75, run on to 1.
        sw = np.linspace(0.2, 1.0, 17)
        return TwoPhaseRelPermTable(
            wetting_phase="water",
            non_wetting_phase="oil",
            reference_saturation=sw,
            wetting_phase_relative_permeability=0.8 * np.clip((sw - 0.2) / 0.55, 0.0, 1.0) ** 2,
            non_wetting_phase_relative_permeability=np.clip((0.75 - sw) / 0.55, 0.0, 1.0) ** 2,
            reference_phase="wetting",
        )

    @staticmethod
    def gas_oil_table() -> TwoPhaseRelPermTable:
        # A `SGOF`-shaped table: gas flows above Sg = 0.05, oil stops flowing at Sg = 0.7.
        sg = np.linspace(0.0, 0.8, 17)
        return TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=sg,
            wetting_phase_relative_permeability=np.clip((0.7 - sg) / 0.7, 0.0, 1.0) ** 2,
            non_wetting_phase_relative_permeability=np.clip((sg - 0.05) / 0.75, 0.0, 1.0) ** 2,
            reference_phase="non_wetting",
        )

    def test_residual_oil_to_water_is_where_oil_stops_flowing(self) -> None:
        table = self.water_oil_table()
        assert table.get_connate_water_saturation() == pytest.approx(0.2)
        assert table.get_residual_oil_saturation_water() == pytest.approx(0.25)

    def test_critical_gas_is_where_gas_starts_flowing(self) -> None:
        assert self.gas_oil_table().get_residual_gas_saturation() == pytest.approx(0.05)

    def test_residual_oil_to_gas_is_where_oil_stops_flowing_less_the_connate_water(self) -> None:
        from bores.blackoil.satfunc.relperm.tables import resolve_residual_oil_saturation_gas

        table = self.gas_oil_table()
        assert table.get_residual_oil_saturation_gas() == pytest.approx(0.3)
        assert resolve_residual_oil_saturation_gas(table, 0.2) == pytest.approx(0.1)


class TestSaturationAxisEndpoints:
    """The critical and maximum saturations of a table are read off its curves and its axis."""

    @staticmethod
    def water_oil_table(*, oil_axis: bool = False) -> TwoPhaseRelPermTable:
        # Connate water 0.2, krw is zero up to Swcr = 0.3, and the axis runs on to Sw = 0.95.
        sw = np.linspace(0.2, 0.95, 16)
        krw = 0.8 * np.clip((sw - 0.3) / 0.45, 0.0, 1.0) ** 2
        kro = np.clip((0.75 - sw) / 0.55, 0.0, 1.0) ** 2
        if not oil_axis:
            return TwoPhaseRelPermTable(
                wetting_phase="water",
                non_wetting_phase="oil",
                reference_saturation=sw,
                wetting_phase_relative_permeability=krw,
                non_wetting_phase_relative_permeability=kro,
                reference_phase="wetting",
            )
        return TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="water",
            reference_saturation=(1.0 - sw)[::-1],
            wetting_phase_relative_permeability=kro[::-1],
            non_wetting_phase_relative_permeability=krw[::-1],
            reference_phase="wetting",
        )

    @pytest.mark.parametrize("oil_axis", [False, True])
    def test_critical_and_maximum_water_do_not_depend_on_the_axis_phase(
        self, oil_axis: bool
    ) -> None:
        table = self.water_oil_table(oil_axis=oil_axis)
        assert table.get_connate_water_saturation() == pytest.approx(0.2)
        assert table.get_critical_water_saturation() == pytest.approx(0.3)
        assert table.get_maximum_water_saturation() == pytest.approx(0.95)

    def test_gas_axis_ends_are_the_smallest_and_largest_gas_saturation(self) -> None:
        sg = np.linspace(0.02, 0.75, 12)
        table = TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=sg,
            wetting_phase_relative_permeability=np.clip((0.7 - sg) / 0.7, 0.0, 1.0),
            non_wetting_phase_relative_permeability=np.clip((sg - 0.1) / 0.65, 0.0, 1.0),
            reference_phase="non_wetting",
        )
        assert table.get_connate_gas_saturation() == pytest.approx(0.02)
        assert table.get_maximum_gas_saturation() == pytest.approx(0.75)

    def test_a_three_phase_table_takes_the_ends_of_its_sub_tables(self) -> None:
        sg = np.linspace(0.0, 0.8, 17)
        gas_oil = TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=(0.8 - sg)[::-1],
            wetting_phase_relative_permeability=np.clip((0.7 - sg) / 0.7, 0.0, 1.0)[::-1] ** 2,
            non_wetting_phase_relative_permeability=np.clip((sg - 0.05) / 0.75, 0.0, 1.0)[::-1]
            ** 2,
            reference_phase="wetting",
        )
        table = ThreePhaseRelPermTable(
            oil_water_table=self.water_oil_table(), gas_oil_table=gas_oil, mixing_rule="min_rule"
        )
        endpoints = table.get_saturation_endpoints()
        assert endpoints.critical_water == pytest.approx(0.3)
        assert endpoints.maximum_water == pytest.approx(0.95)
        # The gas-oil table is indexed by oil saturation, which runs from 0 to 0.8, so connate
        # water of 0.2 leaves gas between 0 and 1 - 0.2 - 0.
        assert endpoints.connate_gas == pytest.approx(0.0)
        assert endpoints.maximum_gas == pytest.approx(0.8)
