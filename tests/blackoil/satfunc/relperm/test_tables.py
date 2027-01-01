"""Tests for `bores.blackoil.satfunc.relperm.tables`."""

import numpy as np
import pytest

from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.deck import DeckFile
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


class TestEclipseRule:
    """`eclipse_rule` reads both oil curves at the oil saturation, as ECLIPSE and OPM do."""

    CONNATE_WATER = 0.2

    @classmethod
    def build(cls, rule: str) -> ThreePhaseRelPermTable:
        sw = np.linspace(cls.CONNATE_WATER, 1.0, 17)
        oil_water = TwoPhaseRelPermTable(
            wetting_phase="water",
            non_wetting_phase="oil",
            reference_saturation=sw,
            wetting_phase_relative_permeability=0.8 * np.clip((sw - 0.2) / 0.55, 0.0, 1.0) ** 2,
            non_wetting_phase_relative_permeability=np.clip((0.75 - sw) / 0.55, 0.0, 1.0) ** 2,
            reference_phase="wetting",
        )
        sg = np.linspace(0.0, 0.8, 17)
        gas_oil = TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=sg,
            wetting_phase_relative_permeability=np.clip((0.7 - sg) / 0.7, 0.0, 1.0) ** 2,
            non_wetting_phase_relative_permeability=np.clip((sg - 0.05) / 0.75, 0.0, 1.0) ** 2,
            reference_phase="non_wetting",
        )
        return ThreePhaseRelPermTable(
            oil_water_table=oil_water, gas_oil_table=gas_oil, mixing_rule=rule
        )

    @staticmethod
    def states(count: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        sw = rng.uniform(0.25, 0.6, count)
        sg = rng.uniform(0.02, 0.9 - sw)
        return sw, 1.0 - sw - sg, sg

    def test_oil_follows_the_weighted_curves_read_at_the_oil_saturation(self) -> None:
        table = self.build("eclipse_rule")
        sw, so, sg = self.states()
        from bores.blackoil.satfunc.relperm.tables import (
            query_gas_oil_system,
            query_oil_water_system,
        )

        _, kro_w = query_oil_water_system(table.oil_water_table, sw + sg)
        _, kro_g = query_gas_oil_system(
            table.gas_oil_table, sg + sw - self.CONNATE_WATER, self.CONNATE_WATER
        )
        weight = sg + sw - self.CONNATE_WATER
        expected = (sg * kro_g + (sw - self.CONNATE_WATER) * kro_w) / weight
        np.testing.assert_allclose(
            table.evaluate(water_saturation=sw, oil_saturation=so, gas_saturation=sg)["oil"],
            expected,
            rtol=1e-12,
        )

    def test_it_gives_less_oil_than_baker_between_the_two_phase_limits(self) -> None:
        sw, so, sg = self.states()
        eclipse = self.build("eclipse_rule").evaluate(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg
        )["oil"]
        baker = self.build("baker_linear_rule").evaluate(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg
        )["oil"]
        assert np.all(eclipse <= baker + 1e-12)
        assert np.any(eclipse < baker - 1e-3)

    @pytest.mark.parametrize(
        ("water", "gas"), [(CONNATE_WATER, 0.3), (0.45, 0.0)], ids=["no_mobile_water", "no_gas"]
    )
    def test_it_agrees_with_baker_at_the_two_phase_limits(self, water: float, gas: float) -> None:
        values = [
            self.build(rule).evaluate(
                water_saturation=np.array([water]),
                oil_saturation=np.array([1.0 - water - gas]),
                gas_saturation=np.array([gas]),
            )["oil"]
            for rule in ("eclipse_rule", "baker_linear_rule")
        ]
        np.testing.assert_allclose(values[0], values[1], rtol=1e-12)

    @pytest.mark.parametrize("direction", ["water", "gas"])
    def test_the_derivatives_match_finite_differences_along_the_oil_saturation(
        self, direction: str
    ) -> None:
        table = self.build("eclipse_rule")
        sw, so, sg = self.states()
        step = 1e-6
        shift = (step, 0.0) if direction == "water" else (0.0, step)
        up = table.evaluate(
            water_saturation=sw + shift[0], oil_saturation=so - step, gas_saturation=sg + shift[1]
        )["oil"]
        down = table.evaluate(
            water_saturation=sw - shift[0], oil_saturation=so + step, gas_saturation=sg - shift[1]
        )["oil"]
        derivatives = table.derivatives(water_saturation=sw, oil_saturation=so, gas_saturation=sg)
        analytic = (
            derivatives["dkro_dsw"] - derivatives["dkro_dso"]
            if direction == "water"
            else derivatives["dkro_dsg"] - derivatives["dkro_dso"]
        )
        np.testing.assert_allclose(analytic, (up - down) / (2.0 * step), rtol=1e-5, atol=1e-7)

    def test_a_model_that_reads_its_curves_at_their_own_saturation_refuses_it(self) -> None:
        from bores.blackoil.satfunc.relperm.models import BrooksCoreyRelPermTable
        from bores.errors import ValidationError

        with pytest.raises(ValidationError, match="eclipse_rule"):
            BrooksCoreyRelPermTable(
                irreducible_water_saturation=0.2,
                residual_oil_saturation_water=0.2,
                residual_oil_saturation_gas=0.1,
                residual_gas_saturation=0.05,
                mixing_rule="eclipse_rule",
            )


class TestTablesOfTwoKeywordsJoined:
    """A curve keeps the points it turns at when the other keyword does not have them."""

    @pytest.mark.parametrize(
        "system, properties, saturation",
        [
            pytest.param(
                "gas_water",
                "SGFN\n 0 0 0\n 0.2 0 0\n 0.8 1 0 /\nSWFN\n 0.2 0 0\n 0.3 0 0\n 1 1 0 /\n",
                0.7,
                id="water-in-gas",
            ),
            pytest.param(
                "gas_oil",
                "SGFN\n 0 0 0\n 0.8 1 0 /\nSOF3\n 0 0 0\n 0.3 0 0\n 0.8 1 1 /\n"
                "SWFN\n 0.2 0 0\n 1 1 0 /\n",
                0.5,
                id="oil-in-gas",
            ),
            pytest.param(
                "oil_water",
                "SWFN\n 0.2 0 0\n 1 1 0 /\nSOF2\n 0 0\n 0.3 0\n 0.8 1 /\n",
                0.7,
                id="oil-in-water",
            ),
        ],
    )
    def test_the_second_curve_is_zero_at_its_critical_saturation(
        self, system: str, properties: str, saturation: float
    ) -> None:
        phases = {
            "gas_water": "GAS\nWATER",
            "gas_oil": "GAS\nOIL\nWATER",
            "oil_water": "OIL\nWATER",
        }
        deck_file = DeckFile.from_text(
            f"RUNSPEC\nDIMENS\n 1 1 1 /\n{phases[system]}\nMETRIC\nPROPS\n{properties}"
        )

        table = TwoPhaseRelPermTable.from_deck(deck_file, system=system, keyword_family="second")

        # The water curve of a gas-water table and the oil curve of the others is the wetting
        # one, except for oil in water
        read = (
            table.get_non_wetting_phase_relative_permeability
            if system == "oil_water"
            else table.get_wetting_phase_relative_permeability
        )
        assert float(read(saturation)) == pytest.approx(0.0, abs=1e-12)
