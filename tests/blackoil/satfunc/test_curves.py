"""Tests for `bores.blackoil.satfunc.curves`: linear and smooth saturation function curves."""

import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.tables import (
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
    query_oil_water_capillary_pressure,
)
from bores.blackoil.satfunc.curves import (
    LINEAR_CURVE_KNOT_OFFSET,
    CurveInterpolation,
    build_curve_interpolant,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.scaling.endpoints import make_table_axis_buffers
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import FluidPhase
from tests.blackoil.satfunc.capillary_pressure.test_scaled import make_endpoints

SATURATIONS = np.array([0.1, 0.3, 0.31, 0.6, 0.88])
VALUES = np.array([0.0, 0.02, 0.05, 0.4, 1.0])
SEGMENT_SLOPES = np.diff(VALUES) / np.diff(SATURATIONS)
SWOF = "SWOF\n 0.2 0.0 1.0 3.0\n 0.5 0.3 0.3 1.0\n 0.9 0.8 0.0 0.0 /\n"
SGOF = "SGOF\n 0.0 0.0 1.0 0.0\n 0.5 0.6 0.1 0.5\n 0.8 1.0 0.0 1.0 /\n"


def build(curve_interpolation: CurveInterpolation) -> tuple:
    return build_curve_interpolant(
        reference_saturation=SATURATIONS,
        values=VALUES,
        curve_interpolation=curve_interpolation,
        number_of_base_points=200,
        number_of_endpoint_extra_points=30,
        spacing="cosine",
    )


def away_from_the_table_points(points: np.ndarray, *, distance: float) -> np.ndarray:
    gaps = np.abs(points[:, None] - SATURATIONS[None, :]).min(axis=1)
    return points[gaps > distance]


class TestLinearCurve:
    """A linear curve is the table's straight segments, and keeps its slope continuous."""

    def test_it_equals_linear_interpolation_between_the_points(self) -> None:
        curve, _ = build("linear")
        grid = np.linspace(0.1, 0.88, 4001)
        np.testing.assert_allclose(curve(grid), np.interp(grid, SATURATIONS, VALUES), atol=1e-9)

    def test_it_passes_through_every_point(self) -> None:
        curve, _ = build("linear")
        np.testing.assert_allclose(curve(SATURATIONS), VALUES, atol=1e-12)

    def test_its_slope_is_that_of_the_segment(self) -> None:
        _, derivative = build("linear")
        grid = away_from_the_table_points(
            np.linspace(0.1, 0.88, 801), distance=10 * LINEAR_CURVE_KNOT_OFFSET
        )
        segment = np.searchsorted(SATURATIONS, grid) - 1
        np.testing.assert_allclose(derivative(grid), SEGMENT_SLOPES[segment], rtol=1e-6)

    def test_its_slope_has_no_jump_at_a_point(self) -> None:
        _, derivative = build("linear")
        around = SATURATIONS[1] + np.linspace(-3, 3, 61) * LINEAR_CURVE_KNOT_OFFSET
        assert np.abs(np.diff(derivative(around))).max() < 0.5 * abs(
            SEGMENT_SLOPES[1] - SEGMENT_SLOPES[0]
        )

    def test_it_is_not_expanded_to_more_points(self) -> None:
        curve, _ = build("linear")
        assert len(curve.x) == 3 * len(SATURATIONS) - 2

    def test_it_stays_monotone(self) -> None:
        curve, _ = build("linear")
        assert (np.diff(curve(np.linspace(0.1, 0.88, 4001))) >= -1e-12).all()


class TestSmoothCurve:
    """A smooth curve is the monotone cubic fitted through the expanded points."""

    def test_it_is_expanded_to_more_points_than_the_table_has(self) -> None:
        curve, _ = build("smooth")
        assert len(curve.x) > 3 * len(SATURATIONS)

    def test_it_differs_from_the_straight_segments_between_the_points(self) -> None:
        curve, _ = build("smooth")
        midpoint = np.array([0.45])
        assert abs(curve(midpoint)[0] - np.interp(midpoint, SATURATIONS, VALUES)[0]) > 1e-3


def test_a_curve_interpolation_that_is_not_known_is_rejected() -> None:
    with pytest.raises(ValidationError, match="curve_interpolation"):
        build("cubic")  # type: ignore[arg-type]


class TestTables:
    """A table follows its curve interpolation, in the curves it evaluates."""

    WATER = np.array([0.2, 0.3, 0.55, 0.9])
    WETTING = np.array([0.0, 0.02, 0.2, 0.8])
    NON_WETTING = np.array([1.0, 0.6, 0.15, 0.0])
    PRESSURE = np.array([9.0, 4.0, 1.5, 0.0])

    def relperm(self, curve_interpolation: CurveInterpolation) -> TwoPhaseRelPermTable:
        return TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=self.WATER,
            wetting_phase_relative_permeability=self.WETTING,
            non_wetting_phase_relative_permeability=self.NON_WETTING,
            reference_phase="wetting",
            curve_interpolation=curve_interpolation,
            dtype=np.float64,
        )

    def capillary(self, curve_interpolation: CurveInterpolation) -> TwoPhaseCapillaryPressureTable:
        return TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=self.WATER,
            capillary_pressure=self.PRESSURE,
            reference_phase="wetting",
            curve_interpolation=curve_interpolation,
            dtype=np.float64,
        )

    def test_a_linear_relperm_table_equals_linear_interpolation_of_its_rows(self) -> None:
        table = self.relperm("linear")
        grid = np.linspace(0.2, 0.9, 701)
        np.testing.assert_allclose(
            table.get_wetting_phase_relative_permeability(grid),
            np.interp(grid, self.WATER, self.WETTING),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            table.get_non_wetting_phase_relative_permeability(grid),
            np.interp(grid, self.WATER, self.NON_WETTING),
            atol=1e-9,
        )

    def test_a_linear_relperm_table_has_the_slope_of_its_segment(self) -> None:
        table = self.relperm("linear")
        slope = table.get_wetting_phase_relative_permeability_derivative(np.array([0.4, 0.7]))
        expected = np.diff(self.WETTING) / np.diff(self.WATER)
        np.testing.assert_allclose(slope, expected[[1, 2]], rtol=1e-6)

    def test_a_linear_capillary_table_equals_linear_interpolation_of_its_rows(self) -> None:
        table = self.capillary("linear")
        grid = np.linspace(0.2, 0.9, 701)
        np.testing.assert_allclose(
            table.get_capillary_pressure(grid),  # type: ignore[arg-type]
            np.interp(grid, self.WATER, self.PRESSURE),
            atol=1e-9,
        )

    def test_a_linear_capillary_table_keeps_its_curve_when_end_points_scale_it_to_its_own(
        self,
    ) -> None:
        table = self.capillary("linear")
        grid = np.linspace(0.25, 0.85, 31)
        result = query_oil_water_capillary_pressure(
            table=table,
            water_saturation=grid,
            endpoints=make_endpoints(
                connate_water=0.2,
                capillary_connate_water=0.2,
                maximum_water=0.9,
            ),
            axis_buffers=make_table_axis_buffers(size=64, dtype=np.float64),
        )
        np.testing.assert_allclose(result, np.interp(grid, self.WATER, self.PRESSURE), atol=1e-6)

    def test_the_two_options_give_different_curves(self) -> None:
        grid = np.array([0.4])
        linear = self.relperm("linear").get_wetting_phase_relative_permeability(grid)
        smooth = self.relperm("smooth").get_wetting_phase_relative_permeability(grid)
        assert abs(float(linear[0]) - float(smooth[0])) > 1e-4

    def test_converting_units_keeps_the_option(self) -> None:
        from bores.types import UnitSystem

        converted = self.capillary("linear").convert(UnitSystem.SI)
        assert converted.curve_interpolation == "linear"

    def test_a_curve_interpolation_that_is_not_known_is_rejected_by_a_table(self) -> None:
        with pytest.raises(ValidationError, match="curve_interpolation"):
            self.relperm("cubic")  # type: ignore[arg-type]


class TestFromDeck:
    """The option reaches every table a deck's saturation functions build."""

    @pytest.mark.parametrize("curve_interpolation", ["linear", "smooth"])
    def test_every_table_of_a_region_has_it(self, curve_interpolation: CurveInterpolation) -> None:
        satfunc = SatFunc.from_deck(
            DeckFile("METRIC\n" + SWOF + SGOF + "\n"),
            curve_interpolation=curve_interpolation,
            dtype=np.float64,
        )
        relperm = satfunc[1].relative_permeability
        capillary = satfunc[1].capillary_pressure
        assert isinstance(relperm, ThreePhaseRelPermTable)
        assert isinstance(capillary, ThreePhaseCapillaryPressureTable)
        assert relperm.oil_water_table.curve_interpolation == curve_interpolation
        assert relperm.gas_oil_table.curve_interpolation == curve_interpolation
        assert capillary.oil_water_table.curve_interpolation == curve_interpolation
        assert capillary.gas_oil_table.curve_interpolation == curve_interpolation

    def test_a_linear_deck_table_equals_linear_interpolation_of_its_rows(self) -> None:
        satfunc = SatFunc.from_deck(
            DeckFile("METRIC\n" + SWOF + SGOF + "\n"),
            curve_interpolation="linear",
            dtype=np.float64,
        )
        relperm = satfunc[1].relative_permeability
        assert isinstance(relperm, ThreePhaseRelPermTable)
        grid = np.linspace(0.2, 0.9, 201)
        np.testing.assert_allclose(
            relperm.oil_water_table.get_wetting_phase_relative_permeability(grid),
            np.interp(grid, [0.2, 0.5, 0.9], [0.0, 0.3, 0.8]),
            atol=1e-9,
        )

    def test_a_deck_without_the_option_has_the_default(self) -> None:
        from bores.blackoil.satfunc.curves import DEFAULT_CURVE_INTERPOLATION

        satfunc = SatFunc.from_deck(DeckFile("METRIC\n" + SWOF + SGOF + "\n"), dtype=np.float64)
        relperm = satfunc[1].relative_permeability
        assert isinstance(relperm, ThreePhaseRelPermTable)
        assert relperm.oil_water_table.curve_interpolation == DEFAULT_CURVE_INTERPOLATION
