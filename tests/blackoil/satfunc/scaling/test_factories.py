"""Tests for `bores.blackoil.satfunc.scaling.factories`: resolving the end-points of every cell."""

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable
from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.deck import DeckFile
from bores.reservoir.regions import group_cells_by_region
from bores.reservoir.rock.model import Rock
from tests.blackoil.satfunc.relperm.test_scaled import make_gas_oil, make_oil_water

HEADER = "METRIC\nSPECGRID\n 4 1 1 1 F /\nPORO\n 0.2 0.2 0.2 0.2 /\nPERMX\n 100 100 100 100 /\n"
REGIONS = np.array([1, 1, 2, 2], dtype=np.int32)


class Grid:
    n_cells = 4


def make_satfunc() -> SatFunc:
    table = ThreePhaseRelPermTable(
        oil_water_table=make_oil_water("water"),
        gas_oil_table=make_gas_oil("oil"),
        mixing_rule="min_rule",
    )
    return SatFunc(tables={1: SatFuncTables(table), 2: SatFuncTables(table)})


def make_rock(extra: str = "", *, scaling: bool | None = None, endscale: bool = True) -> Rock:
    text = HEADER + ("ENDSCALE\n /\n" if endscale else "") + extra
    return Rock.from_deck(
        DeckFile(text),
        grid=Grid(),  # type: ignore[arg-type]
        satfunc=make_satfunc(),
        saturation_region=REGIONS,
        endpoint_scaling=scaling,
    )


class TestBuildEndpointScaling:
    """Every cell's end-points come from the deck, and from its table where the deck is silent."""

    def test_a_deck_without_endscale_is_not_scaled(self) -> None:
        rock = make_rock("SWL\n 0.1 0.1 0.2 0.2 /\n", endscale=False)
        assert (
            build_endpoint_scaling(rock=rock, satfunc=make_satfunc(), saturation_region=REGIONS)
            is None
        )

    def test_a_rock_left_to_decide_is_not_scaled_when_it_has_its_tables_end_points(
        self,
    ) -> None:
        rock = attrs.evolve(make_rock(), endpoint_scaling=None)
        assert (
            build_endpoint_scaling(rock=rock, satfunc=make_satfunc(), saturation_region=REGIONS)
            is None
        )

    def test_an_array_overrides_its_table_and_the_rest_is_the_tables(self) -> None:
        rock = make_rock("SWCR\n 0.3 0.3 0.35 0.35 /\nKRW\n 0.5 0.6 0.7 0.8 /\n")
        scaling = build_endpoint_scaling(
            rock=rock, satfunc=make_satfunc(), saturation_region=REGIONS
        )
        assert scaling is not None
        endpoints = scaling.drainage
        np.testing.assert_allclose(endpoints.critical_water, [0.3, 0.3, 0.35, 0.35], atol=1e-6)
        np.testing.assert_allclose(
            endpoints.maximum_water_relperm, [0.5, 0.6, 0.7, 0.8], atol=1e-6
        )
        # SWL was not given, so it is the table's, and one value stands for every cell.
        assert endpoints.connate_water.shape == (1,)
        assert endpoints.connate_water[0] == pytest.approx(0.2)
        assert endpoints.maximum_gas_relperm.shape == (1,)
        assert np.isnan(endpoints.maximum_gas_relperm[0])

    def test_the_capillary_curves_start_at_the_connate_saturations_unless_given(self) -> None:
        rock = make_rock("SWL\n 0.1 0.1 0.1 0.1 /\nSWLPC\n 0.15 0.15 0.15 0.15 /\n")
        scaling = build_endpoint_scaling(
            rock=rock, satfunc=make_satfunc(), saturation_region=REGIONS
        )
        assert scaling is not None
        assert scaling.drainage.connate_water[0] == pytest.approx(0.1)
        assert scaling.drainage.capillary_connate_water[0] == pytest.approx(0.15)

    def test_scaling_forced_on_keeps_the_end_points_even_when_they_are_the_tables(self) -> None:
        scaling = build_endpoint_scaling(
            rock=make_rock(scaling=True), satfunc=make_satfunc(), saturation_region=REGIONS
        )
        assert scaling is not None


class TestGroupedEndpoints:
    """A group whose cells use their table's own end-points is read without scaling."""

    def groups(self, extra: str):
        rock = make_rock(extra)
        satfunc = make_satfunc()
        scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=REGIONS)
        assert scaling is not None
        region_groups = group_cells_by_region(saturation_region=REGIONS)
        return scaling.for_groups(region_groups=region_groups, satfunc=satfunc), region_groups

    def test_only_the_group_with_its_own_end_points_goes_unscaled(self) -> None:
        grouped, region_groups = self.groups("SWCR\n 0.3 0.3 0.25 0.25 /\n")
        assert region_groups.saturation_regions == (1, 2)
        first, second = grouped.drainage
        assert first is not None
        np.testing.assert_allclose(first.critical_water, 0.3, atol=1e-6)
        assert second is None

    def test_a_relative_permeability_value_scales_its_group(self) -> None:
        grouped, _ = self.groups("KRW\n 0.5 0.5 0.9 0.9 /\n")
        assert all(group is not None for group in grouped.drainage)

    def test_the_axis_buffers_hold_the_largest_group(self) -> None:
        grouped, _ = self.groups("KRW\n 0.5 0.5 0.9 0.9 /\n")
        assert grouped.axis_buffers.axis_saturation.shape[0] >= 2


class TestParametricOverrides:
    """A parametric model is evaluated with each cell's end-points, the water one of its
    relative permeability being SWCR and the water one of its capillary pressure SWLPC."""

    SWL, SWCR = 0.15, 0.25

    def evaluate(self, *, scaled: bool) -> tuple[dict[str, float], dict[str, float]]:
        from bores.blackoil.caches.satfunc import compute_satfunc_cache
        from bores.blackoil.satfunc.capillary_pressure.models.brooks_corey import (
            BrooksCoreyCapillaryPressureTable,
        )
        from bores.blackoil.satfunc.relperm.models.brooks_corey import BrooksCoreyRelPermTable

        own = dict(
            residual_oil_saturation_water=0.2,
            residual_oil_saturation_gas=0.1,
            residual_gas_saturation=0.05,
        )
        relperm = BrooksCoreyRelPermTable(
            water_exponent=2.0,
            oil_exponent=2.0,
            gas_exponent=2.0,
            irreducible_water_saturation=0.2,
            **own,
        )
        capillary = BrooksCoreyCapillaryPressureTable(
            irreducible_water_saturation=0.2,
            oil_water_entry_pressure_water_wet=5.0,
            oil_water_pore_size_distribution_index_water_wet=2.0,
            **own,
        )
        satfunc = SatFunc(tables={1: SatFuncTables(relperm, capillary)})
        sw = np.full(4, 0.5)
        so, sg = np.full(4, 0.45), np.full(4, 0.05)
        regions = np.ones(4, dtype=np.int32)
        if scaled:
            rock = make_rock(
                "SWL\n 0.15 0.15 0.15 0.15 /\nSWCR\n 0.25 0.25 0.25 0.25 /\n"
                "SOWCR\n 0.2 0.2 0.2 0.2 /\n",
            )
            scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=regions)
            assert scaling is not None
            groups = group_cells_by_region(saturation_region=regions)
            endpoints = scaling.for_groups(region_groups=groups, satfunc=satfunc)
        else:
            groups, endpoints = group_cells_by_region(saturation_region=regions), None
        cache = compute_satfunc_cache(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            endpoints=endpoints,
            dtype=np.float64,
        )
        return (
            dict(
                krw=cache.water_relative_permeability[0],
                pcow=cache.oil_water_capillary_pressure[0],
            ),
            dict(relperm=relperm, capillary=capillary, sw=sw, so=so, sg=sg),
        )

    def test_relative_permeability_reads_swcr_and_capillary_pressure_reads_swl(self) -> None:
        result, models = self.evaluate(scaled=True)
        arguments = dict(
            water_saturation=models["sw"][:1],
            oil_saturation=models["so"][:1],
            gas_saturation=models["sg"][:1],
            residual_oil_saturation_water=0.2,
            residual_oil_saturation_gas=0.1,
            residual_gas_saturation=0.05,
        )
        krw = models["relperm"].evaluate(irreducible_water_saturation=self.SWCR, **arguments)
        pcow = models["capillary"].evaluate(irreducible_water_saturation=self.SWL, **arguments)
        assert result["krw"] == pytest.approx(krw["water"][0], rel=1e-6)
        assert result["pcow"] == pytest.approx(pcow["oil_water"][0], rel=1e-6)
        # The two water end-points differ, so swapping them would show
        swapped = models["capillary"].evaluate(irreducible_water_saturation=self.SWCR, **arguments)
        assert result["pcow"] != pytest.approx(swapped["oil_water"][0], rel=1e-6)

    def test_scaling_off_leaves_the_model_its_own_parameters(self) -> None:
        result, models = self.evaluate(scaled=False)
        krw = models["relperm"].evaluate(
            water_saturation=models["sw"][:1],
            oil_saturation=models["so"][:1],
            gas_saturation=models["sg"][:1],
        )
        assert result["krw"] == pytest.approx(krw["water"][0], rel=1e-6)


class TestParametricMaxima:
    """A cell's KRW and KRG replace a parametric model's maxima; one the deck leaves out keeps
    the model's."""

    def test_cells_take_their_own_maxima_and_the_rest_keep_the_models(self) -> None:
        from bores.blackoil.caches.satfunc import compute_satfunc_cache
        from bores.blackoil.satfunc.relperm.models.brooks_corey import BrooksCoreyRelPermTable

        relperm = BrooksCoreyRelPermTable(
            water_exponent=2.0,
            oil_exponent=2.0,
            gas_exponent=2.0,
            irreducible_water_saturation=0.2,
            residual_oil_saturation_water=0.2,
            residual_oil_saturation_gas=0.1,
            residual_gas_saturation=0.05,
            maximum_water_relperm=0.9,
            maximum_oil_relperm=0.8,
        )
        satfunc = SatFunc(
            tables={1: SatFuncTables(relperm, None), 2: SatFuncTables(relperm, None)}
        )
        regions = REGIONS
        rock = make_rock(
            "SWL\n 0.2 /\nSWCR\n 0.2 /\nSOWCR\n 0.2 /\nSOGCR\n 0.1 /\nSGCR\n 0.05 /\n"
            "KRW\n 0.4 0.5 0.6 0.7 /\nKRG\n 0.3 /\n"
        )
        scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=regions)
        assert scaling is not None
        groups = group_cells_by_region(saturation_region=regions)
        cache = compute_satfunc_cache(
            water_saturation=np.full(4, 0.6),
            oil_saturation=np.full(4, 0.25),
            gas_saturation=np.full(4, 0.15),
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            endpoints=scaling.for_groups(region_groups=groups, satfunc=satfunc),
            dtype=np.float64,
        )
        for i, krw_max in enumerate([0.4, 0.5, 0.6, 0.7]):
            expected = BrooksCoreyRelPermTable(
                water_exponent=2.0,
                oil_exponent=2.0,
                gas_exponent=2.0,
                irreducible_water_saturation=0.2,
                residual_oil_saturation_water=0.2,
                residual_oil_saturation_gas=0.1,
                residual_gas_saturation=0.05,
                maximum_water_relperm=krw_max,
                maximum_oil_relperm=0.8,
                maximum_gas_relperm=0.3,
            ).evaluate(water_saturation=0.6, oil_saturation=0.25, gas_saturation=0.15)
            assert cache.water_relative_permeability[i] == pytest.approx(
                expected["water"], rel=1e-6
            )
            assert cache.gas_relative_permeability[i] == pytest.approx(expected["gas"], rel=1e-6)
            assert cache.oil_relative_permeability[i] == pytest.approx(expected["oil"], rel=1e-6)


def make_capillary_satfunc() -> SatFunc:
    from bores.blackoil.satfunc.capillary_pressure.tables import ThreePhaseCapillaryPressureTable
    from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
        make_gas_oil as make_gas_oil_pressure,
    )
    from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
        make_oil_water as make_oil_water_pressure,
    )

    relperm = ThreePhaseRelPermTable(
        oil_water_table=make_oil_water("water"),
        gas_oil_table=make_gas_oil("oil"),
        mixing_rule="min_rule",
    )
    pressure = ThreePhaseCapillaryPressureTable(
        oil_water_table=make_oil_water_pressure("water"),
        gas_oil_table=make_gas_oil_pressure("gas"),
    )
    return SatFunc(
        tables={
            1: SatFuncTables(relperm, capillary_pressure=pressure),
            2: SatFuncTables(relperm, capillary_pressure=pressure),
        }
    )


def j_function_heights(deck: str, *, unit: str = "METRIC") -> tuple[np.ndarray, np.ndarray]:
    """`PCW` and `PCG` of the four cells that the deck's `JFUNC` gives, and the tables' largest J."""
    rock = Rock.from_deck(
        DeckFile(HEADER.replace("METRIC", unit) + deck),
        grid=Grid(),  # type: ignore[arg-type]
        satfunc=make_capillary_satfunc(),
        saturation_region=REGIONS,
    )
    scaling = build_endpoint_scaling(
        rock=rock, satfunc=make_capillary_satfunc(), saturation_region=REGIONS
    )
    assert scaling is not None
    drainage = scaling.drainage
    shape = (4,)
    return (
        np.broadcast_to(drainage.maximum_oil_water_capillary_pressure, shape),
        np.broadcast_to(drainage.maximum_gas_oil_capillary_pressure, shape),
    )


def table_maxima() -> tuple[float, float]:
    from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
        make_gas_oil as make_gas_oil_pressure,
    )
    from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
        make_oil_water as make_oil_water_pressure,
    )

    return (
        float(np.max(np.abs(make_oil_water_pressure("water").capillary_pressure))),
        float(np.max(np.abs(make_gas_oil_pressure("gas").capillary_pressure))),
    )


class TestJFunctionHeights:
    """`JFUNC` turns each cell's porosity and permeability into the height of its curves."""

    def test_the_height_follows_the_hand_value_in_metric(self) -> None:
        water_maximum, _ = table_maxima()
        pcw, _ = j_function_heights("JFUNC\n WATER 30 /\n")
        expected = water_maximum * 30.0 * 0.318316 * np.sqrt(0.2 / 100.0)
        np.testing.assert_allclose(pcw, expected, rtol=1e-5)

    def test_the_height_follows_the_hand_value_in_field(self) -> None:
        water_maximum, _ = table_maxima()
        pcw, _ = j_function_heights("JFUNC\n WATER 30 /\n", unit="FIELD")
        expected = water_maximum * 30.0 * 4.61678 * np.sqrt(0.2 / 100.0)
        np.testing.assert_allclose(pcw, expected, rtol=1e-5)

    @pytest.mark.parametrize(
        ("direction", "permeability"),
        [("X", 100.0), ("Y", 400.0), ("Z", 25.0), ("XY", 250.0), ("", 250.0)],
    )
    def test_the_direction_picks_the_permeability(
        self, direction: str, permeability: float
    ) -> None:
        water_maximum, _ = table_maxima()
        pcw, _ = j_function_heights(
            f"PERMY\n 400 400 400 400 /\nPERMZ\n 25 25 25 25 /\n"
            f"JFUNC\n WATER 30 1* 0.5 0.5 {direction or 'XY'} /\n"
        )
        expected = water_maximum * 30.0 * 0.318316 * np.sqrt(0.2 / permeability)
        np.testing.assert_allclose(pcw, expected, rtol=1e-5)

    def test_the_exponents_are_the_decks(self) -> None:
        water_maximum, _ = table_maxima()
        pcw, _ = j_function_heights("JFUNC\n WATER 30 1* 0.3 0.7 /\n")
        expected = water_maximum * 30.0 * 0.318316 * 0.2**0.7 / 100.0**0.3
        np.testing.assert_allclose(pcw, expected, rtol=1e-5)

    def test_both_curves_use_their_own_surface_tension(self) -> None:
        water_maximum, gas_maximum = table_maxima()
        pcw, pcg = j_function_heights("JFUNC\n BOTH 30 20 /\n")
        factor = 0.318316 * np.sqrt(0.2 / 100.0)
        np.testing.assert_allclose(pcw, water_maximum * 30.0 * factor, rtol=1e-5)
        np.testing.assert_allclose(pcg, gas_maximum * 20.0 * factor, rtol=1e-5)

    def test_water_curves_leave_the_gas_curve_to_its_table(self) -> None:
        _, pcg = j_function_heights("JFUNC\n WATER 30 /\n")
        assert np.isnan(pcg).all()

    def test_gas_curves_leave_the_water_curve_to_its_table(self) -> None:
        pcw, _ = j_function_heights("JFUNC\n GAS 1* 20 /\n")
        assert np.isnan(pcw).all()

    def test_a_cell_without_permeability_holds_no_pressure(self) -> None:
        pcw, _ = j_function_heights("EQUALS\n PERMX 0 1 1 1 1 1 1 /\n/\nJFUNC\n WATER 30 /\n")
        assert pcw[0] == 0.0
        assert np.all(pcw[1:] > 0.0)

    def test_a_given_pcw_wins_and_is_warned_about(self) -> None:
        with pytest.warns(UserWarning, match="`PCW` or `PCG` is given in 2 cell"):
            pcw, _ = j_function_heights("EQUALS\n PCW 7 1 2 1 1 1 1 /\n/\nJFUNC\n WATER 30 /\n")
        np.testing.assert_allclose(pcw[:2], 7.0)
        assert np.all(pcw[2:] != 7.0)

    def test_a_missing_surface_tension_is_rejected(self) -> None:
        from bores.errors import ValidationError

        with pytest.raises(ValidationError, match="surface tension"):
            j_function_heights("JFUNC\n WATER /\n")


class TestJFunctionUnitsAgree:
    def test_the_same_rock_gives_the_same_pressure_in_both_unit_systems(self) -> None:
        from bores.types import UnitSystem
        from bores.units import get_conversion_factors

        deck = "PERMY\n 300 300 300 300 /\nJFUNC\n BOTH 30 20 /\n"
        metric = j_function_heights(deck, unit="METRIC")
        field = j_function_heights(deck, unit="FIELD")
        to_metric = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)["pressure"]
        for in_metric, in_field in zip(metric, field, strict=True):
            np.testing.assert_allclose(in_metric, in_field * to_metric, rtol=1e-6)


class TestRockAgainstSatfunc:
    """`JFUNC` and `SWATINIT` are reported where a region has no curve for them to scale."""

    def report(self, deck: str, satfunc: SatFunc) -> list[str]:
        from bores.blackoil.satfunc.scaling.factories import check_capillary_keywords_have_curves
        from bores.validation import ValidationReport

        rock = Rock.from_deck(
            DeckFile(HEADER + deck),
            grid=Grid(),  # type: ignore[arg-type]
            satfunc=make_capillary_satfunc(),
            saturation_region=REGIONS,
        )
        report = ValidationReport()
        check_capillary_keywords_have_curves(
            rock=rock, satfunc=satfunc, saturation_region=REGIONS, report=report
        )
        return [str(issue) for issue in report.warnings]

    def test_tabulated_curves_give_nothing_to_report(self) -> None:
        found = self.report(
            "JFUNC\n BOTH 30 20 /\nSWATINIT\n 0.3 0.3 0.3 0.3 /\n", make_capillary_satfunc()
        )
        assert found == []

    def test_regions_without_a_capillary_pressure_curve_are_reported_once_for_each_keyword(
        self,
    ) -> None:
        found = self.report("JFUNC\n BOTH 30 20 /\nSWATINIT\n 0.3 0.3 0.3 0.3 /\n", make_satfunc())
        for curve in ("oil-water", "gas-oil"):
            matching = [m for m in found if f"scales the {curve} curve" in m]
            assert len(matching) == 1
            assert "(2 in all)" in matching[0]
        matching = [m for m in found if "`SWATINIT` is given in saturation region(s)" in m]
        assert len(matching) == 1
        assert "(2 in all)" in matching[0]

    def test_a_deck_with_neither_keyword_reports_nothing(self) -> None:
        assert self.report("", make_satfunc()) == []
