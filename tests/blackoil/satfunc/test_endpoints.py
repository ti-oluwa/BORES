"""Tests for `bores.blackoil.satfunc.endpoints`: resolving the end-points of every cell."""

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.endpoints import build_endpoint_scaling
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable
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

    def test_the_scratch_holds_the_largest_group(self) -> None:
        grouped, _ = self.groups("KRW\n 0.5 0.5 0.9 0.9 /\n")
        assert grouped.scratch.axis_saturation.shape[0] >= 2


class TestUnscaledTables:
    """Scaling that cannot reach a region's curves says so instead of being skipped silently."""

    def test_a_region_that_is_not_a_tabulated_three_phase_table_is_named(self) -> None:
        from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable

        satfunc = make_satfunc()
        parametric = SatFuncTables(
            TwoPhaseRelPermTable(
                wetting_phase="water",
                non_wetting_phase="oil",
                reference_saturation=[0.2, 0.5, 0.8],
                wetting_phase_relative_permeability=[0.0, 0.3, 1.0],
                non_wetting_phase_relative_permeability=[1.0, 0.4, 0.0],
                reference_phase="wetting",
            )
        )
        mixed = SatFunc(tables={1: satfunc.region(1), 2: parametric})
        rock = make_rock("KRW\n 0.5 0.5 0.9 0.9 /\n")
        with pytest.warns(UserWarning, match=r"regions \[2\]"):
            build_endpoint_scaling(rock=rock, satfunc=mixed, saturation_region=REGIONS)
