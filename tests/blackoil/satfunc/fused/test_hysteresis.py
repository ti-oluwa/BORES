"""Tests for the fused pass over Carlson hysteresis tables."""

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.fused.hysteresis.carlson import build_carlson_relperm_table_plan
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.hysteresis import CarlsonRelPermTable
from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.reservoir.regions import group_cells_by_region
from tests.blackoil.satfunc.fused.helpers import assert_same, compute_both, make_state
from tests.blackoil.satfunc.relperm.hysteresis.test_blended import _tabular
from tests.blackoil.satfunc.relperm.hysteresis.test_carlson import _imbibition_table
from tests.blackoil.satfunc.scaling.test_factories import make_rock

RULES = ["min_rule", "baker_linear_rule", "eclipse_rule", "stone_II_rule", "stone_I_rule"]


def make_carlson(rule: str = "baker_linear_rule", **options: bool) -> CarlsonRelPermTable:
    # The analytic model the tables are made from does not take `eclipse_rule`, which only a
    # tabulated table reads
    base = _tabular("baker_linear_rule" if rule == "eclipse_rule" else rule)
    imbibition = _imbibition_table()
    return CarlsonRelPermTable(
        oil_water_drainage_table=base,
        gas_oil_drainage_table=base,
        oil_water_imbibition_table=imbibition,
        gas_oil_imbibition_table=imbibition,
        mixing_rule=rule,
        **options,
    )


class TestCarlsonEvaluation:
    """A region of a Carlson table is read in one pass that equals the table's own."""

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("size", [9, 600, 5000])
    @pytest.mark.parametrize("wetting_phase_uses_imbibition", [False, True])
    def test_it_equals_the_table(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rule: str,
        size: int,
        wetting_phase_uses_imbibition: bool,
    ) -> None:
        satfunc = SatFunc({
            1: SatFuncTables(
                make_carlson(
                    rule=rule, wetting_phase_uses_imbibition=wetting_phase_uses_imbibition
                )
            )
        })
        fused, tables = compute_both(
            monkeypatch,
            **make_state(size),
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=satfunc,
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize(
        "missing",
        [
            ["max_gas_saturation", "gas_imbibition_flag", "gas_reversal_saturation"],
            ["min_water_saturation"],
            ["max_water_saturation", "water_imbibition_flag", "min_water_saturation"],
            ["gas_reversal_saturation"],
        ],
    )
    def test_a_history_that_is_not_tracked_is_not_scanned(
        self, monkeypatch: pytest.MonkeyPatch, missing: list[str]
    ) -> None:
        state = make_state(300)
        for name in missing:
            del state[name]
        fused, tables = compute_both(
            monkeypatch,
            **state,
            saturation_region=np.ones(300, dtype=np.int32),
            satfunc=SatFunc({1: SatFuncTables(make_carlson())}),
        )
        assert_same(fused, tables)

    def test_the_cells_of_two_regions_are_read_each_by_its_own_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        regions = (np.arange(700) % 3 == 0).astype(np.int32) + 1
        satfunc = SatFunc({
            1: SatFuncTables(make_carlson(rule="baker_linear_rule")),
            2: SatFuncTables(
                make_carlson(rule="stone_II_rule", wetting_phase_uses_imbibition=True)
            ),
        })
        fused, tables = compute_both(
            monkeypatch,
            **make_state(700),
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=group_cells_by_region(saturation_region=regions),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("size", [4, 700])
    @pytest.mark.parametrize("three_point", [False, True])
    def test_cells_scaled_to_their_own_end_points_equal_the_table(
        self, monkeypatch: pytest.MonkeyPatch, size: int, three_point: bool
    ) -> None:
        satfunc = SatFunc({1: SatFuncTables(make_carlson(wetting_phase_uses_imbibition=True))})
        regions = np.ones(size, dtype=np.int32)
        extra = "KRW\n 0.4 0.5 0.8 0.8 /\n" + (
            "SWCR\n 0.25 0.3 0.28 0.3 /\n" if three_point else ""
        )
        rock = make_rock(extra)
        assert rock.drainage_endpoints is not None
        rock = attrs.evolve(
            rock,
            drainage_endpoints=attrs.evolve(
                rock.drainage_endpoints,
                maximum_water_relative_permeability=np.resize(
                    np.asarray(rock.drainage_endpoints.maximum_water_relative_permeability), size
                ),
            ),
        )
        scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=regions)
        assert scaling is not None
        groups = group_cells_by_region(saturation_region=regions)
        fused, tables = compute_both(
            monkeypatch,
            **make_state(size),
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            endpoints=scaling.for_groups(region_groups=groups, satfunc=satfunc),
        )
        assert_same(fused, tables)

    def test_a_table_the_pass_does_not_read_has_no_plan(self) -> None:
        table = attrs.evolve(make_carlson(), mixing_rule=lambda **_: 0.0)
        assert build_carlson_relperm_table_plan(tables=SatFuncTables(table), scaled=False) is None
