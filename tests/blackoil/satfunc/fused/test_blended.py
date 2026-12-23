"""Tests for the fused pass over blended Killough hysteresis tables."""

import typing

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.fused.hysteresis.blended import (
    build_blended_killough_relperm_table_plan,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.hysteresis import BlendedKilloughRelPermTable
from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.reservoir.regions import group_cells_by_region
from tests.blackoil.satfunc.fused.helpers import assert_same, compute_both, make_state
from tests.blackoil.satfunc.relperm.hysteresis.test_blended import _tabular
from tests.blackoil.satfunc.relperm.hysteresis.test_carlson import _imbibition_table
from tests.blackoil.satfunc.scaling.test_factories import make_rock

LAND: dict[str, typing.Any] = dict(
    maximum_residual_oil_saturation_water=0.3,
    maximum_residual_oil_saturation_gas=0.2,
    maximum_residual_gas_saturation=0.15,
)


def make_blended(
    rule: str = "baker_linear_rule", with_imbibition: bool = True, **options: typing.Any
) -> BlendedKilloughRelPermTable:
    base = _tabular(rule)
    extra: dict[str, typing.Any] = {}
    if with_imbibition:
        imbibition = _imbibition_table()
        extra = {
            "oil_water_imbibition_table": imbibition.oil_water_table,
            "gas_oil_imbibition_table": imbibition.gas_oil_table,
        }
    return BlendedKilloughRelPermTable(
        oil_water_drainage_table=base.oil_water_table,
        gas_oil_drainage_table=base.gas_oil_table,
        mixing_rule=rule,
        **extra,
        **options,
    )


class TestBlendedEvaluation:
    """A region of a blended Killough table is read through the packed curves and equals the table's."""

    @pytest.mark.parametrize("rule", ["min_rule", "baker_linear_rule", "stone_II_rule"])
    @pytest.mark.parametrize("size", [9, 600, 5000])
    @pytest.mark.parametrize(
        "options",
        [{}, LAND, {**LAND, "tabular_land_trapping": True}],
        ids=["plain", "land", "tabular land"],
    )
    @pytest.mark.parametrize("with_imbibition", [True, False])
    def test_it_equals_the_table(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rule: str,
        size: int,
        options: dict[str, typing.Any],
        with_imbibition: bool,
    ) -> None:
        table = make_blended(rule=rule, with_imbibition=with_imbibition, **options)
        fused, tables = compute_both(
            monkeypatch,
            **make_state(size),
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({1: SatFuncTables(table)}),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize(
        "missing",
        [
            ["max_gas_saturation", "gas_imbibition_flag", "gas_reversal_saturation"],
            ["max_water_saturation", "water_imbibition_flag"],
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
            satfunc=SatFunc({1: SatFuncTables(make_blended(**LAND))}),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("size", [4, 700])
    @pytest.mark.parametrize("options", [{}, {**LAND, "tabular_land_trapping": True}])
    def test_cells_scaled_to_their_own_end_points_equal_the_table(
        self, monkeypatch: pytest.MonkeyPatch, size: int, options: dict[str, typing.Any]
    ) -> None:
        satfunc = SatFunc({1: SatFuncTables(make_blended(**options))})
        regions = np.ones(size, dtype=np.int32)
        rock = make_rock("KRW\n 0.4 0.5 0.8 0.8 /\n")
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
        table = attrs.evolve(make_blended(), mixing_rule=lambda **_: 0.0)
        assert (
            build_blended_killough_relperm_table_plan(tables=SatFuncTables(table), scaled=False)
            is None
        )

    def test_the_cells_of_two_regions_are_read_each_by_its_own_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        regions = (np.arange(700) % 3 == 0).astype(np.int32) + 1
        satfunc = SatFunc({
            1: SatFuncTables(make_blended(rule="baker_linear_rule", **LAND)),
            2: SatFuncTables(make_blended(rule="stone_II_rule", with_imbibition=False)),
        })
        fused, tables = compute_both(
            monkeypatch,
            **make_state(700),
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=group_cells_by_region(saturation_region=regions),
        )
        assert_same(fused, tables)
