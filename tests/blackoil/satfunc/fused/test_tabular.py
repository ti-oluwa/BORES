"""The fused pass over a region's cells gives what the tables give, bit for bit."""

import typing

import attrs
import numpy as np
import pytest

from bores.blackoil.caches import satfunc as satfunc_cache
from bores.blackoil.caches.satfunc import SatFuncCache, compute_satfunc_cache
from bores.blackoil.satfunc.fused import get_fused_plan
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.mixing_rules import MIXING_RULES, MixingRule
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable
from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.errors import ValidationError
from bores.reservoir.regions import group_cells_by_region
from bores.types import FloatArray, OneDimension
from tests.blackoil.satfunc.relperm.test_scaled import make_gas_oil, make_oil_water
from tests.blackoil.satfunc.scaling.test_factories import make_rock

RULES = [None, *MIXING_RULES]


def make_table(rule: str | None, axis: str = "water") -> ThreePhaseRelPermTable:
    return ThreePhaseRelPermTable(
        oil_water_table=make_oil_water(axis),
        gas_oil_table=make_gas_oil("gas" if axis == "water" else "oil"),
        mixing_rule=rule,
    )


def make_saturations(
    size: int, seed: int = 3
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]:
    """Saturations with some cells at the end-points and some that do not add up to one."""
    rng = np.random.default_rng(seed)
    sw = rng.uniform(0.2, 0.9, size)
    sw[::7] = 0.25
    sg = (1.0 - sw) * rng.random(size)
    sg[::11] = 0.0
    so = 1.0 - sw - sg
    so[::13] *= 0.93
    return sw, so, sg


def compute_both(
    monkeypatch: pytest.MonkeyPatch, **arguments: typing.Any
) -> tuple[SatFuncCache, SatFuncCache]:
    """The cache read through the fused pass and through the tables."""
    fused = compute_satfunc_cache(**arguments)
    with monkeypatch.context() as patch:
        patch.setattr(satfunc_cache, "evaluate_fused", lambda **_: False)
        tables = compute_satfunc_cache(**arguments)
    return fused, tables


def assert_same(fused: SatFuncCache, tables: SatFuncCache) -> None:
    for name in SatFuncCache._fields:
        np.testing.assert_array_equal(getattr(fused, name), getattr(tables, name), err_msg=name)


class TestFusedEvaluation:
    """A region of plain tables is read in one pass that equals the tables' own."""

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("size", [9, 5000])
    def test_it_equals_the_tables_for_every_mixing_rule(
        self, monkeypatch: pytest.MonkeyPatch, rule: str | None, axis: str, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        satfunc = SatFunc({1: SatFuncTables(make_table(rule, axis))})
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=satfunc,
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("rule", ["min_rule", "eclipse_rule", None])
    def test_a_region_with_capillary_pressure_gets_its_pressures_too(
        self, monkeypatch: pytest.MonkeyPatch, rule: str | None
    ) -> None:
        from tests.blackoil.caches.test_satfunc import _capillary_table

        sw, so, sg = make_saturations(300)
        satfunc = SatFunc({
            1: SatFuncTables(make_table(rule), capillary_pressure=_capillary_table())
        })
        arguments = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(300, dtype=np.int32),
            satfunc=satfunc,
        )
        fused, tables = compute_both(monkeypatch, **arguments)
        assert_same(fused, tables)
        assert np.any(fused.oil_water_capillary_pressure != 0.0)

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_cells_scaled_to_their_own_end_points_equal_the_tables(
        self, monkeypatch: pytest.MonkeyPatch, rule: str | None, seed: int
    ) -> None:
        table = make_table(rule)
        satfunc = SatFunc({1: SatFuncTables(table), 2: SatFuncTables(table)})
        regions = np.array([1, 1, 2, 2], dtype=np.int32)
        rock = make_rock("KRW\n 0.4 0.5 0.8 0.8 /\n")
        # The second region has no end-points of its own and keeps its table's
        rock = attrs.evolve(
            rock,
            drainage_endpoints=attrs.evolve(
                rock.drainage_endpoints,
                maximum_water_relative_permeability=np.array([0.4, 0.5, np.nan, np.nan]),
            ),
        )
        scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=regions)
        assert scaling is not None
        groups = group_cells_by_region(saturation_region=regions)
        sw, so, sg = make_saturations(4, seed=seed)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            endpoints=scaling.for_groups(region_groups=groups, satfunc=satfunc),
        )
        assert_same(fused, tables)

    def test_a_saturation_out_of_range_raises_as_the_tables_do(self) -> None:
        sw, so, sg = make_saturations(20)
        sw[3] = 1.2
        satfunc = SatFunc({1: SatFuncTables(make_table("baker_linear_rule"))})
        with pytest.raises(ValidationError, match="between 0 and 1"):
            compute_satfunc_cache(
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                saturation_region=np.ones(20, dtype=np.int32),
                satfunc=satfunc,
            )

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("scaled", [False, True])
    def test_every_built_in_rule_has_a_plan(self, rule: str | None, scaled: bool) -> None:
        tables = SatFuncTables(make_table(rule))
        assert get_fused_plan(tables, scaled=scaled) is not None

    def test_a_rule_of_the_users_has_no_plan_and_is_read_by_the_tables(self) -> None:
        rule = MixingRule(
            func=lambda *, kro_w, kro_g, **_: min(kro_w, kro_g),
            dfunc=lambda **_: (0.0,) * 7,
        )
        tables = SatFuncTables(attrs.evolve(make_table(None), mixing_rule=rule))
        assert get_fused_plan(tables, scaled=False) is None
