"""The fused pass over a region's cells gives what the tables give, bit for bit."""

import typing

import attrs
import numpy as np
import pytest

from bores.blackoil.caches.satfunc import compute_satfunc_cache
from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.blackoil.satfunc.fused.tables import (
    build_relperm_table_plan,
    build_two_phase_capillary_pressure_table_plan,
    build_two_phase_relperm_table_plan,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm import mixing_rules
from bores.blackoil.satfunc.relperm.mixing_rules import MIXING_RULES
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.errors import ValidationError
from bores.reservoir.regions import group_cells_by_region
from bores.types import FloatArray, FluidPhase, IntCellArray, OneDimension
from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
    make_gas_oil as make_gas_oil_capillary_pressure,
)
from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
    make_oil_water as make_oil_water_capillary_pressure,
)
from tests.blackoil.satfunc.fused.helpers import (
    assert_same,
    compute_both,
    make_custom_rule,
    make_saturations,
)
from tests.blackoil.satfunc.relperm.test_scaled import (
    WATER_SATURATIONS,
    make_gas_oil,
    make_oil_water,
)
from tests.blackoil.satfunc.scaling.test_factories import make_rock

RULES = [None, *MIXING_RULES]


def make_table(rule: str | None, axis: str = "water") -> ThreePhaseRelPermTable:
    return ThreePhaseRelPermTable(
        oil_water_table=make_oil_water(axis),
        gas_oil_table=make_gas_oil("gas" if axis == "water" else "oil"),
        mixing_rule=rule,
    )


class TestRelPermTableEvaluation:
    """A region of plain tables is read in one pass that equals the tables' own."""

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("size", [9, 5000])
    def test_it_equals_the_tables_for_every_mixing_rule(
        self, monkeypatch: pytest.MonkeyPatch, rule: str | None, axis: str, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        satfunc = SatFunc({1: SatFuncTables(make_table(rule=rule, axis=axis))})
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=satfunc,
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("size", [9, 5000])
    def test_eclipse_rule_is_fused_as_bakers_rule_read_at_the_oil_saturation(
        self, monkeypatch: pytest.MonkeyPatch, size: int
    ) -> None:
        table = make_table(rule="eclipse_rule", axis="oil")
        plan = build_relperm_table_plan(tables=SatFuncTables(table), scaled=False)
        assert plan is not None
        assert plan.rule_id == mixing_rules.BAKER_LINEAR_RULE
        assert plan.reads_at_oil_saturation
        sw, so, sg = make_saturations(size)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({1: SatFuncTables(table)}),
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
        arguments: dict[str, typing.Any] = dict(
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
        regions = typing.cast("IntCellArray", np.array([1, 1, 2, 2], dtype=np.int32))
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
        sw, so, sg = make_saturations(size=4, seed=seed)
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
        assert build_relperm_table_plan(tables=tables, scaled=scaled) is not None

    def test_a_rule_of_the_users_has_no_plan_and_is_read_by_the_tables(self) -> None:
        rule = make_custom_rule()
        tables = SatFuncTables(attrs.evolve(make_table(None), mixing_rule=rule))
        assert build_relperm_table_plan(tables=tables, scaled=False) is None


def make_gas_water(axis: str) -> TwoPhaseRelPermTable:
    water_saturations = typing.cast("FloatArray[OneDimension]", WATER_SATURATIONS)
    flipped = typing.cast("FloatArray[OneDimension]", (1.0 - water_saturations)[::-1])
    krw = 0.8 * np.clip((WATER_SATURATIONS - 0.25) / 0.7, 0.0, 1.0) ** 2
    krg = 0.9 * np.clip((0.8 - WATER_SATURATIONS) / 0.6, 0.0, 1.0) ** 2
    if axis == "water":
        return TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.GAS,
            reference_saturation=water_saturations,
            wetting_phase_relative_permeability=krw,
            non_wetting_phase_relative_permeability=krg,
            reference_phase="wetting",
            dtype=np.float64,
        )
    return TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.GAS,
        reference_saturation=flipped,
        wetting_phase_relative_permeability=krw[::-1],
        non_wetting_phase_relative_permeability=krg[::-1],
        reference_phase="non_wetting",
        dtype=np.float64,
    )


TABLES = {
    "oil-water on water": lambda: make_oil_water("water"),
    "oil-water on oil": lambda: make_oil_water("oil"),
    "gas-oil on gas": lambda: make_gas_oil("gas"),
    "gas-oil on oil": lambda: make_gas_oil("oil"),
    "gas-water on water": lambda: make_gas_water("water"),
    "gas-water on gas": lambda: make_gas_water("gas"),
}
SCALED_TABLES = [name for name in TABLES if not name.startswith("gas-water")]


class TestTwoPhaseRelPermTableEvaluation:
    """A region whose table has two phases is read in one pass that equals the table's own."""

    @pytest.mark.parametrize("name", list(TABLES))
    @pytest.mark.parametrize("size", [9, 5000])
    def test_it_equals_the_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({1: SatFuncTables(TABLES[name]())}),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("name", list(TABLES))
    def test_the_cells_of_two_regions_are_read_each_by_its_own_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        size = 700
        regions = (np.arange(size) % 3 == 0).astype(np.int32) + 1
        sw, so, sg = make_saturations(size)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=SatFunc({
                1: SatFuncTables(TABLES[name]()),
                2: SatFuncTables(TABLES["gas-oil on gas"]()),
            }),
            region_groups=group_cells_by_region(saturation_region=regions),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("name", SCALED_TABLES)
    @pytest.mark.parametrize("size", [4, 700])
    def test_cells_scaled_to_their_own_end_points_equal_the_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str, size: int
    ) -> None:
        satfunc = SatFunc({1: SatFuncTables(TABLES[name]())})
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
        sw, so, sg = make_saturations(size)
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

    @pytest.mark.parametrize("name", ["oil-water on water", "gas-oil on oil"])
    def test_a_table_with_a_minimum_relative_permeability_equals_the_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        table = attrs.evolve(
            TABLES[name](), minimum_wetting_relperm=1e-4, minimum_non_wetting_relperm="auto"
        )
        sw, so, sg = make_saturations(300)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(300, dtype=np.int32),
            satfunc=SatFunc({1: SatFuncTables(table)}),
        )
        assert_same(fused, tables)

    def test_a_gas_water_table_with_end_points_has_no_plan(self) -> None:
        tables = SatFuncTables(make_gas_water("water"))
        assert build_two_phase_relperm_table_plan(tables=tables, scaled=True) is None
        assert build_two_phase_relperm_table_plan(tables=tables, scaled=False) is not None

    def test_a_table_of_three_phases_has_no_plan(self) -> None:
        from tests.blackoil.satfunc.fused.test_tables import make_table

        tables = SatFuncTables(typing.cast(typing.Any, make_table(None)))
        assert build_two_phase_relperm_table_plan(tables=tables, scaled=False) is None


def make_gas_water_capillary_pressure(axis: str) -> TwoPhaseCapillaryPressureTable:
    water = typing.cast("FloatArray[OneDimension]", np.linspace(0.2, 1.0, 17))
    pressure = typing.cast("FloatArray[OneDimension]", 5.0 * ((1.0 - water) / 0.8) ** 1.3)
    if axis == "water":
        return TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.GAS,
            reference_saturation=water,
            capillary_pressure=pressure,
            reference_phase="wetting",
            dtype=np.float64,
        )
    return TwoPhaseCapillaryPressureTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.GAS,
        reference_saturation=typing.cast("FloatArray[OneDimension]", (1.0 - water)[::-1]),
        capillary_pressure=typing.cast("FloatArray[OneDimension]", pressure[::-1]),
        reference_phase="non_wetting",
        dtype=np.float64,
    )


CAPILLARY_PRESSURE_TABLES = {
    "oil-water on water": lambda: make_oil_water_capillary_pressure("water"),
    "oil-water on oil": lambda: make_oil_water_capillary_pressure("oil"),
    "gas-oil on gas": lambda: make_gas_oil_capillary_pressure("gas"),
    "gas-oil on oil": lambda: make_gas_oil_capillary_pressure("oil"),
    "gas-water on water": lambda: make_gas_water_capillary_pressure("water"),
    "gas-water on gas": lambda: make_gas_water_capillary_pressure("gas"),
}
SCALED_CAPILLARY_PRESSURE_TABLES = [
    name for name in CAPILLARY_PRESSURE_TABLES if not name.startswith("gas-water")
]


class TestTwoPhaseCapillaryPressureTableEvaluation:
    """A region whose capillary pressure table has two phases is read in one pass that equals
    the table's own."""

    @pytest.mark.parametrize("name", list(CAPILLARY_PRESSURE_TABLES))
    @pytest.mark.parametrize("size", [9, 5000])
    def test_it_equals_the_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({
                1: SatFuncTables(
                    make_table("stone_II_rule"),
                    capillary_pressure=CAPILLARY_PRESSURE_TABLES[name](),
                )
            }),
        )
        assert_same(fused, tables)
        assert np.any(
            (fused.oil_water_capillary_pressure != 0.0)
            | (fused.gas_oil_capillary_pressure != 0.0)
            | (fused.gas_water_capillary_pressure != 0.0)
        )

    @pytest.mark.parametrize("name", list(CAPILLARY_PRESSURE_TABLES))
    def test_the_cells_of_two_regions_are_read_each_by_its_own_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        size = 700
        regions = (np.arange(size) % 3 == 0).astype(np.int32) + 1
        sw, so, sg = make_saturations(size)
        fused, tables = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=SatFunc({
                1: SatFuncTables(
                    make_table("stone_II_rule"),
                    capillary_pressure=CAPILLARY_PRESSURE_TABLES[name](),
                ),
                2: SatFuncTables(
                    make_table("stone_II_rule"),
                    capillary_pressure=CAPILLARY_PRESSURE_TABLES["gas-oil on gas"](),
                ),
            }),
            region_groups=group_cells_by_region(saturation_region=regions),
        )
        assert_same(fused, tables)

    @pytest.mark.parametrize("name", SCALED_CAPILLARY_PRESSURE_TABLES)
    @pytest.mark.parametrize("size", [4, 700])
    def test_cells_scaled_to_their_own_end_points_equal_the_table(
        self, monkeypatch: pytest.MonkeyPatch, name: str, size: int
    ) -> None:
        satfunc = SatFunc({
            1: SatFuncTables(
                make_table("stone_II_rule"),
                capillary_pressure=CAPILLARY_PRESSURE_TABLES[name](),
            )
        })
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
        sw, so, sg = make_saturations(size)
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

    def test_a_gas_water_table_with_end_points_has_no_plan(self) -> None:
        tables = SatFuncTables(
            make_table("stone_II_rule"),
            capillary_pressure=make_gas_water_capillary_pressure("water"),
        )
        assert build_two_phase_capillary_pressure_table_plan(tables=tables, scaled=True) is None
        assert build_two_phase_capillary_pressure_table_plan(tables=tables, scaled=False)
