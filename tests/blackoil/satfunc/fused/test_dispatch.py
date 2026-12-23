"""Tests for the choice of backend: each half of a region is fused or read by the tables alone."""

import typing

import attrs
import numpy as np
import pytest

from bores.blackoil.caches import satfunc as satfunc_cache
from bores.blackoil.satfunc.capillary_pressure.models import BrooksCoreyCapillaryPressureTable
from bores.blackoil.satfunc.fused import FusedRequest, dispatch, evaluate
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.reservoir.regions import group_cells_by_region
from bores.types import Wettability
from tests.blackoil.caches.test_satfunc import _capillary_table
from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
    make_oil_water as make_oil_water_capillary_pressure,
)
from tests.blackoil.satfunc.fused.helpers import (
    assert_same,
    compute_both,
    make_custom_rule,
    make_saturations,
)
from tests.blackoil.satfunc.fused.test_models import make_model
from tests.blackoil.satfunc.fused.test_tables import make_table
from tests.blackoil.satfunc.relperm.test_scaled import make_gas_oil, make_oil_water


def make_request(tables: SatFuncTables, size: int = 50) -> FusedRequest:
    sw, so, sg = make_saturations(size)
    cache = satfunc_cache.make_new_cache(size, dtype=np.float64)
    return FusedRequest(
        tables=tables,
        cells=None,
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        fields=cache,
        capillary_effects_enabled=True,
    )


def make_capillary_pressure_model() -> BrooksCoreyCapillaryPressureTable:
    return BrooksCoreyCapillaryPressureTable(
        irreducible_water_saturation=0.2,
        residual_oil_saturation_water=0.25,
        residual_oil_saturation_gas=0.15,
        residual_gas_saturation=0.05,
        wettability=Wettability.WATER_WET,
    )


class TestBackendChoice:
    """Which halves of a region the backends write."""

    @pytest.mark.parametrize(
        ("tables", "relperm", "capillary_pressure"),
        [
            (SatFuncTables(make_table("baker_linear_rule")), True, False),
            (
                SatFuncTables(
                    make_table("baker_linear_rule"), capillary_pressure=_capillary_table()
                ),
                True,
                True,
            ),
            (
                SatFuncTables(
                    make_table("baker_linear_rule"),
                    capillary_pressure=make_capillary_pressure_model(),
                ),
                True,
                True,
            ),
            (
                SatFuncTables(
                    make_model(
                        kind="let", rule="stone_II_rule", wettability=Wettability.WATER_WET
                    ),
                    capillary_pressure=_capillary_table(),
                ),
                True,
                True,
            ),
            (SatFuncTables(make_oil_water("water")), True, False),
            (
                SatFuncTables(
                    make_table("baker_linear_rule"),
                    capillary_pressure=make_oil_water_capillary_pressure("water"),
                ),
                True,
                True,
            ),
            (
                SatFuncTables(make_gas_oil("gas"), capillary_pressure=_capillary_table()),
                True,
                True,
            ),
        ],
        ids=[
            "tabular",
            "tabular with tabular Pc",
            "tabular with Pc model",
            "model with tabular Pc",
            "two-phase",
            "two-phase Pc table",
            "two-phase with tabular Pc",
        ],
    )
    def test_each_half_is_fused_where_its_own_table_allows(
        self, tables: SatFuncTables, relperm: bool, capillary_pressure: bool
    ) -> None:
        result = evaluate(make_request(tables))
        assert (result.relperm, result.capillary_pressure) == (relperm, capillary_pressure)

    def test_a_rule_of_the_users_leaves_the_relative_permeabilities_to_the_tables(self) -> None:
        rule = make_custom_rule()
        table = attrs.evolve(make_table(None), mixing_rule=rule)
        tables = SatFuncTables(table, capillary_pressure=_capillary_table())
        result = evaluate(make_request(tables))
        assert (result.relperm, result.capillary_pressure) == (False, True)

    def test_capillary_pressure_is_left_alone_when_the_run_does_not_use_it(self) -> None:
        tables = SatFuncTables(
            make_table("baker_linear_rule"), capillary_pressure=_capillary_table()
        )
        request = make_request(tables)
        request = attrs.evolve(request, capillary_effects_enabled=False)
        assert evaluate(request) == (True, False)


class TestHalvesFallBackIndependently:
    """A region with one half fused and the other read by the tables equals one read wholly by them."""

    @pytest.mark.parametrize("size", [40, 5000])
    def test_a_tabular_table_with_a_capillary_pressure_model(
        self, monkeypatch: pytest.MonkeyPatch, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        tables = SatFuncTables(
            make_table("stone_II_rule"), capillary_pressure=make_capillary_pressure_model()
        )
        fused, copied = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({1: tables}),
        )
        assert_same(fused, copied)
        assert np.any(fused.oil_water_capillary_pressure != 0.0)

    @pytest.mark.parametrize("backends", ["relperm", "capillary_pressure"])
    def test_the_half_a_backend_does_not_read_is_read_by_the_tables(
        self, monkeypatch: pytest.MonkeyPatch, backends: str
    ) -> None:
        size = 600
        sw, so, sg = make_saturations(size)
        tables = SatFuncTables(
            make_table("baker_linear_rule"), capillary_pressure=_capillary_table()
        )
        arguments: dict[str, typing.Any] = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({1: tables}),
        )
        fused, copied = compute_both(monkeypatch, **arguments)
        with monkeypatch.context() as patch:
            patch.setattr(
                dispatch,
                "RELPERM_BACKENDS" if backends == "relperm" else "CAPILLARY_PRESSURE_BACKENDS",
                (),
            )
            half = satfunc_cache.compute_satfunc_cache(**arguments)
        assert_same(half, copied)
        assert_same(fused, copied)

    def test_a_capillary_pressure_model_of_a_list_of_cells_is_read_by_the_tables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        size = 700
        sw, so, sg = make_saturations(size)
        regions = (np.arange(size) % 2).astype(np.int32) + 1
        tables = SatFuncTables(
            make_table("stone_II_rule"), capillary_pressure=make_capillary_pressure_model()
        )
        arguments: dict[str, typing.Any] = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=SatFunc({1: tables, 2: tables}),
            region_groups=group_cells_by_region(saturation_region=regions),
        )
        fused, copied = compute_both(monkeypatch, **arguments)
        assert_same(fused, copied)
        request = make_request(tables)
        cells = np.arange(0, 50, 2)
        request = attrs.evolve(request, cells=cells)
        assert evaluate(request) == (True, False)
