"""Tests for analytical relative permeability models that write straight into the cache."""

import typing

import numpy as np
import pytest

from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.mixing_rules import MIXING_RULES, MixingRule
from bores.blackoil.satfunc.relperm.models import (
    BrooksCoreyRelPermTable,
    LETParameters,
    LETRelPermTable,
)
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.types import Wettability
from tests.blackoil.satfunc.capillary_pressure.test_models import MODEL_OPTIONS, _model
from tests.blackoil.satfunc.fused.helpers import assert_same, compute_both, make_saturations
from tests.blackoil.satfunc.fused.test_tables import make_table
from tests.blackoil.satfunc.relperm.test_mixing_rules import ENDPOINTS

MODULES = {"corey": "brooks_corey", "let": "let"}


def make_model(kind: str, rule: str | MixingRule, wettability: Wettability) -> typing.Any:
    if kind == "corey":
        return BrooksCoreyRelPermTable(
            water_exponent=2.3,
            oil_exponent=1.7,
            gas_exponent=3.1,
            wettability=wettability,
            mixing_rule=rule,
            **ENDPOINTS,
        )
    return LETRelPermTable(
        water=LETParameters(L=2.1, E=1.3, T=2.4),
        oil_water=LETParameters(L=3.0, E=0.9, T=1.8),
        gas_oil=LETParameters(L=1.6, E=1.7, T=2.9),
        gas=LETParameters(L=2.7, E=1.1, T=2.2),
        wettability=wettability,
        mixing_rule=rule,
        **ENDPOINTS,
    )


class TestModelsWrittenIntoTheCache:
    """A model of a region that is every cell gives the cache what the copy of its results does."""

    @pytest.mark.parametrize("kind", ["corey", "let"])
    @pytest.mark.parametrize("rule", [name for name in MIXING_RULES if name != "eclipse_rule"])
    @pytest.mark.parametrize("size", [7, 999, 1000, 5000])
    def test_it_equals_the_copy_for_every_mixing_rule(
        self, monkeypatch: pytest.MonkeyPatch, kind: str, rule: str, size: int
    ) -> None:
        sw, so, sg = make_saturations(size)
        direct, copied = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({
                1: SatFuncTables(
                    make_model(kind=kind, rule=rule, wettability=Wettability.WATER_WET)
                )
            }),
        )
        assert_same(direct, copied)
        assert np.any(direct.oil_relative_permeability > 0.0)

    @pytest.mark.parametrize("kind", ["corey", "let"])
    @pytest.mark.parametrize("wettability", list(Wettability))
    def test_it_equals_the_copy_for_every_wettability(
        self, monkeypatch: pytest.MonkeyPatch, kind: str, wettability: Wettability
    ) -> None:
        sw, so, sg = make_saturations(1500)
        direct, copied = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(1500, dtype=np.int32),
            satfunc=SatFunc({
                1: SatFuncTables(
                    make_model(kind=kind, rule="stone_II_rule", wettability=wettability)
                )
            }),
        )
        assert_same(direct, copied)

    @pytest.mark.parametrize("kind", ["corey", "let"])
    def test_a_small_region_on_one_thread_equals_the_threads(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        sw, so, sg = make_saturations(500)
        table = make_model(kind=kind, rule="stone_II_rule", wettability=Wettability.WATER_WET)
        serial = table.evaluate_with_derivatives(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg
        )
        monkeypatch.setattr(
            f"bores.blackoil.satfunc.relperm.models.{MODULES[kind]}.SERIAL_CELLS", 0
        )
        parallel = table.evaluate_with_derivatives(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg
        )
        for before, after in zip(serial, parallel, strict=True):
            for name in before:
                np.testing.assert_array_equal(before[name], after[name], err_msg=name)


class TestCapillaryPressureModelsWrittenIntoTheCache:
    """A capillary pressure model of a region that is every cell gives the cache what the copy does."""

    @pytest.mark.parametrize("name", list(MODEL_OPTIONS))
    @pytest.mark.parametrize("wettability", list(Wettability))
    @pytest.mark.parametrize("size", [7, 5000])
    @pytest.mark.parametrize("relperm", ["tabular", "corey"])
    def test_it_equals_the_copy(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        wettability: Wettability,
        size: int,
        relperm: str,
    ) -> None:
        sw, so, sg = make_saturations(size)
        relperm_table = (
            make_table(rule="stone_II_rule")
            if relperm == "tabular"
            else make_model(kind="corey", rule="stone_II_rule", wettability=wettability)
        )
        direct, copied = compute_both(
            monkeypatch,
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=np.ones(size, dtype=np.int32),
            satfunc=SatFunc({
                1: SatFuncTables(relperm_table, capillary_pressure=_model(name, wettability))
            }),
            leverett_rock=(
                {"porosity": np.full(size, 0.2), "permeability": np.full(size, 150.0)},
            ),
        )
        assert_same(direct, copied)
        assert np.any(direct.oil_water_capillary_pressure != 0.0)
