"""Tests for `bores.blackoil.fluids.model`."""

import pytest

from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.satfunc.regions import SatFunc
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import UnitSystem
from bores.validation import ValidationReport

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def deck() -> DeckFile:
    return DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8")


@pytest.fixture(scope="module")
def pvt(deck: DeckFile) -> PVT:
    return PVT.from_deck(deck, temperature=200.0)


@pytest.fixture(scope="module")
def satfunc(deck: DeckFile) -> SatFunc:
    return SatFunc.from_deck(deck)


@pytest.fixture(scope="module")
def fluid(pvt: PVT, satfunc: SatFunc) -> BlackOil:
    return BlackOil(pvt=pvt, satfunc=satfunc)


class TestBlackOil:
    """The fluid model holds one unit system for its PVT and its saturation functions."""

    def test_the_unit_system_is_that_of_its_tables(self, fluid: BlackOil, pvt: PVT) -> None:
        assert fluid.unit_system is pvt.unit_system is UnitSystem.FIELD
        assert fluid.pvt is pvt

    def test_tables_in_different_unit_systems_need_one_to_be_named(
        self, pvt: PVT, satfunc: SatFunc
    ) -> None:
        with pytest.raises(ValidationError, match="must share the same unit system"):
            BlackOil(pvt=pvt, satfunc=satfunc.convert(UnitSystem.METRIC))

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.SI, UnitSystem.LAB])
    def test_naming_a_unit_system_converts_both_tables(
        self, pvt: PVT, satfunc: SatFunc, unit_system: UnitSystem
    ) -> None:
        fluid = BlackOil(pvt=pvt, satfunc=satfunc, unit_system=unit_system)
        assert fluid.unit_system is unit_system
        assert fluid.pvt.unit_system is unit_system
        assert fluid.satfunc.unit_system is unit_system

    def test_mixed_tables_are_converted_to_the_unit_system_named(
        self, pvt: PVT, satfunc: SatFunc
    ) -> None:
        fluid = BlackOil(
            pvt=pvt, satfunc=satfunc.convert(UnitSystem.METRIC), unit_system=UnitSystem.FIELD
        )
        assert fluid.pvt.unit_system is fluid.satfunc.unit_system is UnitSystem.FIELD

    def test_converting_to_its_own_unit_system_returns_the_same_fluid(
        self, fluid: BlackOil
    ) -> None:
        assert fluid.convert(UnitSystem.FIELD) is fluid

    def test_converting_gives_a_fluid_in_the_new_unit_system(self, fluid: BlackOil) -> None:
        converted = fluid.convert(UnitSystem.METRIC)
        assert converted is not fluid
        assert converted.unit_system is UnitSystem.METRIC
        assert converted.pvt.unit_system is converted.satfunc.unit_system is UnitSystem.METRIC
        assert fluid.unit_system is UnitSystem.FIELD

    def test_a_converted_fluid_holds_the_same_regions(self, fluid: BlackOil) -> None:
        converted = fluid.convert(UnitSystem.METRIC)
        assert set(converted.pvt.regions) == set(fluid.pvt.regions)
        assert set(converted.satfunc.tables) == set(fluid.satfunc.tables)

    def test_a_fluid_of_valid_tables_validates(self, fluid: BlackOil) -> None:
        report = fluid.validate(ValidationReport())
        assert not report.errors

    def test_the_repr_names_the_regions_and_the_unit_system(self, fluid: BlackOil) -> None:
        text = repr(fluid)
        assert "n_pvt_regions=1" in text
        assert "n_saturation_regions=1" in text
        assert "'field'" in text
