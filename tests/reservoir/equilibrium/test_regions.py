"""Tests for `bores.reservoir.equilibrium.regions`."""

import typing

import pytest

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.reservoir.equilibrium.regions import Equilibrium, EquilibriumRegion

HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 4 1 2 1 F /\nPROPS\nSOLUTION\n"
TABLES = """RSVD
 8000 0.4
 9000 0.6 /
 8000 0.9
 9000 1.1 /
"""


def equilibrate(*, item_7: int, item_8: int = 0, records: int = 2) -> Equilibrium:
    equil = "EQUIL\n" + "".join(
        f" 8400 4800 8450 0 8300 0 {item_7} {item_8} 0 /\n" for _ in range(records)
    )
    return Equilibrium.from_deck(DeckFile(HEADER + equil + TABLES + "/\n", encoding="utf-8"))


class TestEquilItemsAreSwitches:
    """Items 7 and 8 of `EQUIL` switch on the region's own table, they do not number one."""

    def test_a_positive_item_7_takes_the_table_of_the_region_it_is_in(self) -> None:
        equilibrium = equilibrate(item_7=1)
        assert equilibrium.region(1).rsvd_table == 1
        assert equilibrium.region(2).rsvd_table == 2

    @pytest.mark.parametrize("item_7", [0, -1])
    def test_an_item_7_of_zero_or_less_takes_no_table(self, item_7: int) -> None:
        equilibrium = equilibrate(item_7=item_7, records=1)
        assert equilibrium.region(1).rsvd_table == 0
        assert not equilibrium.region(1).uses_rsvd


class TestVaporizedWaterTable:
    """Item 8 of `EQUIL` switches on the `RVWVD` table of the region, as it does for `RVVD`."""

    @pytest.mark.parametrize(("item_8", "uses_table"), [(1, True), (0, False)])
    def test_a_region_takes_the_rvwvd_table_its_item_8_names(
        self, item_8: int, uses_table: bool
    ) -> None:
        equil = f"EQUIL\n 8400 4800 8450 0 8300 0 0 {item_8} 0 /\n"
        tables = "RVWVD\n 8000 0.001\n 9000 0.002 /\n"
        equilibrium = Equilibrium.from_deck(
            DeckFile(HEADER + equil + tables + "/\n", encoding="utf-8")
        )
        assert equilibrium.region(1).uses_rvvd is uses_table
        assert equilibrium.rvwvd_tables is not None
        assert equilibrium.rvwvd_tables[1].values.tolist() == pytest.approx([1e-6, 2e-6])


class TestGasOilContactOfADeckWithoutGas:
    RECORD: typing.ClassVar[dict[str, typing.Any]] = {
        "datum_depth": 2000.0,
        "datum_pressure": 3000.0,
        "woc_depth": 2200.0,
        "pcow_at_woc": 0.0,
        "goc_depth": 1800.0,
        "pcgo_at_goc": 5.0,
        "rsvd_table": 0,
        "rvvd_table": 0,
        "accuracy_flag": 0,
    }

    @pytest.mark.parametrize(
        ("has_gas", "goc_depth", "pcgo_at_goc"), [(True, 1800.0, 5.0), (False, None, 0.0)]
    )
    def test_the_contact_is_kept_only_when_there_is_a_gas_phase(
        self, has_gas: bool, goc_depth: float | None, pcgo_at_goc: float
    ) -> None:
        from bores.reservoir.equilibrium.regions import load_equilibrium_region
        from bores.types import UnitSystem

        region = load_equilibrium_region(self.RECORD, 1, UnitSystem.FIELD, has_gas=has_gas)
        assert region.goc_depth == goc_depth
        assert region.pcgo_at_goc == pcgo_at_goc

    @pytest.mark.parametrize(("has_oil", "expected"), [(False, 0.0), (True, None)])
    def test_a_contact_at_depth_zero_is_real_only_without_oil(
        self, has_oil: bool, expected: float | None
    ) -> None:
        from bores.reservoir.equilibrium.regions import load_equilibrium_region
        from bores.types import UnitSystem

        record = {**self.RECORD, "woc_depth": 0.0, "goc_depth": 0.0, "pcgo_at_goc": 0.0}
        region = load_equilibrium_region(
            record, 1, UnitSystem.FIELD, has_gas=True, has_oil=has_oil
        )
        assert region.woc_depth == expected


class TestEquilibriumRegion:
    """`EQUIL` item 9 may not ask for an unlimited number of sub-divisions."""

    @pytest.mark.parametrize("flag", [0, 1, -1, 1000, -1000])
    def test_a_flag_up_to_the_limit_is_accepted(self, flag: int) -> None:
        region = EquilibriumRegion(datum_depth=8400.0, datum_pressure=4800.0, accuracy_flag=flag)
        assert region.accuracy_flag == flag

    @pytest.mark.parametrize("flag", [1001, -1001, 1_000_000])
    def test_a_flag_past_the_limit_is_refused(self, flag: int) -> None:
        with pytest.raises(ValidationError, match="MAXIMUM_EQUILIBRATION_SUBDIVISIONS"):
            EquilibriumRegion(datum_depth=8400.0, datum_pressure=4800.0, accuracy_flag=flag)

    def test_a_deck_with_a_huge_item_9_is_refused(self) -> None:
        equil = "EQUIL\n 8400 4800 8450 0 8300 0 1* 1* 1000000 /\n"
        with pytest.raises(ValidationError, match="MAXIMUM_EQUILIBRATION_SUBDIVISIONS"):
            Equilibrium.from_deck(DeckFile(HEADER + equil + "/\n", encoding="utf-8"))
