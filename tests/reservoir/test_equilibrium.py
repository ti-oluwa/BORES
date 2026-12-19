"""Tests for `bores.reservoir.equilibrium`."""

import pytest

from bores.deck.file import DeckFile
from bores.reservoir.equilibrium import Equilibrium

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
