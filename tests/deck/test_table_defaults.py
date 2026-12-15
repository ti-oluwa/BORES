"""A defaulted (`1*`) entry in a saturation table is interpolated from the entries around it."""

import pytest

from bores.deck import DeckFile
from bores.deck.core import DeckParseError

HEAD = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def table(body: str):
    tables = DeckFile(HEAD + body).get("SWOF")
    assert tables is not None and len(tables) == 1
    return tables[0]


def column(rows, name):
    return [row[name] for row in rows]


def test_a_defaulted_entry_is_interpolated_against_the_first_column():
    rows = table("SWOF\n 0.2 0.0 1.0 0.0\n 0.3 1* 0.7 1*\n 0.6 0.3 0.2 0.3\n 1.0 1.0 0.0 0.9 /\n")
    # Between (0.2, 0.0) and (0.6, 0.3) at 0.3, and between (0.2, 0.0) and (0.6, 0.3) in Pc
    assert column(rows, "krw") == pytest.approx([0.0, 0.075, 0.3, 1.0])
    assert column(rows, "pcow") == pytest.approx([0.0, 0.075, 0.3, 0.9])
    assert column(rows, "krow") == pytest.approx([1.0, 0.7, 0.2, 0.0])


def test_several_consecutive_defaults_lie_on_one_line():
    rows = table(
        "SWOF\n 0.2 0.0 1.0 0\n 0.4 1* 0.6 0\n 0.6 1* 0.3 0\n 0.8 0.8 0.1 0\n 1.0 1.0 0.0 0 /\n"
    )
    assert column(rows, "krw") == pytest.approx([0.0, 0.8 / 3, 1.6 / 3, 0.8, 1.0])


def test_repeated_defaults_written_with_a_count_are_filled_too():
    rows = table("SWOF\n 0.2 0.0 1.0 0\n 0.4 2* 0\n 0.6 0.6 0.5 0\n 1.0 1.0 0.0 0 /\n")
    assert column(rows, "krw") == pytest.approx([0.0, 0.3, 0.6, 1.0])
    assert column(rows, "krow") == pytest.approx([1.0, 0.75, 0.5, 0.0])


def test_a_default_with_no_entry_on_one_side_is_reported():
    with pytest.raises(DeckParseError, match="default designator"):
        table("SWOF\n 0.2 1* 1.0 0\n 0.6 0.3 0.2 0\n 1.0 1.0 0.0 0 /\n")


def test_a_default_in_the_first_column_is_reported():
    with pytest.raises(DeckParseError, match="default designator"):
        table("SWOF\n 0.2 0.0 1.0 0\n 1* 0.3 0.2 0\n 1.0 1.0 0.0 0 /\n")


def test_a_table_without_defaults_is_unchanged():
    rows = table("SWOF\n 0.2 0.0 1.0 0\n 1.0 1.0 0.0 0 /\n")
    assert column(rows, "krw") == pytest.approx([0.0, 1.0])


def test_a_single_row_table_still_rejects_a_default():
    with pytest.raises(DeckParseError, match="default designator"):
        DeckFile(HEAD + "PVTW\n 3600 1.0 3e-6 1* 0 /\n").get("PVTW")
