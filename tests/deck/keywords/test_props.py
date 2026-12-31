"""Tests for `bores.deck.keywords.props`: saturation and PVT tables."""

import typing
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.satfunc.regions import SatFunc
from bores.deck import Deck, DeckFile
from bores.deck.core import DeckParseError, find_terminator, strip_comments, strip_record_notes
from bores.types import Number

# Two stretches of the Norne deck (opm-data, NORNE_ATW2013.DATA), exactly as written there: every
# record carries a note after its closing `/`, and one of them contains a tab.


HEAD = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def table(body: str) -> list[dict[str, Number]] | None:
    tables = DeckFile(HEAD + body).get("SWOF")
    assert tables is not None and len(tables) == 1
    return tables[0]


def column(rows: list[dict[str, Number]], name: str) -> list[Number]:
    return [row[name] for row in rows]


TABLES = [
    [(0.15, 0.0, 1.0, 2.0), (0.30, 0.05, 0.5, 1.0), (1.0, 1.0, 0.0, 0.0)],
    [(0.10, 0.0, 1.0, 2.0), (0.25, 0.03, 0.6, 1.2), (1.0, 1.0, 0.0, 0.0)],
    [(0.12, 0.0, 1.0, 2.0), (0.40, 0.10, 0.3, 0.8), (1.0, 1.0, 0.0, 0.0)],
]


def row_text(row: tuple[Number, Number, Number, Number] | tuple[Number, Number, Number]) -> str:
    return " ".join(str(value) for value in row)


def packed(
    table: list[tuple[Number, Number, Number, Number]] | list[tuple[Number, Number, Number]],
) -> str:
    return "\n".join(row_text(row) for row in table)


def make(tabdims: str | None, body: str) -> DeckFile:
    header = "METRIC\n"
    if tabdims is not None:
        header += f"TABDIMS\n {tabdims} /\n"
    return DeckFile(header + body + "\n")


def first_columns(deck_file: DeckFile, keyword: str) -> list[list[Number]]:
    return [[row[next(iter(row))] for row in table] for table in deck_file.get(keyword)]


EXPECTED = [[row[0] for row in table] for table in TABLES]

NORNE_PERMZ_BLOCK = """COPY
   PERMX PERMY /
   PERMX PERMZ /
/

-- based on same kv/kh factor
MULTIPLY
   'PERMZ' 0.2    1 46 1 112  1  1 /    Garn 3
   'PERMZ' 0.04   1 46 1 112  2  2 /    Garn 2
   'PERMZ' 0.25   1 46 1 112  3  3 /    Garn 1
   'PERMZ' 0.0    1 46 1 112  4  4 /    Not \t(inactive anyway)
   'PERMZ' 0.13   1 46 1 112  5  5 /    Ile 2.2
   'PERMZ' 0.13   1 46 1 112  6  6 /    Ile 2.1.3
   'PERMZ' 0.13   1 46 1 112  7  7 /    Ile 2.1.2
   'PERMZ' 0.13   1 46 1 112  8  8 /    Ile 2.1.1
   'PERMZ' 0.09   1 46 1 112  9  9 /    Ile 1.3
   'PERMZ' 0.07   1 46 1 112 10 10 /    Ile 1.2
   'PERMZ' 0.19   1 46 1 112 11 11 /    Ile 1.1
   'PERMZ' 0.13   1 46 1 112 12 12 /    Tofte 2.2
   'PERMZ' 0.64   1 46 1 112 13 13 /\tTofte 2.1.3
   'PERMZ' 0.64   1 46 1 112 14 14 /\tTofte 2.1.2
   'PERMZ' 0.64   1 46 1 112 15 15 /\tTofte 2.1.1
   'PERMZ' 0.64   1 46 1 112 16 16 /\tTofte 1.2.2
   'PERMZ' 0.64   1 46 1 112 17 17 /\tTofte 1.2.1
   'PERMZ' 0.016  1 46 1 112 18 18 /\tTofte 1.1
   'PERMZ' 0.004  1 46 1 112 19 19 /\tTilje 4
   'PERMZ' 0.004  1 46 1 112 20 20 /\tTilje 3
   'PERMZ' 1.0    1 46 1 112 21 21 /\tTilje 2
   'PERMZ' 1.0    1 46 1 112 22 22 /\tTilje 1
/
"""

NORNE_MULTZ_BLOCK = """EQUALS
  'MULTZ'    1.0      1  46  1 112   1   1  / Garn3       - Garn 2
  'MULTZ'    0.05     1  46  1 112  15  15  / Tofte 2.1.1 - Tofte 1.2.2
  'MULTZ'    0.001    1  46  1 112  18  18  / Tofte 1.1   - Tilje 4
  'MULTZ'    0.00001  1  46  1 112  20  20  / Tilje 3     - Tilje 2
-- The Top Tilje 2 barrier is included as MULTREGT = 0.0
/
"""

NX, NY, NZ = 46, 112, 22

PERMZ_PER_LAYER = [
    0.2, 0.04, 0.25, 0.0, 0.13, 0.13, 0.13, 0.13, 0.09, 0.07, 0.19, 0.13,
    0.64, 0.64, 0.64, 0.64, 0.64, 0.016, 0.004, 0.004, 1.0, 1.0,
]  # fmt: skip


def norne_grid_deck(body: str, **kwargs: bool) -> DeckFile:
    return DeckFile(f"METRIC\nSPECGRID\n {NX} {NY} {NZ} 1 F /\n{body}", **kwargs)


def small(body: str, grid: str = "3 1 1", **kwargs: bool) -> DeckFile:
    return DeckFile(f"METRIC\nSPECGRID\n {grid} 1 F /\n{body}", **kwargs)


def captured(
    function: Callable[..., typing.Any],
) -> tuple[DeckFile, list[str]] | tuple[DeckFile, list]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [str(w.message) for w in caught]


# --- the Norne records -------------------------------------------------------------------------


def rows_per_region(deck: DeckFile, keyword: str) -> list[int]:
    return [len(table) for table in deck.get(keyword)]


class TestTableDefaults:
    """A defaulted (`1*`) entry in a saturation table is interpolated from the entries around it."""

    def test_a_defaulted_entry_is_interpolated_against_the_first_column(self) -> None:
        rows = table(
            "SWOF\n 0.2 0.0 1.0 0.0\n 0.3 1* 0.7 1*\n 0.6 0.3 0.2 0.3\n 1.0 1.0 0.0 0.9 /\n"
        )
        # Between (0.2, 0.0) and (0.6, 0.3) at 0.3, and between (0.2, 0.0) and (0.6, 0.3) in Pc
        assert column(rows, "krw") == pytest.approx([0.0, 0.075, 0.3, 1.0])
        assert column(rows, "pcow") == pytest.approx([0.0, 0.075, 0.3, 0.9])
        assert column(rows, "krow") == pytest.approx([1.0, 0.7, 0.2, 0.0])

    def test_several_consecutive_defaults_lie_on_one_line(self) -> None:
        rows = table(
            "SWOF\n 0.2 0.0 1.0 0\n 0.4 1* 0.6 0\n 0.6 1* 0.3 0\n 0.8 0.8 0.1 0\n 1.0 1.0 0.0 0 /\n"
        )
        assert column(rows, "krw") == pytest.approx([0.0, 0.8 / 3, 1.6 / 3, 0.8, 1.0])

    def test_repeated_defaults_written_with_a_count_are_filled_too(self) -> None:
        rows = table("SWOF\n 0.2 0.0 1.0 0\n 0.4 2* 0\n 0.6 0.6 0.5 0\n 1.0 1.0 0.0 0 /\n")
        assert column(rows, "krw") == pytest.approx([0.0, 0.3, 0.6, 1.0])
        assert column(rows, "krow") == pytest.approx([1.0, 0.75, 0.5, 0.0])

    def test_a_default_in_the_first_row_is_reported_with_its_table_and_row(self) -> None:
        with pytest.raises(DeckParseError, match=r"SWOF.*default designator.*table 1, row 1"):
            table("SWOF\n 0.2 1* 1.0 0\n 0.6 0.3 0.2 0\n 1.0 1.0 0.0 0 /\n")

    def test_a_default_in_the_last_row_takes_the_last_given_value(self) -> None:
        rows = table("SWOF\n 0.2 0.0 1.0 0\n 0.6 0.3 0.2 0\n 1.0 1* 0.0 0 /\n")
        assert column(rows, "krw") == pytest.approx([0.0, 0.3, 0.3])

    def test_the_second_table_is_named_when_its_entry_is_the_one_defaulted(self) -> None:
        with pytest.raises(DeckParseError, match=r"table 2, row 1"):
            table("SWOF\n 0.2 0 1 0\n 1 1 0 0 /\n 0.2 1* 1 0\n 1 1 0 0 /\n")

    def test_a_default_in_the_first_column_is_reported(self) -> None:
        with pytest.raises(DeckParseError, match="default designator"):
            table("SWOF\n 0.2 0.0 1.0 0\n 1* 0.3 0.2 0\n 1.0 1.0 0.0 0 /\n")

    def test_a_table_without_defaults_is_unchanged(self) -> None:
        rows = table("SWOF\n 0.2 0.0 1.0 0\n 0.5 0.25 0.4 0.1\n 1.0 1.0 0.0 0 /\n")
        assert rows == [
            {"sw": 0.2, "krw": 0.0, "krow": 1.0, "pcow": 0.0},
            {"sw": 0.5, "krw": 0.25, "krow": 0.4, "pcow": 0.1},
            {"sw": 1.0, "krw": 1.0, "krow": 0.0, "pcow": 0.0},
        ]

    def test_a_single_row_table_still_rejects_a_default(self) -> None:
        with pytest.raises(DeckParseError, match="default designator"):
            DeckFile(HEAD + "PVTW\n 3600 1.0 3e-6 1* 0 /\n").get("PVTW")


class TestNestedTableDefaults:
    """A defaulted (`1*`) entry in a PVTO or PVTG group is read like one in a flat table."""

    def test_a_pvto_group_interpolates_a_defaulted_entry_against_pressure(self) -> None:
        rows = DeckFile(HEAD + "PVTO\n 0.5 100 1.2 1.0\n 200 1* 0.8\n 400 1.0 0.6 /\n/\n").get(
            "PVTO"
        )[0]  # type: ignore[index]
        assert [row["fvf"] for row in rows] == pytest.approx([1.2, 1.2 - 0.2 / 3, 1.0])
        assert {row["solution_gor"] for row in rows} == {0.5}

    def test_a_pvto_default_in_the_first_row_of_a_group_names_table_group_and_row(self) -> None:
        with pytest.raises(DeckParseError, match=r"PVTO.*table 1, solution_gor 0.7, row 1"):
            DeckFile(HEAD + "PVTO\n 0.5 100 1.2 1.0 /\n 0.7 100 1* 1.0\n 300 1.0 0.6 /\n/\n").get(
                "PVTO"
            )

    def test_a_pvto_default_for_the_key_or_the_saturated_pressure_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match=r"solution_gor.*default designator"):
            DeckFile(HEAD + "PVTO\n 1* 100 1.2 1.0 /\n/\n").get("PVTO")
        with pytest.raises(DeckParseError, match=r"pressure.*default designator"):
            DeckFile(HEAD + "PVTO\n 0.5 1* 1.2 1.0 /\n/\n").get("PVTO")

    def test_a_pvtg_group_takes_the_last_given_value_for_a_default_in_its_last_row(self) -> None:
        rows = DeckFile(HEAD + "PVTG\n 500 0.0 0.9 0.02\n 0.1 0.8 0.03\n 0.2 1* 0.04 /\n/\n").get(
            "PVTG"
        )[0]  # type: ignore[index]
        assert [row["fvf"] for row in rows] == pytest.approx([0.9, 0.8, 0.8])
        assert {row["pressure"] for row in rows} == {500.0}

    def test_a_pvto_table_without_defaults_is_unchanged(self) -> None:
        rows = DeckFile(HEAD + "PVTO\n 0.5 100 1.2 1.0\n 200 1.1 0.8 /\n/\n").get("PVTO")[0]  # type: ignore[index]
        assert rows == [
            {"pressure": 100.0, "fvf": 1.2, "viscosity": 1.0, "solution_gor": 0.5},
            {"pressure": 200.0, "fvf": 1.1, "viscosity": 0.8, "solution_gor": 0.5},
        ]


class TestRecordsThatStopEarly:
    """A record may leave out its trailing items, which then take their defaults."""

    def test_pvtw_without_its_viscosibility_takes_zero(self) -> None:
        rows = DeckFile(HEAD + "PVTW\n 6000 1 3e-6 0.3 /\n").get("PVTW")[0]  # type: ignore[index]
        assert rows[0]["viscosity"] == 0.3
        assert rows[0]["viscosibility"] == 0.0

    @pytest.mark.parametrize(
        ("record", "water", "gas"),
        [("53.66 64.49", 64.49, None), ("53.66", None, None), ("53.66 64.49 0.06", 64.49, 0.06)],
    )
    def test_density_leaves_out_the_items_it_does_not_give(
        self, record: str, water: float | None, gas: float | None
    ) -> None:
        rows = DeckFile(HEAD + f"DENSITY\n {record} /\n").get("DENSITY")[0]  # type: ignore[index]
        assert rows[0]["oil"] == 53.66
        assert rows[0]["water"] == water
        assert rows[0]["gas"] == gas

    def test_a_record_missing_a_required_item_is_still_refused(self) -> None:
        with pytest.raises(DeckParseError):
            DeckFile(HEAD + "PVTW\n 6000 1 /\n").get("PVTW")


class TestRegionTables:
    """Tables for several regions are read as one table per region."""

    @pytest.mark.parametrize(
        "layout",
        [
            "closing slash on the last row",
            "closing slash on its own line",
            "extra slash closing the keyword",
        ],
    )
    def test_each_region_gets_its_own_table(self, layout: str) -> None:
        if layout == "closing slash on the last row":
            body = "\n".join(packed(table) + " /" for table in TABLES)
        elif layout == "closing slash on its own line":
            body = "\n".join(packed(table) + "\n/" for table in TABLES)
        else:
            body = "\n".join(packed(table) + "\n/" for table in TABLES) + "\n/"
        deck_file = make("3 1", "PROPS\nSWOF\n" + body)
        assert first_columns(deck_file, "SWOF") == EXPECTED
        for table, expected in zip(deck_file.get("SWOF"), TABLES, strict=True):
            assert [row["krow"] for row in table] == [row[2] for row in expected]

    def test_missing_tabdims_means_one_table(self) -> None:
        deck_file = make(None, "PROPS\nSWOF\n" + packed(TABLES[0]) + " /")
        assert first_columns(deck_file, "SWOF") == [EXPECTED[0]]

    def test_defaulted_table_count_means_one_table(self) -> None:
        deck_file = make("1*", "PROPS\nSWOF\n" + packed(TABLES[0]) + " /")
        assert first_columns(deck_file, "SWOF") == [EXPECTED[0]]

    def test_keyword_repeated_once_per_region_gives_one_table_each(self) -> None:
        body = "\n".join("SWOF\n" + packed(table) + " /" for table in TABLES)
        deck_file = make("3 1", "PROPS\n" + body)
        assert first_columns(deck_file, "SWOF") == EXPECTED

    def test_gas_oil_and_pvt_tables_are_split_per_region(self) -> None:
        sgof = [[(0.0, 0.0, 1.0, 0.0), (0.5, 0.4, 0.2, 0.2), (0.9, 1.0, 0.0, 0.5)]] * 2
        pvdo = [[(100.0, 1.2, 1.0), (4000.0, 1.1, 1.2)], [(110.0, 1.3, 1.0), (4100.0, 1.15, 1.2)]]
        body = (
            "PROPS\nSGOF\n"
            + "\n".join(packed(table) + "\n/" for table in sgof)
            + "\nPVDO\n"
            + "\n".join(packed(table) + "\n/" for table in pvdo)
        )
        deck_file = make("2 2", body)
        assert [len(table) for table in deck_file.get("SGOF")] == [3, 3]
        assert [[row["pressure"] for row in table] for table in deck_file.get("PVDO")] == [
            [100.0, 4000.0],
            [110.0, 4100.0],
        ]


class TestRecordNotesAndRegionTables:
    """Record notes and per-region tables."""

    def test_norne_vertical_permeability_multipliers_all_apply_whatever_follows_each_slash(
        self,
    ) -> None:
        deck = norne_grid_deck(f"PERMX\n {NX * NY * NZ}*100 /\n{NORNE_PERMZ_BLOCK}", strict=True)
        permz = deck.get("PERMZ").reshape(NZ, NY, NX)
        # One multiplier per layer, uniform across the layer.
        assert np.allclose(permz.min(axis=(1, 2)), permz.max(axis=(1, 2)))
        assert np.allclose(permz[:, 0, 0] / 100.0, PERMZ_PER_LAYER)
        assert np.allclose(deck.get("PERMY"), 100.0)

    def test_norne_notes_cause_no_warnings_and_no_phantom_operators(self) -> None:
        _, messages = captured(
            lambda: norne_grid_deck(f"PERMX\n {NX * NY * NZ}*100 /\n{NORNE_PERMZ_BLOCK}")
        )
        assert messages == []
        deck = norne_grid_deck(f"PERMX\n {NX * NY * NZ}*100 /\n{NORNE_PERMZ_BLOCK}")
        # `Garn`, `Ile`, `Tofte`, ... were once read as the targets of operators of their own.
        assert deck.get("GARN") is None and deck.get("TOFTE") is None

    def test_norne_multz_barriers_apply_to_the_layers_they_name(self) -> None:
        deck = norne_grid_deck(NORNE_MULTZ_BLOCK, strict=True)
        multz = deck.get("MULTZ").reshape(NZ, NY, NX)[:, 0, 0]
        expected = np.ones(NZ)
        expected[0], expected[14], expected[17], expected[19] = 1.0, 0.05, 0.001, 0.00001
        assert np.allclose(multz, expected)

    # --- notes after the closing slash -------------------------------------------------------------

    def test_text_after_a_records_closing_slash_is_dropped(self) -> None:
        body = "\n 'PERMZ' 0.2 1 1 /  Garn 3\n 'PERMZ' 0.04 2 2 /\tGarn 2 (x)\n/\n"
        assert strip_record_notes(body) == "\n 'PERMZ' 0.2 1 1 /\n 'PERMZ' 0.04 2 2 /\n/\n"

    def test_a_second_slash_is_not_a_note_and_a_quoted_slash_is_not_a_record_end(self) -> None:
        assert strip_record_notes("\n 'A' 1 / /  \n") == "\n 'A' 1 / /  \n"
        assert strip_record_notes("\n 'a / b' 2 / note\n") == "\n 'a / b' 2 /\n"
        assert strip_record_notes("\n 1 2 3\n") == "\n 1 2 3\n"

    def test_a_note_never_makes_a_single_record_keyword_a_multi_record_one(self) -> None:
        deck = Deck(
            strip_comments("PORO\n 1 2 3 / porosity, from the core data\nPERMX\n 4 5 6 /\n")
        )
        poro = deck.get_first_record_for("PORO")
        assert poro is not None and "/" not in poro.body
        assert poro.body.split() == ["1", "2", "3"]

    def test_notes_are_dropped_in_every_kind_of_keyword(self) -> None:
        deck = small(
            "PORO\n 0.1 0.2 0.3 / the porosity\n"
            "EQUALS\n 'PERMX' 5 / first layer\n 'PERMY' 6 / second layer\n/\n"
            "TSTEP\n 10 / ten days\n",
            strict=True,
        )
        assert deck.get("PORO").tolist() == pytest.approx([0.1, 0.2, 0.3])
        assert deck.get("PERMX").tolist() == pytest.approx([5.0] * 3)
        assert deck.get("PERMY").tolist() == pytest.approx([6.0] * 3)
        assert deck.report_times == [0.0, 10.0]

    def test_a_note_with_an_apostrophe_is_not_an_unterminated_quote(self) -> None:
        _, messages = captured(lambda: small("PORO\n 0.1 0.2 0.3 / don't round it\n", strict=True))
        assert messages == []

    def test_a_slash_in_a_note_that_is_not_a_record_is_dropped_without_comment(self) -> None:
        deck, messages = captured(
            lambda: small("EQUALS\n 'PERMX' 5 / kv/kh factor\n 'PERMY' 6 /\n/\n", strict=True)
        )
        assert messages == []
        assert deck.get("PERMX").tolist() == pytest.approx([5.0] * 3)
        assert deck.get("PERMY").tolist() == pytest.approx([6.0] * 3)

    def test_a_second_record_on_the_same_line_is_ignored_with_a_warning(self) -> None:
        body = "EQUALS\n 'PERMX' 5 / 'PERMY' 6 /\n/\n"
        deck, messages = captured(lambda: small(body))
        assert any("looks like another record" in m and "PERMY" in m for m in messages)
        assert deck.get("PERMX").tolist() == pytest.approx([5.0] * 3)
        assert deck.get("PERMY") is None
        with pytest.raises(DeckParseError, match="looks like another record"):
            small(body, strict=True)

    def test_a_second_record_after_a_single_record_is_also_reported(self) -> None:
        _, messages = captured(lambda: small("PORO\n 0.1 0.2 0.3 / 0.4 0.5 0.6 /\n"))
        assert any("looks like another record" in m for m in messages)

    def test_free_text_keeps_a_slash_in_its_text(self) -> None:
        deck = small("TITLE\nbase case / sensitivity 2\n")
        assert deck.get("TITLE") == "base case / sensitivity 2"

    def test_include_ignores_a_note_after_its_closing_slash(self, tmp_path: Path) -> None:
        (tmp_path / "poro.inc").write_text("PORO\n 0.1 0.2 0.3 /")  # no trailing newline
        main = tmp_path / "main.DATA"
        main.write_text(
            "METRIC\nSPECGRID\n 3 1 1 1 F /\nINCLUDE\n 'poro.inc' /  the porosity, 2.1.3\nPERMX\n 4 5 6 /\n"
        )
        deck = DeckFile(main, strict=True)
        assert deck.get("PORO").tolist() == pytest.approx([0.1, 0.2, 0.3])
        assert deck.get("PERMX").tolist() == pytest.approx([4.0, 5.0, 6.0])

    def test_terminator_search_is_unchanged_by_notes(self) -> None:
        assert find_terminator("'a/b' 1 / note") == 8

    # --- one table per region ----------------------------------------------------------------------

    def test_one_row_per_region_keywords_give_one_entry_per_region(self) -> None:
        deck = DeckFile(
            "FIELD\nDENSITY\n 50 62 0.06 /\n 45 63 0.07 /\n"
            "PVTW\n 4000 1.0 3e-6 0.5 0 /\n 3000 1.1 3e-6 0.6 0 /\n"
            "ROCK\n 4000 3e-6 /\n 3000 5e-6 /\n"
        )
        for keyword in ("DENSITY", "PVTW", "ROCK"):
            assert rows_per_region(deck, keyword) == [1, 1], keyword
        assert [table[0]["oil"] for table in deck.get("DENSITY")] == [50.0, 45.0]
        assert [table[0]["reference_pressure"] for table in deck.get("PVTW")] == [4000.0, 3000.0]

    def test_one_table_per_region_keywords_give_one_entry_per_region(self) -> None:
        deck = DeckFile(
            "FIELD\nSWOF\n 0.2 0 1 0\n 0.6 0.3 0.3 0\n 1.0 1 0 0 /\n 0.1 0 1 0\n 0.9 1 0 0 /\n"
            "PVDO\n 100 1.2 0.8\n 200 1.1 0.9 /\n 100 1.3 0.7\n 200 1.2 0.8\n 300 1.1 0.9 /\n"
            "RSVD\n 1000 0.5\n 5000 0.6 /\n 1000 0.4\n 5000 0.5 /\n"
        )
        assert rows_per_region(deck, "SWOF") == [3, 2]
        assert rows_per_region(deck, "PVDO") == [2, 3]
        assert rows_per_region(deck, "RSVD") == [2, 2]
        assert deck.get("SWOF")[1][0]["sw"] == pytest.approx(0.1)

    def test_a_single_region_is_a_single_entry_however_it_is_written(self) -> None:
        packed = DeckFile("FIELD\nSWOF\n 0.2 0 1 0\n 0.6 0.3 0.3 0\n 1.0 1 0 0 /\n").get("SWOF")
        compact = DeckFile("FIELD\nSWOF\n 0.2 0 1 0 /\n 0.6 0.3 0.3 0 /\n 1.0 1 0 0 /\n/\n").get(
            "SWOF"
        )
        assert len(packed) == len(compact) == 1
        assert packed == compact

    def test_compact_style_needs_the_closing_lone_slash(self) -> None:
        # Without it, rows each closed by a `/` are separate regions, as in Eclipse.
        rows = DeckFile("FIELD\nSWOF\n 0.2 0 1 0 /\n 1.0 1 0 0 /\n").get("SWOF")
        assert [len(table) for table in rows] == [1, 1]

    def test_a_segment_with_a_partial_row_is_rejected(self) -> None:
        with pytest.raises(DeckParseError, match="expected a multiple of 4"):
            DeckFile("FIELD\nSWOF\n 0.2 0 1 0\n 0.6 0.3 /\n").get("SWOF")

    def test_empty_segments_are_not_regions(self) -> None:
        tables = DeckFile("FIELD\nSWOF\n 0.2 0 1 0\n 1.0 1 0 0 /\n /\n").get("SWOF")
        assert [len(table) for table in tables] == [2]

    def test_tracer_tables_are_one_per_region(self) -> None:
        deck = small("TVDPFSEA\n 1000 0.0\n 5000 1.5 /\n 1000 2.0\n 5000 3.0 /\n")
        first, second = deck.get("TVDPFSEA")
        assert [row["concentration"] for row in first] == [0.0, 1.5]
        assert [row["concentration"] for row in second] == [2.0, 3.0]

    def test_the_pvt_of_each_region_comes_from_its_own_entries(self) -> None:
        deck = DeckFile(
            "FIELD\nSPECGRID\n 2 1 1 1 F /\n"
            "DENSITY\n 50 62 0.06 /\n 45 63 0.07 /\n"
            "PVTW\n 4000 1.0 3e-6 0.5 0 /\n 3000 1.1 3e-6 0.6 0 /\n"
        )
        first, second = (StaticPVT.from_deck(deck, pvtnum=n) for n in (1, 2))
        assert (first.stock_tank_oil_density, second.stock_tank_oil_density) == (50.0, 45.0)
        assert (first.water_reference_pressure, second.water_reference_pressure) == (
            4000.0,
            3000.0,
        )
        assert (first.water_reference_fvf, second.water_reference_fvf) == (1.0, 1.1)

    def test_two_saturation_tables_make_two_saturation_regions(self) -> None:
        deck = DeckFile(
            "FIELD\nSPECGRID\n 2 1 1 1 F /\n"
            "SWOF\n 0.2 0 1 0\n 0.6 0.3 0.3 0\n 1.0 1 0 0 /\n 0.1 0 1 0\n 0.5 0.2 0.4 0\n 1.0 1 0 0 /\n"
            "SGOF\n 0 0 1 0\n 0.5 0.4 0.1 0\n 0.9 1 0 0 /\n 0 0 1 0\n 0.4 0.3 0.1 0\n 0.9 1 0 0 /\n"
        )
        assert len(SatFunc.from_deck(deck)) == 2


class TestJfuncParses:
    def test_every_item_is_read(self) -> None:
        from bores.deck import DeckFile

        record = DeckFile("METRIC\nSPECGRID\n 2 1 1 1 F /\nJFUNC\n GAS 30 20 0.4 0.6 Z /\n").get(
            "JFUNC"
        )
        assert record == dict(
            curves="GAS",
            oil_water_surface_tension=30.0,
            gas_oil_surface_tension=20.0,
            alpha=0.4,
            beta=0.6,
            direction="Z",
        )

    def test_the_items_left_out_take_their_defaults(self) -> None:
        from bores.deck import DeckFile

        record = DeckFile("METRIC\nSPECGRID\n 2 1 1 1 F /\nJFUNC\n WATER 30 /\n").get("JFUNC")
        assert record["curves"] == "WATER"
        assert record["gas_oil_surface_tension"] is None
        assert (record["alpha"], record["beta"], record["direction"]) == (0.5, 0.5, "XY")

    def test_a_bare_keyword_means_both_curves_with_the_defaults(self) -> None:
        from bores.deck import DeckFile

        record = DeckFile("METRIC\nSPECGRID\n 2 1 1 1 F /\nJFUNC\n /\n").get("JFUNC")
        assert record["curves"] == "BOTH"
        assert record["oil_water_surface_tension"] is None
