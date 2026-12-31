"""Tests for `bores.deck.core`: tokenising, records, headers, arrays and schedule dates."""

import itertools
import os
import random
import time
import typing
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from bores.datastructures import GridDimensions
from bores.deck import Deck, DeckFile, core
from bores.deck import keywords as keyword_module
from bores.deck.core import (
    INCLUDE_SCAN_CHUNK,
    DeckParseError,
    find_terminator,
    first_segment,
    may_contain_include,
    parse_floats,
    parse_numeric_runs,
    split_segments,
    strip_comments,
    tokenize,
)
from bores.deck.keywords import DISGASW, OLDTRAN, RUNSUM
from bores.deck.keywords import base as keywords_base
from bores.deck.keywords.base import ArrayKeyword
from bores.deck.keywords.summary import MnemonicReportKeyword
from bores.deck.operators import get_box_view
from bores.errors import GridImportError
from bores.grids.io.grdecl import load_grdecl
from bores.types import FloatArray, Number, OneDimension, UnitSystem

HEADER = "METRIC\nSPECGRID\n 2 1 1 1 F /\n"


def scan(text: str) -> Deck:
    return Deck(strip_comments(text))


DECK = """RUNSPEC
FIELD
DIMENS
 1 1 1 /
GRID
OLDTRAN
PROPS
ROCK
   6000  0.000001
/

SOLUTION ==========================================
SUMMARY ===========================================
RUNSUM
"""

HEADER_report_case_and_encoding = "RUNSPEC\nFIELD\nSPECGRID\n 10 10 3 1 F /\n"


def parse(
    body: str, keyword: MnemonicReportKeyword
) -> list[dict[str, dict | Number | list]] | None:
    return DeckFile(HEADER_report_case_and_encoding + body, encoding="utf-8").get(keyword)


HEADER_strict_and_lexical_correctness = "METRIC\nSPECGRID\n 3 1 1 1 F /\n"


def make(body: str, **kwargs: bool) -> DeckFile:
    return DeckFile(HEADER_strict_and_lexical_correctness + body, **kwargs)


def captured(
    function: Callable[..., typing.Any],
) -> tuple[DeckFile, list[str]] | tuple[DeckFile, list]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [str(w.message) for w in caught]


# --- quote-aware lexing ------------------------------------------------------------------------

UNTERMINATED_MIDDLE = "PORO\n 0.1 0.2 0.3\nPERMX\n 5 5 5 /\n"


def make_arrays_and_schedule_correctness(
    body: str, grid: str = "3 1 1", **kwargs: bool
) -> DeckFile:
    return DeckFile(f"METRIC\nSPECGRID\n {grid} 1 F /\n{body}", **kwargs)


def captured_arrays_and_schedule_correctness(
    function: Callable[..., typing.Any],
) -> (
    tuple[FloatArray[OneDimension], list[str]]
    | tuple[FloatArray[OneDimension], list]
    | tuple[list[Number], list[str]]
    | tuple[list[Number], list]
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [str(w.message) for w in caught]


def runs_of(text: str) -> typing.Any:
    return [
        (
            run.entry_count,
            run.values.tolist() if isinstance(run.values, np.ndarray) else run.values,
        )
        for run in parse_numeric_runs(text, name="X")
    ]


# --- numeric reader ----------------------------------------------------------------------------

COORD_1x1 = "0 0 0 0 0 1 1 0 0 1 0 1 0 1 0 0 1 1 1 1 0 1 1 1"


def reference(
    nx: int, ny: int, nz: int, initial: Number, ops: list[tuple[str, Number, tuple]]
) -> list[Number]:
    cells = {(i, j, k): initial for i, j, k in itertools.product(range(nx), range(ny), range(nz))}
    for op, value, (i1, i2, j1, j2, k1, k2) in ops:
        for i, j, k in itertools.product(range(i1 - 1, i2), range(j1 - 1, j2), range(k1 - 1, k2)):
            old = cells[i, j, k]
            cells[i, j, k] = {
                "EQUALS": value,
                "ADD": old + value,
                "MULTIPLY": old * value,
                "MAXVALUE": max(old, value),
                "MINVALUE": min(old, value),
            }[op]
    return [cells[i, j, k] for k in range(nz) for j in range(ny) for i in range(nx)]


def clock(body: str, **kwargs: bool) -> list[Number]:
    return DeckFile("METRIC\n" + body, **kwargs).report_times


class TestIncludeRoot:
    """`include_root` confines what `INCLUDE` may read, and none leaves it as open as it was."""

    @pytest.fixture
    def project(self, tmp_path: Path) -> Path:
        (tmp_path / "outside.inc").write_text("PORO\n 3*0.9 /\n")
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "poro.inc").write_text("PORO\n 3*0.2 /\n")
        return tmp_path

    @staticmethod
    def write_deck(project: Path, *, include: str) -> Path:
        main = project / "root" / "main.DATA"
        main.write_text(f"METRIC\nSPECGRID\n 3 1 1 1 F /\nINCLUDE\n '{include}' /\n")
        return main

    def test_an_include_inside_the_root_is_read(self, project: Path) -> None:
        main = self.write_deck(project, include="poro.inc")
        deck = DeckFile(main, include_root=project / "root")
        assert deck.get("PORO").tolist() == [0.2, 0.2, 0.2]

    @pytest.mark.parametrize("kind", ["parent", "absolute", "symlink", "nested"])
    def test_an_include_that_leaves_the_root_is_refused_without_its_contents(
        self, project: Path, kind: str
    ) -> None:
        outside = project / "outside.inc"
        if kind == "parent":
            main = self.write_deck(project, include="../outside.inc")
        elif kind == "absolute":
            main = self.write_deck(project, include=str(outside))
        elif kind == "symlink":
            try:
                (project / "root" / "link.inc").symlink_to(outside)
            except OSError:
                pytest.skip("symbolic links are not available")
            main = self.write_deck(project, include="link.inc")
        else:
            (project / "root" / "nested.inc").write_text(f"INCLUDE\n '{outside}' /\n")
            main = self.write_deck(project, include="nested.inc")
        with pytest.raises(DeckParseError, match="include_root") as error:
            DeckFile(main, include_root=project / "root")
        assert "0.9" not in str(error.value)

    def test_a_missing_file_outside_the_root_does_not_say_whether_it_exists(
        self, project: Path
    ) -> None:
        main = self.write_deck(project, include="../nothing.inc")
        with pytest.raises(DeckParseError, match="include_root"):
            DeckFile(main, include_root=project / "root")

    def test_without_a_root_any_file_is_followed(self, project: Path) -> None:
        main = self.write_deck(project, include="../outside.inc")
        assert DeckFile(main).get("PORO").tolist() == [0.9, 0.9, 0.9]

    def test_the_deck_itself_need_not_be_below_the_root(self, project: Path) -> None:
        main = self.write_deck(project, include="poro.inc")
        elsewhere = project / "elsewhere"
        elsewhere.mkdir()
        deck = DeckFile(main, include_root=project / "root")
        assert deck.path == main
        assert DeckFile(main, include_root=elsewhere.parent / "root").path == main


class TestIncludeLimits:
    """Includes that multiply, or that are not files, do not exhaust the machine."""

    def test_directives_over_the_count_are_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "a.inc").write_text("-- nothing\n")
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\n" + "INCLUDE\n 'a.inc' /\n" * 5)
        monkeypatch.setattr(core, "MAXIMUM_INCLUDE_COUNT", 4)
        with pytest.raises(DeckParseError, match="MAXIMUM_INCLUDE_COUNT"):
            DeckFile(main)

    def test_includes_that_double_at_each_level_end_at_the_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for level in range(20):
            (tmp_path / f"{level}.inc").write_text(f"INCLUDE\n '{level + 1}.inc' /\n" * 2)
        (tmp_path / "20.inc").write_text("-- end\n")
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nINCLUDE\n '0.inc' /\n")
        with pytest.raises(DeckParseError, match="MAXIMUM_INCLUDE_COUNT"):
            DeckFile(main)

    def test_a_deck_that_expands_over_the_size_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "a.inc").write_text("-- " + "x" * 200 + "\n")
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\n" + "INCLUDE\n 'a.inc' /\n" * 5)
        monkeypatch.setattr(core, "MAXIMUM_DECK_BYTES", 600)
        with pytest.raises(DeckParseError, match="MAXIMUM_DECK_BYTES"):
            DeckFile(main)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_as_the_deck_is_refused_and_not_waited_for(self, tmp_path: Path) -> None:
        path = tmp_path / "deck.DATA"
        os.mkfifo(path)
        with pytest.raises(DeckParseError, match="not a regular file"):
            DeckFile(path)

    def test_a_grid_declared_over_the_cell_limit_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(DeckParseError, match="more than the 100,000,000 cells"):
            DeckFile.from_text("METRIC\nSPECGRID\n 100000 100000 100000 1 F /\n")


class TestRecordBodies:
    """Records may span lines and end at `/`."""

    def test_single_record_body_stops_before_its_terminator(self) -> None:
        deck = scan(HEADER + "PORO\n 0.1 0.2 /\n")
        record = deck.get_first_record_for("PORO")
        assert record is not None
        assert "/" not in record.body
        assert record.body.split() == ["0.1", "0.2"]
        # So parsers can use the body as it is, with no second copy cut out of it.
        assert first_segment(record.body) is record.body

    def test_body_of_a_keyword_with_several_records_keeps_all_of_them(self) -> None:
        deck = scan(HEADER + "EQUALS\n 'PORO' 0.2 /\n 'PERMX' 100 /\n/\nPORO\n 0.1 0.2 /\n")
        record = deck.get_first_record_for("EQUALS")
        assert record is not None
        assert record.body.count("/") == 3
        assert first_segment(record.body).split() == ["'PORO'", "0.2"]

    def test_quoted_slash_does_not_end_a_single_record_body(self) -> None:
        deck = scan("RESTART\n 'run/CASE1' 5 /\n")
        record = deck.get_first_record_for("RESTART")
        assert record is not None
        assert record.body == "\n 'run/CASE1' 5 "

    def test_free_text_body_is_left_alone(self) -> None:
        deck = scan("TITLE\nmy case /\nFIELD\n")
        record = deck.get_first_record_for("TITLE")
        assert record is not None
        assert record.body == "\nmy case /\n"
        assert DeckFile(HEADER.replace("METRIC", "FIELD") + "TITLE\nmy case /\n").get("TITLE")

    def test_nullary_and_unterminated_records_have_an_empty_body(self) -> None:
        deck = scan("OIL\nWATER\n")
        assert [record.body for record in deck.records] == ["", ""]

    def test_a_final_terminator_without_a_trailing_newline_is_trimmed(self) -> None:
        deck = scan(HEADER + "PORO\n 0.1 0.2 /")
        record = deck.get_first_record_for("PORO")
        assert record is not None
        assert record.body.split() == ["0.1", "0.2"]
        assert DeckFile(HEADER + "PORO\n 0.1 0.2 /").get("PORO").tolist() == pytest.approx([
            0.1,
            0.2,
        ])

    def test_tables_with_one_or_several_rows_read_the_same(self) -> None:
        one = DeckFile("FIELD\nPVDO\n 100 1.2 0.8 /\n")
        two = DeckFile("FIELD\nPVDO\n 100 1.2 0.8\n 200 1.1 0.9 /\n")
        assert len(one.get("PVDO")[0]) == 1
        assert len(two.get("PVDO")[0]) == 2


class TestDecoratedHeadersAndLocations:
    """Keyword headers with decorations, and the file locations reported for errors."""

    def test_header_with_trailing_equals_ends_previous_keyword(self) -> None:
        deck_file = DeckFile(DECK)
        rock = deck_file.get("ROCK")
        assert rock == [[{"reference_pressure": 6000.0, "compressibility": 1e-06}]]

    def test_new_flag_keywords_are_read(self) -> None:
        deck_file = DeckFile(DECK + "\n")
        assert deck_file.get(OLDTRAN) is True
        assert deck_file.get(RUNSUM) is True
        assert deck_file.get(DISGASW) is None

    def test_records_carry_line_numbers(self) -> None:
        deck_file = DeckFile(DECK)
        lines = {record.keyword: record.line for record in deck_file.deck.records}
        assert lines["RUNSPEC"] == 1
        assert lines["ROCK"] == 8

    def test_parse_error_names_the_line(self) -> None:
        deck_file = DeckFile("FIELD\nDIMENS\n 1 1 1 /\nROCK\n 6000 abc /\n/\n")
        with pytest.raises(DeckParseError, match=r"ROCK` \(line 4\)"):
            deck_file.get("ROCK")


class TestReportCaseAndEncoding:
    """`RPTRST`/`RPTSCHED` occurrences, case-insensitive keywords and encoding errors."""

    def test_every_occurrence_is_read_with_its_schedule_time(self) -> None:
        records = parse(
            "RPTRST\n 'BASIC=1' /\nTSTEP\n 5 /\nRPTRST\n 'BASIC=2' 'FREQ=3' ALLPROPS /\n",
            keyword_module.RPTRST,
        )
        assert records == [
            {"mnemonics": {"BASIC": 1}, "flags": [], "schedule_time": 0.0},
            {
                "mnemonics": {"BASIC": 2, "FREQ": 3, "ALLPROPS": None},
                "flags": [],
                "schedule_time": 5.0,
            },
        ]

    def test_mnemonics_are_upper_cased_and_empty_occurrence_is_kept(self) -> None:
        (record,) = parse("RPTSCHED\n 'pres' 'fip=2' /\n", keyword_module.RPTSCHED)
        assert record["mnemonics"] == {"PRES": None, "FIP": 2}
        (record,) = parse("RPTRST\n /\n", keyword_module.RPTRST)
        assert record["mnemonics"] == {} and record["flags"] == []

    def test_positional_integer_form_keeps_order_and_defaults(self) -> None:
        (record,) = parse("RPTSCHED\n 1 1 1 0 0 0 /\n", keyword_module.RPTSCHED)
        assert record["flags"] == [1, 1, 1, 0, 0, 0] and record["mnemonics"] == {}
        (record,) = parse("RPTRST\n 1 1* 0 2* /\n", keyword_module.RPTRST)
        assert record["flags"] == [1, None, 0, None, None]

    def test_mixed_forms_and_bad_levels_are_rejected(self) -> None:
        with pytest.raises(DeckParseError, match="cannot be mixed"):
            parse("RPTRST\n 1 BASIC=2 /\n", keyword_module.RPTRST)
        with pytest.raises(DeckParseError, match="non-integer"):
            parse("RPTRST\n BASIC=x /\n", keyword_module.RPTRST)

    def test_keywords_are_case_insensitive(self) -> None:
        deck = DeckFile(
            "runspec\nfield\nSpecGrid\n 2 2 1 1 F /\nporo\n4*0.25 /\nbpr\n1 1 1 /\n/\ninit\n",
            encoding="utf-8",
        )
        assert deck.deck.keywords == ["RUNSPEC", "FIELD", "SPECGRID", "PORO", "BPR", "INIT"]
        assert list(deck.get("PORO")) == [0.25] * 4
        assert deck.get(keyword_module.BPR) == [{"i": 1, "j": 1, "k": 1}]
        assert deck.get(keyword_module.INIT) is True

    def test_title_text_is_not_mistaken_for_a_keyword_in_any_case(self) -> None:
        deck = DeckFile("title\nspe1\nrunspec\nfield\n", encoding="utf-8")
        assert deck.deck.keywords == ["TITLE", "RUNSPEC", "FIELD"]

    def test_wrong_encoding_error_says_what_to_do(self, tmp_path: Path) -> None:
        path = tmp_path / "case.data"
        path.write_bytes("RUNSPEC\n-- caf\u00e9\nFIELD\n".encode("utf-8"))
        for source in (path, str(path), path.read_bytes()):
            with pytest.raises(DeckParseError, match="pass it as `encoding=`") as info:
                DeckFile(source)
            assert "ascii" in str(info.value)
        assert DeckFile(path, encoding="utf-8").deck.keywords == ["RUNSPEC", "FIELD"]

    def test_unknown_encoding_is_reported(self) -> None:
        with pytest.raises(DeckParseError, match="not a known text encoding"):
            DeckFile(b"RUNSPEC\n", encoding="no-such-codec")

    def test_included_file_in_the_wrong_encoding_raises_instead_of_being_corrupted(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "inc.inc").write_bytes("PORO\n4*0.25 /\n-- caf\u00e9\n".encode("utf-8"))
        main = tmp_path / "main.data"
        main.write_text(
            "RUNSPEC\nFIELD\nSPECGRID\n 2 2 1 1 F /\nGRID\nINCLUDE\n 'inc.inc' /\n",
            encoding="utf-8",
        )
        with pytest.raises(DeckParseError, match=r"inc.inc.*pass it as `encoding=`"):
            DeckFile(main)
        assert list(DeckFile(main, encoding="utf-8").get("PORO")) == [0.25] * 4


class TestStrictAndLexicalCorrectness:
    """Strict parsing and lexical edge cases."""

    def test_comment_markers_inside_quotes_are_kept(self) -> None:
        text = "RESTART\n 'CASE--A' 5 / -- trailing\n"
        assert strip_comments(text) == "RESTART\n 'CASE--A' 5 / \n"
        assert strip_comments('X "a -- b" -- c\n') == 'X "a -- b" \n'

    def test_unclosed_quote_does_not_hide_a_comment(self) -> None:
        assert strip_comments("A 'oops -- gone\nB\n") == "A 'oops \nB\n"

    def test_stripping_comments_from_text_without_any_is_free(self) -> None:
        text = "PORO\n1 2 3 /\n"
        assert strip_comments(text) is text

    def test_quoted_values_may_contain_comment_markers_and_slashes(self) -> None:
        deck = make("RESTART\n 'run/CASE--1' 5 / -- comment\n")
        assert deck.get("RESTART") == {"root_name": "run/CASE--1", "report_step": 5}

    def test_slash_helpers_ignore_quoted_slashes(self) -> None:
        assert find_terminator("'a/b' 1 / 2 /") == 8
        assert find_terminator("'a/b' 1") == -1
        assert first_segment("'a/b' 1 / 2 /") == "'a/b' 1 "
        assert first_segment("1 2 3") == "1 2 3"
        assert split_segments("'a/b' 1 / 2 / ") == ["'a/b' 1 ", " 2 ", " "]
        assert split_segments("1 / 2 /") == ["1 ", " 2 ", ""]

    # --- includes ----------------------------------------------------------------------------------

    def test_include_detection_is_case_insensitive_and_spans_chunks(self) -> None:
        assert may_contain_include("x\nInClUdE\n")
        assert not may_contain_include("PORO\n1 2 3 /\n")
        padding = "x" * (INCLUDE_SCAN_CHUNK - 3)
        assert may_contain_include(padding + "include" + "y" * 10)
        assert may_contain_include(padding + "INCLUDE")
        assert not may_contain_include(padding + "includ")

    def test_include_cycle_is_reported_with_the_chain(self, tmp_path: Path) -> None:
        (tmp_path / "a.inc").write_text("INCLUDE\n 'b.inc' /\n")
        (tmp_path / "b.inc").write_text("INCLUDE\n 'a.inc' /\n")
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nINCLUDE\n 'a.inc' /\n")
        with pytest.raises(DeckParseError, match=r"cycle detected.*a\.inc.*b\.inc.*a\.inc"):
            DeckFile(main)

    def test_a_file_that_includes_itself_is_a_cycle(self, tmp_path: Path) -> None:
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nINCLUDE\n 'main.DATA' /\n")
        with pytest.raises(DeckParseError, match="cycle detected"):
            DeckFile(main)

    def test_the_same_file_included_twice_is_not_a_cycle(self, tmp_path: Path) -> None:
        (tmp_path / "poro.inc").write_text("PORO\n 3*0.2 /\n")
        main = tmp_path / "main.DATA"
        main.write_text(
            "METRIC\nSPECGRID\n 3 1 1 1 F /\nINCLUDE\n 'poro.inc' /\nINCLUDE\n 'poro.inc' /\n"
        )
        assert DeckFile(main).get("PORO").tolist() == [0.2, 0.2, 0.2]

    def test_include_path_written_with_backslashes_is_followed(self, tmp_path: Path) -> None:
        (tmp_path / "inc").mkdir()
        (tmp_path / "inc" / "poro.inc").write_text("PORO\n 3*0.2 /\n")
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nSPECGRID\n 3 1 1 1 F /\nINCLUDE\n 'inc\\poro.inc' /\n")
        assert DeckFile(main).get("PORO").tolist() == [0.2, 0.2, 0.2]

    def test_include_path_with_backslashes_that_exists_nowhere_is_still_an_error(
        self, tmp_path: Path
    ) -> None:
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nINCLUDE\n 'inc\\none.inc' /\n")
        with pytest.raises(DeckParseError, match="does not exist"):
            DeckFile(main)

    def test_commented_out_include_is_not_followed(self, tmp_path: Path) -> None:
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\n-- INCLUDE\n-- 'missing.inc' /\n")
        assert DeckFile(main).keywords == ["METRIC"]

    def test_include_in_raw_text_warns_and_is_an_error_when_strict(self) -> None:
        body = "METRIC\nINCLUDE\n 'x.inc' /\n"
        deck, messages = captured(lambda: DeckFile(body))
        assert deck.keywords == ["METRIC"]
        assert any("raw-text input" in message for message in messages)
        with pytest.raises(DeckParseError, match="raw-text input"):
            DeckFile(body, strict=True)

    # --- records without a terminator and unclosed quotes ------------------------------------------

    def test_unterminated_data_in_the_middle_of_a_deck_is_reported(self) -> None:
        deck, messages = captured(lambda: make(UNTERMINATED_MIDDLE))
        assert any(
            "`PORO` has data but no terminating '/'" in m and "`PERMX`" in m for m in messages
        )
        assert deck.get("PERMX").tolist() == [5.0, 5.0, 5.0]

    def test_unterminated_data_at_the_end_of_a_deck_is_reported(self) -> None:
        _, messages = captured(lambda: make("PORO\n 0.1 0.2 0.3\n"))
        assert any("before the end of the deck" in m for m in messages)

    def test_unterminated_data_is_an_error_when_strict(self) -> None:
        with pytest.raises(DeckParseError, match="`PORO` has data but no terminating"):
            make(UNTERMINATED_MIDDLE, strict=True)

    def test_nullary_keywords_and_free_text_are_not_unterminated(self) -> None:
        _, messages = captured(lambda: make("OIL\nWATER\nTITLE\nmy model\n", strict=True))
        assert messages == []

    def test_unclosed_quote_is_reported_and_an_error_when_strict(self) -> None:
        body = "RESTART\n 'CASE 5 /\n"
        _, messages = captured(lambda: make(body))
        assert any("never closed" in m for m in messages)
        with pytest.raises(DeckParseError, match="never closed"):
            make(body, strict=True)

    def test_balanced_quotes_with_apostrophes_in_the_other_quote_style_are_fine(self) -> None:
        _, messages = captured(lambda: make('RESTART\n "it\'s" 5 /\n', strict=True))
        assert messages == []

    # --- unit system and dimensions ----------------------------------------------------------------

    def test_conflicting_unit_system_keywords_are_reported(self) -> None:
        deck, messages = captured(lambda: DeckFile("METRIC\nFIELD\n"))
        assert deck.unit_system == UnitSystem.METRIC
        assert any("more than one unit system" in m for m in messages)
        with pytest.raises(DeckParseError, match="more than one unit system"):
            DeckFile("METRIC\nFIELD\n", strict=True)

    def test_a_single_unit_system_keyword_is_silent(self) -> None:
        deck, messages = captured(lambda: DeckFile("FIELD\n", strict=True))
        assert deck.unit_system == UnitSystem.FIELD
        assert messages == []

    def test_explicit_unit_system_overrides_the_deck_without_complaint(self) -> None:
        deck, messages = captured(
            lambda: DeckFile("METRIC\n", unit_system=UnitSystem.FIELD, strict=True)
        )
        assert deck.unit_system == UnitSystem.FIELD
        assert messages == []

    def test_specgrid_and_dimens_disagreeing_is_reported(self) -> None:
        body = "METRIC\nSPECGRID\n 2 1 1 1 F /\nDIMENS\n 3 3 3 /\n"
        deck, messages = captured(lambda: DeckFile(body))
        assert (deck.dimensions.nx, deck.dimensions.ny, deck.dimensions.nz) == (2, 1, 1)
        assert any("`DIMENS` declares 3x3x3" in m for m in messages)
        with pytest.raises(DeckParseError, match="DIMENS"):
            DeckFile(body, strict=True)

    def test_specgrid_and_dimens_agreeing_is_silent(self) -> None:
        body = "METRIC\nSPECGRID\n 2 1 1 1 F /\nDIMENS\n 2 1 1 /\n"
        _, messages = captured(lambda: DeckFile(body, strict=True))
        assert messages == []

    def test_a_repeated_single_use_keyword_is_reported(self) -> None:
        body = "METRIC\nSPECGRID\n 2 1 1 1 F /\nSPECGRID\n 3 3 3 1 F /\n"
        deck, messages = captured(lambda: DeckFile(body))
        assert deck.dimensions.nx == 2
        assert any("`SPECGRID` appears 2 times" in m for m in messages)
        with pytest.raises(DeckParseError, match="appears 2 times"):
            DeckFile(body, strict=True)

    def test_registering_a_dimension_keyword_later_re_reads_the_grid(self) -> None:
        deck = DeckFile("METRIC\nSPECGRID\n 2 1 1 1 F /\n", keywords=[])
        assert deck.dimensions is None

        deck.add_keywords(keyword_module.SPECGRID, ArrayKeyword("PORO"))
        assert deck.dimensions is not None and deck.dimensions.n_cells == 2

    # --- BOX and operator records ------------------------------------------------------------------

    def test_defaulted_box_bounds_default_to_the_whole_grid(self) -> None:
        body = "BOX\n 1 2 1 1 1* 1 /\nEQUALS\n 'PORO' 0.4 /\n/\n"
        assert make(body, strict=True).get("PORO").tolist() == [0.4, 0.4, 0.0]

    def test_box_items_left_off_the_end_are_defaulted(self) -> None:
        body = "BOX\n 2 3 /\nEQUALS\n 'PORO' 0.4 /\n/\n"
        deck = DeckFile("METRIC\nSPECGRID\n 3 2 1 1 F /\n" + body, strict=True)
        assert deck.get("PORO").tolist() == [0.0, 0.4, 0.4, 0.0, 0.4, 0.4]

    def test_box_outside_the_grid_is_clamped_with_a_warning_or_an_error_when_strict(self) -> None:
        body = "BOX\n 1 9 1 1 1 1 /\nEQUALS\n 'PORO' 0.4 /\n/\n"
        deck, messages = captured(lambda: make(body))
        assert deck.get("PORO").tolist() == [0.4, 0.4, 0.4]
        assert any("fall outside 1-3" in m for m in messages)
        with pytest.raises(DeckParseError, match="fall outside 1-3"):
            make(body, strict=True)

    def test_reversed_box_bounds_are_reported(self) -> None:
        body = "BOX\n 3 1 1 1 1 1 /\nEQUALS\n 'PORO' 0.4 /\n/\n"
        _, messages = captured(lambda: make(body))
        assert any("I1 (3) is above I2 (1)" in m for m in messages)

    def test_unreadable_box_says_what_happens_next_and_is_an_error_when_strict(self) -> None:
        body = "BOX\n 1 x 1 1 1 1 /\nEQUALS\n 'PORO' 0.4 /\n/\n"
        _, messages = captured(lambda: make(body))
        assert any("non-integer box bound 'x'" in m for m in messages)
        assert any("apply to the previous box" in m for m in messages)
        with pytest.raises(DeckParseError, match="non-integer box bound"):
            make(body, strict=True)

    def test_inline_box_with_missing_items_keeps_the_ambient_bounds(self) -> None:
        body = "BOX\n 1 2 1 1 1 1 /\nEQUALS\n 'PORO' 0.4 2 /\n/\n"
        # `I1` is 2, every other bound is the ambient BOX's.
        assert make(body, strict=True).get("PORO").tolist() == [0.0, 0.4, 0.0]

    def test_malformed_operator_record_is_skipped_with_a_warning_or_an_error_when_strict(
        self,
    ) -> None:
        body = "EQUALS\n 'PORO' abc /\n/\n"
        _, messages = captured(lambda: make(body))
        assert any("non-numeric value 'abc'" in m for m in messages)
        with pytest.raises(DeckParseError, match="non-numeric value"):
            make(body, strict=True)

    # --- looking up keywords stays lenient ---------------------------------------------------------

    def test_unknown_unregistered_and_absent_keywords_return_none_without_noise(self) -> None:
        deck, messages = captured(lambda: make("FOOBAR\n 1 /\nEQUALS\n 'PORRO' 0.1 /\n/\n"))
        assert messages == []
        strict_deck, strict_messages = captured(
            lambda: make("OIL\nEQUALS\n 'PORRO' 0.1 /\n/\n", strict=True)
        )
        assert strict_messages == []
        for d in (deck, strict_deck):
            assert d.get("FOOBAR") is None
            assert d.get("PORRO") is None
            assert d.get("NOT_A_KEYWORD") is None
            assert d.get("PORO") is None

    # --- constructors ------------------------------------------------------------------------------

    def test_plain_constructor_accepts_single_line_raw_text(self) -> None:
        assert DeckFile("METRIC").unit_system == UnitSystem.METRIC
        assert DeckFile("field").keywords == ["FIELD"]

    def test_plain_constructor_still_reads_a_path_given_as_str(self, tmp_path: Path) -> None:
        path = tmp_path / "model.DATA"
        path.write_text("FIELD\n")
        assert DeckFile(str(path)).unit_system == UnitSystem.FIELD

    def test_missing_file_named_by_a_path_like_str_is_an_error_not_raw_text(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(DeckParseError, match="No file exists"):
            DeckFile(str(tmp_path / "missing.DATA"))
        with pytest.raises(DeckParseError, match="No file exists"):
            DeckFile("model.DATA")

    def test_from_text_never_treats_text_as_a_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "METRIC").write_text("FIELD\n")  # a file named like the text
        monkeypatch.chdir(tmp_path)
        assert DeckFile.from_text("METRIC").unit_system == UnitSystem.METRIC

    def test_from_text_rejects_non_text(self) -> None:
        with pytest.raises(TypeError):
            DeckFile.from_text(b"METRIC")  # type: ignore[arg-type]

    def test_from_file_and_from_bytes(self, tmp_path: Path) -> None:
        path = tmp_path / "model.DATA"
        path.write_text("FIELD\nSPECGRID\n 2 1 1 1 F /\n")
        assert DeckFile.from_file(path).unit_system == UnitSystem.FIELD
        assert DeckFile.from_file(str(path)).dimensions.n_cells == 2
        assert DeckFile.from_path(path).unit_system == UnitSystem.FIELD
        assert DeckFile.from_bytes(path.read_bytes()).unit_system == UnitSystem.FIELD
        with pytest.raises(DeckParseError, match="Cannot read"):
            DeckFile.from_file(tmp_path / "missing.DATA")

    def test_strict_is_carried_by_the_constructors(self, tmp_path: Path) -> None:
        assert DeckFile.from_text("METRIC\n", strict=True).strict is True
        assert DeckFile.from_text("METRIC\n").strict is False
        with pytest.raises(DeckParseError):
            DeckFile.from_bytes(b"METRIC\nFIELD\n", strict=True)

    # --- caching -----------------------------------------------------------------------------------

    def test_uncached_reads_return_independent_writable_arrays(self) -> None:
        deck = make("PORO\n 0.1 0.2 0.3 /\n")
        first = deck.get("PORO")
        first[0] = 9.0
        assert deck.get("PORO").tolist() == [0.1, 0.2, 0.3]

    def test_cached_arrays_are_read_only_so_they_cannot_be_overwritten(self) -> None:
        deck = make("PORO\n 0.1 0.2 0.3 /\n")
        cached = deck.get("PORO", use_cache=True)
        assert not cached.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            cached[0] = 9.0
        assert deck.get("PORO", use_cache=True) is cached
        modified = cached.copy()
        modified[0] = 9.0
        assert deck.get("PORO", use_cache=True).tolist() == [0.1, 0.2, 0.3]
        assert deck.get("PORO").flags.writeable

    def test_cached_non_array_values_are_copied_on_every_read(self) -> None:
        deck = make("RESTART\n 'CASE' 5 /\n")
        first = deck.get("RESTART", use_cache=True)
        first["root_name"] = "CHANGED"
        assert deck.get("RESTART", use_cache=True)["root_name"] == "CASE"
        assert deck.get("RESTART", use_cache=True) is not deck.get("RESTART", use_cache=True)

    # --- GRDECL loader -----------------------------------------------------------------------------

    def test_load_grdecl_threads_strict_to_the_deck(self) -> None:
        text = (
            "SPECGRID\n 1 1 1 1 F /\n"
            "COORD\n 0 0 0 0 0 1 1 0 0 1 0 1 0 1 0 0 1 1 1 1 0 1 1 1 /\n"
            "ZCORN\n 0 0 0 0 1 1 1 1 /\n"
            "ACTNUM\n 1\n"  # no terminating slash
        )
        with pytest.raises(GridImportError, match="no terminating"):
            load_grdecl(text, unit_system=UnitSystem.METRIC, strict=True)
        with pytest.warns(UserWarning, match="no terminating"):
            grid = load_grdecl(text, unit_system=UnitSystem.METRIC)
        assert grid.dimensions == (1, 1, 1)

    def test_arrays_read_back_unchanged_by_the_lexical_changes(self) -> None:
        deck = make("PORO\n 3*0.25 / -- note\nPERMX\n 100 200 300 /\n")
        assert np.allclose(deck.get("PORO"), 0.25)
        assert deck.get("PERMX").tolist() == [100.0, 200.0, 300.0]


class TestArraysAndSchedule:
    """Array keywords and schedule dates are read correctly."""

    def test_numbers_are_read_in_bulk_across_any_whitespace(self) -> None:
        assert parse_floats(" 1  2.5 \n 3e2\r\n-4\t.5 ", "X").tolist() == [
            1.0,
            2.5,
            300.0,
            -4.0,
            0.5,
        ]

    def test_blank_text_has_no_numbers(self) -> None:
        # `numpy.fromstring` reads blank text as [-1.0]; that must never leak through.
        assert parse_floats("", "X").size == 0
        assert parse_floats("  \n\t ", "X").size == 0
        assert runs_of("  \n ") == []

    def test_non_numbers_are_named_in_the_error(self) -> None:
        with pytest.raises(DeckParseError, match="`X` contains a non-numeric value 'abc'"):
            parse_floats("1 2 abc 4", "`X`")
        with pytest.raises(DeckParseError, match="'1,2'"):
            parse_floats("1,2", "X")

    def test_repeat_groups_stay_single_runs(self) -> None:
        assert runs_of("1 2 3*7 4") == [(2, [1.0, 2.0]), (3, 7.0), (1, [4.0])]
        assert runs_of("1000000*0.25") == [(1000000, 0.25)]
        assert runs_of("10*1e-3 5 5") == [(10, 0.001), (2, [5.0, 5.0])]
        assert runs_of("  4*2\n 3 ") == [(4, 2.0), (1, [3.0])]

    def test_bare_repeat_groups_are_defaulted_entries(self) -> None:
        assert runs_of("0.1 2* 0.2") == [(1, [0.1]), (2, None), (1, [0.2])]
        assert runs_of("5*") == [(5, None)]

    def test_empty_repeat_groups_are_left_out(self) -> None:
        assert runs_of("0*5 1 2") == [(2, [1.0, 2.0])]

    @pytest.mark.parametrize(
        "text", ["x*3", "*5", "1 *5", "1.5*2", "a" * 40 + "*3", "2*3*4", "2*x"]
    )
    def test_malformed_repeat_groups_are_rejected(self, text: str) -> None:
        with pytest.raises(DeckParseError):
            parse_numeric_runs(text, name="X")

    # --- array data blocks -------------------------------------------------------------------------

    def test_arrays_mixing_values_and_repeat_groups(self) -> None:
        deck = make_arrays_and_schedule_correctness("PORO\n 0.1 2*0.2 0.3 2*0.4 /\n", grid="3 2 1")
        assert deck.get("PORO").tolist() == [0.1, 0.2, 0.2, 0.3, 0.4, 0.4]

    def test_wrong_value_count_message_names_the_expected_counts(self) -> None:
        with pytest.raises(DeckParseError, match=r"PORO expected 1 or 3 value\(s\); got 2"):
            make_arrays_and_schedule_correctness("PORO\n 1 2 /\n").get("PORO")

    def test_non_numeric_array_value_is_an_error(self) -> None:
        with pytest.raises(DeckParseError, match="non-numeric value 'x'"):
            make_arrays_and_schedule_correctness("PORO\n 1 x 3 /\n").get("PORO")

    def test_defaulted_entries_are_dropped_with_a_warning_or_an_error_when_strict(self) -> None:
        # Exactly as before: the defaulted entry is dropped (and everything after it moves).
        values, messages = captured_arrays_and_schedule_correctness(
            lambda: make_arrays_and_schedule_correctness("PORO\n 0.1 0.2 0.3 1* /\n").get("PORO")
        )
        assert values.tolist() == [0.1, 0.2, 0.3]
        assert any("bare 'N*'" in m and "1 token(s) dropped" in m for m in messages)
        with pytest.raises(DeckParseError, match="bare 'N\\*'"):
            make_arrays_and_schedule_correctness("PORO\n 0.1 0.2 0.3 1* /\n", strict=True).get(
                "PORO"
            )

    def test_single_value_fills_the_grid_silently_unless_strict(self) -> None:
        values, messages = captured_arrays_and_schedule_correctness(
            lambda: make_arrays_and_schedule_correctness("PORO\n 0.25 /\n").get("PORO")
        )
        assert values.tolist() == [0.25] * 3
        assert messages == []
        with pytest.raises(DeckParseError, match="single value but the grid has 3 cells"):
            make_arrays_and_schedule_correctness("PORO\n 0.25 /\n", strict=True).get("PORO")

    def test_single_value_in_a_one_cell_grid_is_a_full_array(self) -> None:
        values, messages = captured_arrays_and_schedule_correctness(
            lambda: make_arrays_and_schedule_correctness(
                "PORO\n 0.25 /\n", grid="1 1 1", strict=True
            ).get("PORO")
        )
        assert values.tolist() == [0.25]
        assert messages == []

    def test_repeat_group_covering_the_grid_is_not_a_single_value(self) -> None:
        assert (
            make_arrays_and_schedule_correctness("PORO\n 3*0.25 /\n", strict=True)
            .get("PORO")
            .tolist()
            == [0.25] * 3
        )

    def test_empty_array_record_is_skipped_with_a_warning_or_an_error_when_strict(self) -> None:
        values, messages = captured_arrays_and_schedule_correctness(
            lambda: make_arrays_and_schedule_correctness("PORO\n /\n").get("PORO")
        )
        assert values.tolist() == [0.0] * 3
        assert any("zero tokens" in m for m in messages)
        with pytest.raises(DeckParseError, match="zero tokens"):
            make_arrays_and_schedule_correctness("PORO\n /\n", strict=True).get("PORO")

    def test_short_form_array_still_tiles_over_the_layers(self) -> None:
        deck = make_arrays_and_schedule_correctness("TOPS\n 100 200 /\n", grid="2 1 2")
        assert deck.get("TOPS").tolist() == [100.0, 200.0, 100.0, 200.0]
        full = make_arrays_and_schedule_correctness("TOPS\n 1 2 3 4 /\n", grid="2 1 2")
        assert full.get("TOPS").tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_short_form_in_a_single_column_grid_is_not_a_strict_error(self) -> None:
        deck = make_arrays_and_schedule_correctness("TOPS\n 100 /\n", grid="1 1 3", strict=True)
        assert deck.get("TOPS").tolist() == [100.0] * 3

    # --- COORD and ZCORN ---------------------------------------------------------------------------

    def test_coord_and_zcorn_accept_repeat_groups(self) -> None:
        deck = make_arrays_and_schedule_correctness(
            f"COORD\n {COORD_1x1} /\nZCORN\n 4*0 4*1 /\n", grid="1 1 1"
        )
        assert deck.get("COORD").shape == (2, 2, 6)
        assert deck.get("ZCORN").tolist() == [[[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]]

    def test_coord_and_zcorn_count_mismatch_is_reported(self) -> None:
        with pytest.raises(
            DeckParseError, match="`ZCORN` expected 8 values for a 1x1x1 grid; got 7"
        ):
            make_arrays_and_schedule_correctness("ZCORN\n 7*1 /\n", grid="1 1 1").get("ZCORN")
        with pytest.raises(
            DeckParseError, match="`COORD` expected 24 values for a 1x1 grid; got 2"
        ):
            make_arrays_and_schedule_correctness("COORD\n 1 2 /\n", grid="1 1 1").get("COORD")

    def test_coord_rejects_defaulted_and_non_numeric_values(self) -> None:
        with pytest.raises(DeckParseError, match="defaulted"):
            make_arrays_and_schedule_correctness("ZCORN\n 7*1 1* /\n", grid="1 1 1").get("ZCORN")
        with pytest.raises(DeckParseError, match="non-numeric value 'q'"):
            make_arrays_and_schedule_correctness("ZCORN\n 7*1 q /\n", grid="1 1 1").get("ZCORN")

    def test_returned_coord_array_is_writable(self) -> None:
        zcorn = make_arrays_and_schedule_correctness("ZCORN\n 8*1 /\n", grid="1 1 1").get("ZCORN")
        zcorn[0, 0, 0] = 5.0
        assert zcorn[0, 0, 0] == pytest.approx(5.0)

    # --- COPY --------------------------------------------------------------------------------------

    def test_copy_reads_the_source_as_of_the_copy_not_as_it_ends_up(self) -> None:
        deck = make_arrays_and_schedule_correctness(
            "PORO\n 0.1 0.2 0.3 /\nCOPY\n 'PORO' 'PERMX' /\n/\nEQUALS\n 'PORO' 9 /\n/\n",
        )
        assert deck.get("PERMX").tolist() == [0.1, 0.2, 0.3]
        assert deck.get("PORO").tolist() == [9.0, 9.0, 9.0]

    def test_copy_from_a_partly_set_source_uses_the_sources_own_default(self) -> None:
        # NTG starts at 1.0, not 0.0, so the cells the BOX never touched copy as 1.0.
        deck = make_arrays_and_schedule_correctness(
            "BOX\n 1 1 1 1 1 1 /\nEQUALS\n 'NTG' 0.5 /\n/\nENDBOX\nCOPY\n 'NTG' 'PORO' /\n/\n",
        )
        assert deck.get("PORO").tolist() == [0.5, 1.0, 1.0]
        multiplier = make_arrays_and_schedule_correctness(
            "BOX\n 1 1 1 1 1 1 /\nEQUALS\n 'MULTX' 0.5 /\n/\nENDBOX\nCOPY\n 'MULTX' 'PORO' /\n/\n"
        )
        assert multiplier.get("PORO").tolist() == [0.5, 1.0, 1.0]

    def test_copy_from_a_short_form_source(self) -> None:
        deck = make_arrays_and_schedule_correctness(
            "TOPS\n 100 200 /\nCOPY\n 'TOPS' 'PERMX' /\n/\n", grid="2 1 2"
        )
        assert deck.get("PERMX").tolist() == [100.0, 200.0, 100.0, 200.0]

    def test_a_source_registered_after_construction_is_read_with_its_own_default(self) -> None:
        from bores.deck.keywords.base import ArrayKeyword

        deck = make_arrays_and_schedule_correctness(
            "BOX\n 1 1 1 1 1 1 /\nEQUALS\n 'MYSRC' 0.5 /\n/\nENDBOX\nCOPY\n 'MYSRC' 'PORO' /\n/\n"
        )
        deck.add_keywords(ArrayKeyword("MYSRC", default_value=7.0))
        assert deck.get("PORO").tolist() == [0.5, 7.0, 7.0]

    def test_chains_and_fan_out_of_copies(self) -> None:
        body = (
            "PORO\n 0.1 0.2 0.3 /\n"
            "COPY\n 'PORO' 'PERMX' /\n 'PORO' 'PERMY' /\n/\n"
            "ADD\n 'PERMX' 1 /\n/\n"
            "COPY\n 'PERMX' 'PERMZ' /\n 'PERMY' 'NTG' /\n/\n"
            "MULTIPLY\n 'PORO' 10 /\n/\n"
            "COPY\n 'PORO' 'DZ' /\n 'PERMZ' 'DX' /\n/\n"
        )
        deck = make_arrays_and_schedule_correctness(body)
        assert np.allclose(deck.get("PERMX"), [1.1, 1.2, 1.3])
        assert np.allclose(deck.get("PERMY"), [0.1, 0.2, 0.3])
        assert np.allclose(deck.get("PERMZ"), [1.1, 1.2, 1.3])
        assert np.allclose(deck.get("NTG"), [0.1, 0.2, 0.3])
        assert np.allclose(deck.get("DZ"), [1.0, 2.0, 3.0])
        assert np.allclose(deck.get("DX"), [1.1, 1.2, 1.3])
        assert np.allclose(deck.get("PORO"), [1.0, 2.0, 3.0])

    def test_copy_results_are_writable_and_independent(self) -> None:
        deck = make_arrays_and_schedule_correctness(
            "PORO\n 0.1 0.2 0.3 /\nCOPY\n 'PORO' 'PERMX' /\n 'PORO' 'PERMY' /\n/\n"
        )
        permx = deck.get("PERMX")
        permx[:] = -1.0
        assert deck.get("PERMY").tolist() == [0.1, 0.2, 0.3]
        assert deck.get("PORO").tolist() == [0.1, 0.2, 0.3]

    def test_copy_with_no_source_data_still_warns(self) -> None:
        _, messages = captured_arrays_and_schedule_correctness(
            lambda: make_arrays_and_schedule_correctness("COPY\n 'PORO' 'PERMX' /\n/\n").get(
                "PERMX"
            )
        )
        assert any("has no data" in m for m in messages)

    # --- operators against an independent per-cell reference ---------------------------------------

    @pytest.mark.parametrize("seed", range(40))
    def test_operators_match_a_per_cell_reference(self, seed: int) -> None:
        rng = random.Random(seed)
        nx, ny, nz = rng.randint(1, 5), rng.randint(1, 4), rng.randint(1, 3)
        ops = []
        lines = [f"PORO\n {nx * ny * nz}*0.5 /"]
        for _ in range(rng.randint(1, 8)):
            op = rng.choice(["EQUALS", "ADD", "MULTIPLY", "MAXVALUE", "MINVALUE"])
            value = round(rng.uniform(0.1, 3.0), 3)
            i1 = rng.randint(1, nx)
            j1 = rng.randint(1, ny)
            k1 = rng.randint(1, nz)
            box = (i1, rng.randint(i1, nx), j1, rng.randint(j1, ny), k1, rng.randint(k1, nz))
            ops.append((op, value, box))
            lines.append(f"{op}\n 'PORO' {value} {' '.join(map(str, box))} /\n/")
        deck = make_arrays_and_schedule_correctness(
            "\n".join(lines) + "\n", grid=f"{nx} {ny} {nz}", strict=True
        )
        assert np.allclose(deck.get("PORO"), reference(nx, ny, nz, 0.5, ops))

    def test_full_grid_operators_and_boxed_copy(self) -> None:
        deck = make_arrays_and_schedule_correctness(
            "PORO\n 0.1 0.2 0.3 /\nBOX\n 2 3 1 1 1 1 /\nCOPY\n 'PORO' 'PERMX' /\n/\nENDBOX\n"
            "ADD\n 'PORO' 1 /\n/\nMULTIPLY\n 'PORO' 2 /\n/\nMAXVALUE\n 'PORO' 2.5 /\n/\n"
            "MINVALUE\n 'PORO' 3 /\n/\n",
        )
        assert deck.get("PERMX").tolist() == [0.0, 0.2, 0.3]
        assert np.allclose(deck.get("PORO"), [2.5, 2.5, 2.6])

    # --- schedule ----------------------------------------------------------------------------------

    def test_a_default_or_non_numeric_tstep_entry_is_always_an_error(self) -> None:
        with pytest.raises(DeckParseError, match=r"'1\*'.*defaulted"):
            clock("TSTEP\n 10 1* /\n")
        with pytest.raises(DeckParseError, match="non-numeric time-step value 'abc'"):
            clock("TSTEP\n 10 abc /\n")

    def test_a_negative_tstep_is_reported(self) -> None:
        times, messages = captured_arrays_and_schedule_correctness(
            lambda: clock("TSTEP\n 10 -2 /\n")
        )
        assert times == [0.0, 8.0, 10.0]
        assert any("moves the clock backwards" in m for m in messages)
        with pytest.raises(DeckParseError, match="backwards"):
            clock("TSTEP\n 10 -2 /\n", strict=True)

    def test_an_unreadable_start_is_reported_and_the_first_dates_becomes_time_zero(self) -> None:
        body = "START\n 1 FOO 2020 /\nDATES\n 1 FEB 2020 /\n/\n"
        times, messages = captured_arrays_and_schedule_correctness(lambda: clock(body))
        assert times == [0.0]
        assert any("`START` cannot be read" in m for m in messages)
        with pytest.raises(DeckParseError, match="`START` cannot be read"):
            clock(body, strict=True)

    def test_a_start_with_too_few_items_is_reported(self) -> None:
        _, messages = captured_arrays_and_schedule_correctness(lambda: clock("START\n 1 JAN /\n"))
        assert any("`START` cannot be read" in m for m in messages)

    def test_an_unreadable_dates_entry_is_skipped_with_a_warning_or_an_error_when_strict(
        self,
    ) -> None:
        body = "START\n 1 JAN 2020 /\nDATES\n 1 FOO 2020 /\n 1 FEB 2020 /\n/\n"
        times, messages = captured_arrays_and_schedule_correctness(lambda: clock(body))
        assert times == [0.0, 31.0]
        assert any("`DATES` entry" in m and "It is skipped" in m for m in messages)
        with pytest.raises(DeckParseError, match="`DATES` entry"):
            clock(body, strict=True)

    def test_dates_that_go_back_in_time_are_reported(self) -> None:
        body = "START\n 1 JAN 2020 /\nDATES\n 1 FEB 2020 /\n 15 JAN 2020 /\n/\n"
        _, messages = captured_arrays_and_schedule_correctness(lambda: clock(body))
        assert any("earlier than the deck's clock" in m for m in messages)
        with pytest.raises(DeckParseError, match="earlier"):
            clock(body, strict=True)

    def test_a_well_formed_schedule_is_silent_even_when_strict(self) -> None:
        times, messages = captured_arrays_and_schedule_correctness(
            lambda: clock(
                "START\n 1 JAN 2020 /\nTSTEP\n 5*30 /\nDATES\n 1 JUL 2020 /\n/\n", strict=True
            )
        )
        assert times == [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 182.0]
        assert messages == []


class TestBoxView:
    """A box is a writable view of the flat array, so a write through it reaches the array."""

    DIMS = GridDimensions(nx=3, ny=2, nz=2)

    def test_a_write_through_the_view_changes_the_array(self) -> None:
        array = np.zeros(self.DIMS.n_cells)
        get_box_view(array, (1, 2, 0, 0, 1, 1), self.DIMS)[...] = 7.0
        expected = np.zeros(self.DIMS.n_cells)
        for i in (1, 2):
            expected[i + 3 * (0 + 2 * 1)] = 7.0
        np.testing.assert_array_equal(array, expected)

    def test_an_array_that_would_be_copied_is_rejected_instead_of_losing_writes(self) -> None:
        strided = np.zeros(2 * self.DIMS.n_cells)[::2]
        with pytest.raises(ValueError, match="contiguous"):
            get_box_view(strided, (0, 2, 0, 1, 0, 1), self.DIMS)  # type: ignore[arg-type]


class TestTokenize:
    """Repeat groups expand to tokens, up to a limit."""

    def test_a_repeat_group_expands_to_its_value(self) -> None:
        assert tokenize("3*1.5 2 'A B'") == ["1.5", "1.5", "1.5", "2", "A B"]

    def test_a_comma_separates_values_but_not_inside_a_quoted_name(self) -> None:
        assert tokenize("0.1, 0.2,0.3 'A, B'") == ["0.1", "0.2", "0.3", "A, B"]

    def test_a_bare_count_expands_to_defaults(self) -> None:
        assert tokenize("2*") == ["1*", "1*"]

    def test_adjacent_quoted_strings_are_each_restored(self) -> None:
        assert tokenize("'A''B' 'C' \"D E\"") == ["AB", "C", "D E"]

    def test_a_repeat_group_that_is_not_expanded_costs_nothing(self) -> None:
        assert tokenize("1000000000*1", expand_repeats=False) == ["1000000000*1"]

    def test_a_record_may_expand_to_exactly_the_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(core, "MAXIMUM_RECORD_TOKENS", 10)
        assert len(tokenize("4*1 6*2")) == 10

    @pytest.mark.parametrize(
        "text",
        [
            "11*1",
            "5*1 6*2",
            "5*1 5*1 1*1",
            "1000000000*1",
            "9" * 100 + "*1",
            "9" * 6000 + "*1",
        ],
    )
    def test_a_record_that_expands_past_the_limit_is_refused(
        self, text: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(core, "MAXIMUM_RECORD_TOKENS", 10)
        with pytest.raises(DeckParseError, match="MAXIMUM_RECORD_TOKENS"):
            tokenize(text)

    def test_a_schedule_record_with_a_huge_repeat_is_refused_while_the_deck_is_read(self) -> None:
        with pytest.raises(DeckParseError, match="MAXIMUM_RECORD_TOKENS"):
            DeckFile.from_text("METRIC\nTSTEP\n 1000000000*1 /\n")


class TestNulCharacters:
    """A NUL character marks a quoted string while tokenizing, so decks may not hold one."""

    @pytest.mark.parametrize("how", ["text", "bytes", "file"])
    def test_a_deck_with_a_nul_is_refused(self, how: str, tmp_path: Path) -> None:
        text = "METRIC\nSPECGRID\n 2 1 1 1 F /\nTITLE\n 'A\x000\x00' /\n"
        with pytest.raises(DeckParseError, match="NUL"):
            if how == "text":
                DeckFile.from_text(text)
            elif how == "bytes":
                DeckFile.from_bytes(text.encode("ascii"))
            else:
                path = tmp_path / "deck.DATA"
                path.write_bytes(text.encode("ascii"))
                DeckFile.from_file(path)


class TestDeckScan:
    """A deck holds a limited number of keyword lines."""

    def test_a_deck_at_the_limit_is_scanned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(core, "MAXIMUM_DECK_RECORDS", 3)
        assert len(scan("A\nB\nC\n").records) == 3

    def test_a_deck_over_the_limit_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(core, "MAXIMUM_DECK_RECORDS", 3)
        with pytest.raises(DeckParseError, match="MAXIMUM_DECK_RECORDS"):
            scan("A\nB\nC\nD\n")


class TestCopyChain:
    """`COPY` records that copy from one another are followed only so far."""

    @staticmethod
    def chain(links: int) -> DeckFile:
        body = "PORO\n 0.1 0.2 0.3 /\n"
        names = ("PORO", "PERMX")
        for link in range(links):
            body += f"COPY\n '{names[link % 2]}' '{names[(link + 1) % 2]}' /\n/\n"
        return make_arrays_and_schedule_correctness(body)

    def test_a_long_chain_gives_the_value_of_a_direct_assignment(self) -> None:
        deck = self.chain(100)
        assert deck.get("PERMX").tolist() == [0.1, 0.2, 0.3]
        assert deck.get("PORO").tolist() == [0.1, 0.2, 0.3]

    def test_a_chain_that_keeps_more_bytes_than_the_limit_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(keywords_base, "MAXIMUM_COPY_BYTES", 5 * 3 * 8)
        deck = self.chain(40)
        with pytest.raises(DeckParseError, match="MAXIMUM_COPY_BYTES"):
            deck.get("PERMX")

    def test_a_chain_followed_deeper_than_the_limit_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(keywords_base, "MAXIMUM_COPY_DEPTH", 1)
        deck = self.chain(6)
        with pytest.raises(DeckParseError, match="MAXIMUM_COPY_DEPTH"):
            deck.get("PERMX")

    def test_the_timelines_are_built_once_however_long_the_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[str] = []
        original = ArrayKeyword._timeline

        def counting(self: ArrayKeyword, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            built.append(self.name)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(ArrayKeyword, "_timeline", counting)
        deck = self.chain(200)
        deck.get("PERMX")
        deck.get("PORO")

        assert built.count("PORO") <= 2 and built.count("PERMX") <= 2

    def test_the_records_replayed_for_sources_grow_with_the_chain_not_its_square(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made: list[keywords_base.CopyWork] = []
        original = keywords_base.CopyWork

        def recording(*args: typing.Any, **kwargs: typing.Any) -> keywords_base.CopyWork:
            work = original(*args, **kwargs)
            made.append(work)
            return work

        monkeypatch.setattr(keywords_base, "CopyWork", recording)
        replayed = []
        for links in (50, 100, 200):
            made.clear()
            self.chain(links).get("PERMX")
            replayed.append(sum(work.operations for work in made))

        assert replayed[1] <= 2 * replayed[0] + 4
        assert replayed[2] <= 2 * replayed[1] + 4

    def test_more_records_replayed_than_the_limit_are_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(core, "MAXIMUM_COPY_OPERATIONS", 20)
        deck = self.chain(100)
        with pytest.raises(DeckParseError, match="maximum_copy_operations"):
            deck.get("PERMX")

    def test_the_limit_a_deck_file_is_given_is_the_one_that_applies(self) -> None:
        body = "PORO\n 0.1 0.2 0.3 /\n"
        for link in range(100):
            names = ("PORO", "PERMX")
            body += f"COPY\n '{names[link % 2]}' '{names[(link + 1) % 2]}' /\n/\n"
        deck = DeckFile.from_text(
            f"RUNSPEC\nFIELD\nSPECGRID\n 3 1 1 1 F /\nGRID\n{body}", maximum_copy_operations=20
        )
        with pytest.raises(DeckParseError, match="maximum_copy_operations"):
            deck.get("PERMX")

    def test_no_limit_is_set_by_default(self) -> None:
        assert core.MAXIMUM_COPY_OPERATIONS is None
        assert self.chain(200).get("PERMX").tolist() == [0.1, 0.2, 0.3]


class TestResolveIncludes:
    """`INCLUDE` directives are found in linear time, and names are checked as written."""

    def test_a_long_run_of_include_words_without_a_slash_returns_quickly(self) -> None:
        text = "METRIC\n" + "INCLUDE-" * 125_000 + "\n"
        start = time.perf_counter()
        DeckFile.from_text(text)
        assert time.perf_counter() - start < 5.0

    @pytest.mark.parametrize(
        "name", ["\\\\host\\share\\x.inc", "C:\\data\\x.inc", "//host/share/x.inc"]
    )
    def test_a_network_or_drive_name_is_refused_before_it_is_resolved(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = core.canonical_path

        def refusing(path: Path) -> Path:
            assert "host" not in str(path) and "data" not in str(path)
            return original(path)

        monkeypatch.setattr(core, "canonical_path", refusing)
        main = tmp_path / "main.DATA"
        main.write_text(f"METRIC\nINCLUDE\n '{name}' /\n")
        with pytest.raises(DeckParseError, match="include_root"):
            DeckFile(main, include_root=tmp_path)

    def test_a_name_the_system_refuses_is_a_missing_file(self, tmp_path: Path) -> None:
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nINCLUDE\n '" + "a" * 300 + ".inc' /\n")
        with pytest.raises(DeckParseError, match="does not exist") as error:
            DeckFile(main)
        assert str(tmp_path) not in str(error.value)

    def test_the_file_that_was_checked_is_the_file_that_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "poro.inc").write_text("PORO\n 3*0.2 /\n")
        read: list[Path] = []
        original = core.read_deck_file

        def recording(path: Path, *, encoding: str) -> str:
            read.append(path)
            return original(path, encoding=encoding)

        monkeypatch.setattr(core, "read_deck_file", recording)
        main = tmp_path / "main.DATA"
        main.write_text("METRIC\nSPECGRID\n 3 1 1 1 F /\nINCLUDE\n 'poro.inc' /\n")
        DeckFile(main)
        assert read[-1] == (tmp_path / "poro.inc").resolve()


class TestNonFiniteNumbers:
    """A deck number is finite, so a check such as `value < 0` cannot be passed by a NaN."""

    @pytest.mark.parametrize(
        "text", ["nan", "NaN", "inf", "-inf", "1e999", "1 2 nan 4", "-1e999 2"]
    )
    def test_parse_floats_refuses_nan_and_infinity(self, text: str) -> None:
        with pytest.raises(DeckParseError, match="finite"):
            parse_floats(text, "X")

    @pytest.mark.parametrize("text", ["nan 1", "3*nan", "2*inf", "1 2*1e999 3", "inf"])
    def test_parse_numeric_runs_refuses_nan_and_infinity(self, text: str) -> None:
        with pytest.raises(DeckParseError, match="finite"):
            parse_numeric_runs(text, name="X")

    def test_finite_numbers_are_read_as_before(self) -> None:
        assert parse_floats("1 -2.5 3e2", "X").tolist() == [1.0, -2.5, 300.0]
        assert runs_of("2*1.5 7") == [(2, 1.5), (1, [7.0])]

    @pytest.mark.parametrize("step", ["nan", "inf", "-inf"])
    def test_a_tstep_that_is_not_finite_is_refused(self, step: str) -> None:
        with pytest.raises(DeckParseError, match="not finite"):
            DeckFile.from_text(f"METRIC\nTSTEP\n {step} /\n")


class TestIntegerArrays:
    """Integer arrays hold whole numbers in range, and region numbers are not negative."""

    @pytest.mark.parametrize("keyword", ["SATNUM", "ACTNUM", "PVTNUM", "IMBNUM"])
    @pytest.mark.parametrize("value", ["1.9", "0.5", "1e300", "3e9", "-3e9"])
    def test_a_fraction_or_a_number_out_of_range_is_refused(
        self, keyword: str, value: str
    ) -> None:
        deck = make_arrays_and_schedule_correctness(f"{keyword}\n 1 {value} 1 /\n")
        with pytest.raises(DeckParseError, match="whole numbers"):
            deck.get(keyword)

    @pytest.mark.parametrize("keyword", ["SATNUM", "PVTNUM", "EQLNUM", "FIPNUM", "ACTNUM"])
    def test_a_negative_number_is_refused(self, keyword: str) -> None:
        deck = make_arrays_and_schedule_correctness(f"{keyword}\n 1 -1 1 /\n")
        with pytest.raises(DeckParseError, match="from 0"):
            deck.get(keyword)

    def test_nan_cannot_be_written_into_an_array(self) -> None:
        with pytest.raises(DeckParseError, match="finite"):
            make_arrays_and_schedule_correctness("SATNUM\n 1 nan 1 /\n").get("SATNUM")

    def test_whole_numbers_are_read_as_integers(self) -> None:
        deck = make_arrays_and_schedule_correctness("SATNUM\n 1 2 3 /\nACTNUM\n 1 0 1 /\n")
        assert deck.get("SATNUM").tolist() == [1, 2, 3]
        assert deck.get("ACTNUM").tolist() == [1, 0, 1]
        assert deck.get("SATNUM").dtype == np.int32

    def test_numbers_written_as_floats_that_are_whole_are_accepted(self) -> None:
        deck = make_arrays_and_schedule_correctness("SATNUM\n 1.0 2e0 3 /\n")
        assert deck.get("SATNUM").tolist() == [1, 2, 3]


class TestRegionOperators:
    """`EQUALREG`, `ADDREG`, `MULTIREG` and `COPYREG` act on the cells of one region."""

    GRID = "4 1 1"
    REGIONS = "FLUXNUM\n 1 2 2 1 /\nMULTNUM\n 2 2 1 1 /\nPORO\n 0.1 0.2 0.3 0.4 /\n"

    def read(self, body: str, name: str = "PORO") -> list[Number]:
        deck = make_arrays_and_schedule_correctness(self.REGIONS + body, grid=self.GRID)
        return np.round(deck.get(name), 6).tolist()

    def test_a_record_without_a_region_set_takes_the_flux_regions(self) -> None:
        assert self.read("EQUALREG\n PORO 0.5 2 /\n/\n") == [0.1, 0.5, 0.5, 0.4]

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ("EQUALREG\n PORO 0.5 1 M /\n/\n", [0.1, 0.2, 0.5, 0.5]),
            ("ADDREG\n PORO 1 1 F /\n/\n", [1.1, 0.2, 0.3, 1.4]),
            ("MULTIREG\n PORO 10 2 'M' /\n/\n", [1.0, 2.0, 0.3, 0.4]),
        ],
    )
    def test_the_operator_changes_only_the_cells_of_its_region(
        self, record: str, expected: list[Number]
    ) -> None:
        assert self.read(record) == expected

    def test_a_copy_of_a_region_leaves_the_other_cells_of_the_target_alone(self) -> None:
        values = self.read("PERMX\n 5 6 7 8 /\nCOPYREG\n PERMX PORO 2 /\n/\n", name="PORO")
        assert values == [0.1, 6.0, 7.0, 0.4]

    def test_the_region_numbers_are_those_at_the_place_of_the_record(self) -> None:
        body = "EQUALREG\n PORO 0.9 1 /\n/\nFLUXNUM\n 2 2 2 2 /\nEQUALREG\n PORO 0.8 1 /\n/\n"
        assert self.read(body) == [0.9, 0.2, 0.3, 0.9]


class TestExpressionOperators:
    """`OPERATE` and `OPERATER` set an array from a function of another."""

    GRID = "4 1 1"
    PRELUDE = "PORO\n 0.1 0.2 0.3 0.4 /\nPERMX\n 1 2 3 4 /\nOPERNUM\n 1 1 2 2 /\n"

    def read(self, body: str, name: str = "PORO") -> list[Number]:
        deck = make_arrays_and_schedule_correctness(self.PRELUDE + body, grid=self.GRID)
        return np.round(deck.get(name), 6).tolist()

    @pytest.mark.parametrize(
        ("function", "parameters", "expected"),
        [
            ("MULTA", "2 1", [3.0, 5.0, 7.0, 9.0]),
            ("MAXLIM", "2.5", [1.0, 2.0, 2.5, 2.5]),
            ("MINLIM", "2.5", [2.5, 2.5, 3.0, 4.0]),
            ("MULTP", "3 2", [3.0, 12.0, 27.0, 48.0]),
            ("POLY", "3 2", [3.1, 12.2, 27.3, 48.4]),
            ("SLOG", "1 1", [100.0, 1000.0, 10000.0, 100000.0]),
            ("INV", "", [1.0, 0.5, 1 / 3, 0.25]),
        ],
    )
    def test_a_function_gives_the_values_the_deck_defines(
        self, function: str, parameters: str, expected: list[Number]
    ) -> None:
        record = f"OPERATE\n PORO 6* {function} PERMX {parameters} /\n/\n"
        assert self.read(record) == pytest.approx(expected, abs=1e-5)

    def test_a_record_that_names_no_box_takes_the_box_of_the_record_before_it(self) -> None:
        body = "OPERATE\n PORO 1 2 1 1 1 1 ADDX PERMX 10 /\n PORO 6* MULTX PERMX 100 /\n/\n"
        assert self.read(body) == [100.0, 200.0, 0.3, 0.4]

    def test_a_function_over_a_region_leaves_the_other_cells_alone(self) -> None:
        record = "OPERATER\n PORO 2 MULTA PERMX 10 0 /\n/\n"
        assert self.read(record) == [0.1, 0.2, 30.0, 40.0]

    def test_a_function_the_deck_does_not_define_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="TANH"):
            make_arrays_and_schedule_correctness(
                self.PRELUDE + "OPERATE\n PORO 6* TANH PERMX /\n/\n", grid=self.GRID, strict=True
            ).get("PORO")
