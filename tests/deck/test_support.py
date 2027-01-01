"""`check_keyword_support`: what a deck holds, by how well its keywords are supported."""

import warnings

import pytest

from bores.deck.file import DEFAULT_KEYWORDS, DeckFile
from bores.deck.support import (
    ITEM_RULES,
    KEYWORD_SUPPORT,
    KeywordSupport,
    KeywordSupportWarning,
    UnsupportedKeywordError,
    check_keyword_support,
    describe_keyword_support,
)
from bores.errors import ValidationError
from tests.factories import (
    CO2STORE_GAS_WATER_DECK,
    GAS_WATER_VAPWAT_DECK,
    OIL_GAS_WATER_VAPWAT_DECK,
    SPE1_DECK,
    SPE3_DECK,
)

pytestmark = pytest.mark.filterwarnings("ignore::bores.deck.support.KeywordSupportWarning")

ONE_OF_EACH = """RUNSPEC
METRIC
OIL
NSTACK
 10 /
OLDTRAN
SATOPTS
 HYSTER DIRECT /
FOOBAR
GRID
THPRESFT
 1 2 3 /
COORD
 6*0 /
ZCORN
 8*0 /
SUMMARY
FOPR
FZZPR
SCHEDULE
TSTEP
 1 /
"""


def names(findings: tuple) -> list[str]:
    return [finding.keyword for finding in findings]


class TestKeywordSupportReport:
    def test_each_keyword_is_in_the_class_its_status_gives(self) -> None:
        report = check_keyword_support(DeckFile(ONE_OF_EACH), strictness="low")
        assert names(report.critical) == ["OLDTRAN", "SATOPTS", "THPRESFT"]
        assert names(report.unknown) == ["FOOBAR"]
        assert report.partial == ()

    def test_a_summary_vector_that_is_not_recorded_is_harmless_and_not_unknown(self) -> None:
        report = check_keyword_support(DeckFile(ONE_OF_EACH), strictness="low")
        assert names(report.harmless) == ["NSTACK", "FZZPR"]

    def test_a_finding_carries_where_it_is_and_what_is_lost(self) -> None:
        report = check_keyword_support(DeckFile(ONE_OF_EACH), strictness="low")
        finding = report.critical[0]
        assert (finding.section, finding.line) == ("RUNSPEC", 6)
        assert finding.note == KEYWORD_SUPPORT["OLDTRAN"].note
        assert finding.file == ""

    def test_the_description_counts_and_gives_one_line_for_each_finding(self) -> None:
        text = check_keyword_support(DeckFile(ONE_OF_EACH), strictness="low").describe()
        assert text.splitlines()[0] == "3 critical, 0 partial, 1 unknown, 2 harmless."
        assert "  OLDTRAN (RUNSPEC line 6):" in text

    def test_every_keyword_the_deck_index_parses_has_a_status(self) -> None:
        assert {keyword.name for keyword in DEFAULT_KEYWORDS} <= set(KEYWORD_SUPPORT)

    def test_a_strictness_that_is_not_known_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="strictness"):
            check_keyword_support(DeckFile(ONE_OF_EACH), strictness="medium")  # type: ignore[arg-type]


class TestItemsOfPartialKeywords:
    def test_a_deck_that_sets_only_supported_items_says_nothing(self) -> None:
        deck = DeckFile("METRIC\nSATOPTS\n HYSTER /\nPINCH\n 0.001 /\n")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = check_keyword_support(deck)
        assert report.partial == () and report.critical == ()

    def test_an_item_that_is_not_used_is_named_with_the_value_the_deck_gave(self) -> None:
        deck = DeckFile("METRIC\nPINCH\n 0.001 NOGAP 2.5 /\n")
        report = check_keyword_support(deck)
        assert [(f.item, f.value) for f in report.partial] == [
            ("gap_mode", "NOGAP"),
            ("max_empty_gap", "2.5"),
        ]

    def test_only_the_unsupported_mode_of_an_option_list_is_critical(self) -> None:
        deck = DeckFile(
            "METRIC\nEQLOPTS\n QUIESC MOBILE IRREVERS THPRES /\nSOLUTION\nTHPRES\n 1 2 3 /\n"
        )
        report = check_keyword_support(deck, strictness="low")
        assert [(f.keyword, f.item) for f in report.critical] == [
            ("EQLOPTS", "IRREVERS"),
        ]
        assert [f.item for f in report.partial] == ["MOBILE"]

    def test_a_later_record_of_a_keyword_read_only_at_the_start_is_named_with_its_line(
        self,
    ) -> None:
        deck = DeckFile("METRIC\nSCHEDULE\nDRSDT\n 0.1 /\nTSTEP\n 5 /\nDRSDT\n 0.2 /\n")
        (finding,) = check_keyword_support(deck).partial
        assert (finding.item, finding.value, finding.line) == ("schedule_time", "5", 7)

    def test_only_the_tuning_items_the_timer_does_not_read_are_named(self) -> None:
        deck = DeckFile("METRIC\nSCHEDULE\nTUNING\n 1 100 0.01 0.5 /\n /\n 20 /\n")
        report = check_keyword_support(deck)
        assert [f.item for f in report.partial] == ["minimum_time_step_after_chop"]

    def test_every_rule_names_an_item_its_keyword_has(self) -> None:
        deck = DeckFile("METRIC\n")
        listed = {"SATOPTS", "EQLOPTS"}
        for name, rules in ITEM_RULES.items():
            defaults = deck.field_defaults(name)
            if name in listed or not defaults:
                continue
            assert set(rules) <= set(defaults) | {"schedule_time"}, name


class TestWhatTheIndexCounts:
    def test_a_skipped_block_does_not_count(self) -> None:
        deck = DeckFile("METRIC\nSKIP\nTHPRESFT\n 1 2 3 /\nENDSKIP\nOIL\n")
        assert check_keyword_support(deck).critical == ()

    def test_a_block_skipped_only_by_other_runs_counts(self) -> None:
        deck = DeckFile("METRIC\nSKIP300\nTHPRESFT\n 1 2 3 /\nENDSKIP\nOIL\n")
        assert names(check_keyword_support(deck, strictness="low").critical) == ["THPRESFT"]

    def test_a_keyword_is_judged_by_the_section_it_is_in(self) -> None:
        text = "METRIC\nGRID\nMULTZ\n 1 /\nSCHEDULE\nTSTEP\n 5 /\nMULTZ\n 0 /\n"
        deck = DeckFile(text)
        assert check_keyword_support(deck).critical == ()
        later = DeckFile("METRIC\nSCHEDULE\nTSTEP\n 5 /\nMULTZ\n 0 /\n")
        (finding,) = check_keyword_support(later, strictness="low").critical
        assert (finding.keyword, finding.section) == ("MULTZ", "SCHEDULE")

    def test_the_name_is_read_in_any_case(self) -> None:
        deck = DeckFile("METRIC\nthpresft\n 1 2 3 /\n")
        assert names(check_keyword_support(deck, strictness="low").critical) == ["THPRESFT"]


class TestKeywordStrictness:
    def test_high_stops_naming_every_critical_finding_at_once(self) -> None:
        with pytest.raises(UnsupportedKeywordError) as raised:
            check_keyword_support(DeckFile(ONE_OF_EACH), strictness="high")
        message = str(raised.value)
        assert "OLDTRAN (RUNSPEC line 6)" in message
        assert "THPRESFT (GRID line 11)" in message
        assert "SATOPTS item `DIRECT`" in message
        assert "strictness='low'" in message

    def test_low_warns_once_for_the_critical_findings_and_goes_on(self) -> None:
        with pytest.warns(KeywordSupportWarning) as recorded:
            check_keyword_support(DeckFile(ONE_OF_EACH), strictness="low")
        critical = [w for w in recorded if "would change the results" in str(w.message)]
        assert len(critical) == 1
        assert "OLDTRAN" in str(critical[0].message)
        assert "THPRES" in str(critical[0].message)

    def test_partial_and_unknown_findings_are_one_warning_each(self) -> None:
        deck = DeckFile("METRIC\nPINCH\n 0.1 NOGAP /\nROCKOPTS\n 1 2 /\nFOO\nBAR\n")
        with pytest.warns(KeywordSupportWarning) as recorded:
            check_keyword_support(deck)
        messages = [str(w.message) for w in recorded]
        assert len(messages) == 2
        assert "PINCH" in messages[0]
        assert "FOO" in messages[1] and "BAR" in messages[1]

    def test_a_deck_of_supported_and_harmless_keywords_says_nothing(self) -> None:
        deck = DeckFile("RUNSPEC\nMETRIC\nOIL\nNSTACK\n 10 /\nSCHEDULE\nTSTEP\n 1 /\n")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = check_keyword_support(deck)
        assert names(report.harmless) == ["NSTACK"]


class TestReferenceDecks:
    @pytest.mark.parametrize(
        "path",
        [
            SPE1_DECK,
            SPE3_DECK,
            CO2STORE_GAS_WATER_DECK,
            GAS_WATER_VAPWAT_DECK,
            OIL_GAS_WATER_VAPWAT_DECK,
        ],
    )
    def test_they_hold_nothing_that_is_critical_or_unknown(self, path) -> None:
        deck = DeckFile(path, encoding="utf-8")
        report = check_keyword_support(deck, strictness="high")
        assert report.critical == ()
        assert report.unknown == ()
        assert all(finding.file == str(path.resolve()) for finding in report.partial)


class TestDescribeKeywordSupport:
    def test_it_lists_the_critical_keywords_before_the_supported_ones(self) -> None:
        text = describe_keyword_support()
        assert text.index("OLDTRAN") < text.index("PERMX")

    def test_the_table_has_a_row_for_a_keyword(self) -> None:
        assert "OLDTRAN" in describe_keyword_support(table=True)

    def test_a_supported_keyword_has_no_note(self) -> None:
        assert KEYWORD_SUPPORT["PERMX"].support is KeywordSupport.SUPPORTED

    def test_nonnc_is_supported(self) -> None:
        assert KEYWORD_SUPPORT["NONNC"].support is KeywordSupport.SUPPORTED
        assert KEYWORD_SUPPORT["PERMX"].note == ""


class TestConditionalRules:
    def test_an_option_whose_keyword_is_absent_changes_nothing(self) -> None:
        deck = DeckFile("METRIC\nEQLOPTS\n IRREVERS /\n")
        assert check_keyword_support(deck).critical == ()

    def test_an_option_with_its_keyword_is_critical(self) -> None:
        deck = DeckFile("METRIC\nEQLOPTS\n IRREVERS THPRES /\nSOLUTION\nTHPRES\n 1 2 3 /\n/\n")
        findings = check_keyword_support(deck, strictness="low").critical
        assert ("EQLOPTS", "IRREVERS") in [(f.keyword, f.item) for f in findings]

    def test_the_older_transmissibility_is_harmless_on_a_block_grid(self) -> None:
        report = check_keyword_support(DeckFile("METRIC\nGRID\nOLDTRAN\nDX\n 4*1 /\n"))
        assert report.critical == ()
        assert names(report.harmless) == ["OLDTRAN"]

    def test_the_older_transmissibility_is_critical_on_a_corner_point_grid(self) -> None:
        deck = DeckFile("METRIC\nGRID\nOLDTRAN\nCOORD\n 6*0 /\nZCORN\n 8*0 /\n")
        assert names(check_keyword_support(deck, strictness="low").critical) == ["OLDTRAN"]


class TestKeywordNames:
    def test_a_name_longer_than_eight_characters_is_read_as_its_first_eight(self) -> None:
        deck = DeckFile("METRIC\nGRID\nTHPRESSURES\n 1 2 3 /\n")
        assert names(check_keyword_support(deck, strictness="low").unknown) == ["THPRESSU"]

    def test_a_trailing_dash_is_part_of_the_name(self) -> None:
        assert "MULTX-" in DeckFile("METRIC\nGRID\nMULTX-\n 1 /\n").keywords
