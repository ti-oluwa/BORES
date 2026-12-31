"""Tests for `bores.deck.keywords.summary`: the `SUMMARY` section keywords."""

import pytest

from bores.deck import DeckFile
from bores.deck.core import DeckParseError
from bores.deck.keywords import summary as summary_keywords
from bores.deck.keywords.summary import SummaryVectorKeyword

HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 10 10 3 1 F /\n"

VECTOR_MNEMONICS = sorted(
    keyword.name
    for keyword in vars(summary_keywords).values()
    if isinstance(keyword, SummaryVectorKeyword)
)
"""Every `SUMMARY` vector selector: field, well, region, and the solver vectors."""

FIELD = [name for name in VECTOR_MNEMONICS if name[0] == "F"]
WELL = [name for name in VECTOR_MNEMONICS if name[0] == "W"]
REGION = [name for name in VECTOR_MNEMONICS if name[0] == "R"]
SOLVER = ["MLINEARS", "NEWTON", "TIMESTEP"]


def parse(body: str, mnemonic: str) -> list[str] | None:
    return DeckFile(HEADER + "SUMMARY\n" + body + "SCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8").get(
        mnemonic
    )


class TestVectorMnemonics:
    """The parametrisation below only means something if every family was found."""

    @pytest.mark.parametrize("family", [FIELD, WELL, REGION, SOLVER])
    def test_every_family_was_found(self, family: list[str]) -> None:
        assert family
        assert set(family) <= set(VECTOR_MNEMONICS)


class TestSummaryVectorKeyword:
    """Every vector selector reads an optional list of objects the same way."""

    @pytest.mark.parametrize("mnemonic", VECTOR_MNEMONICS)
    def test_a_bare_keyword_selects_every_object(self, mnemonic: str) -> None:
        assert parse(f"{mnemonic}\n", mnemonic) == []

    @pytest.mark.parametrize("mnemonic", VECTOR_MNEMONICS)
    def test_a_lone_slash_also_selects_every_object(self, mnemonic: str) -> None:
        assert parse(f"{mnemonic}\n/\n", mnemonic) == []

    @pytest.mark.parametrize("mnemonic", VECTOR_MNEMONICS)
    def test_a_list_selects_only_those_objects(self, mnemonic: str) -> None:
        assert parse(f"{mnemonic}\n 'P1' 'I1' /\n", mnemonic) == ["P1", "I1"]

    @pytest.mark.parametrize("mnemonic", VECTOR_MNEMONICS)
    def test_a_keyword_that_is_not_in_the_deck_is_none(self, mnemonic: str) -> None:
        assert parse("FOPR\n" if mnemonic != "FOPR" else "FWPR\n", mnemonic) is None

    def test_repeated_requests_are_joined(self) -> None:
        assert parse("WOPR\n 'P1' /\nWOPR\n 'P2' 'P3' /\n", "WOPR") == ["P1", "P2", "P3"]

    def test_an_unrestricted_request_wins_over_a_list(self) -> None:
        assert parse("WOPR\n 'P1' /\nWOPR\n/\n", "WOPR") == []

    def test_region_numbers_come_through_as_text(self) -> None:
        assert parse("ROIP\n 1 3 /\n", "ROIP") == ["1", "3"]

    def test_requesting_one_vector_does_not_request_another(self) -> None:
        deck = DeckFile(HEADER + "SUMMARY\nFOPR\nSCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8")
        assert deck.get("FOPR") == []
        assert deck.get("FWPR") is None


class TestRunSummary:
    """`RUNSUM` is a bare switch."""

    def test_is_true_when_present(self) -> None:
        deck = DeckFile(HEADER + "SUMMARY\nRUNSUM\nSCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8")
        assert deck.get("RUNSUM") is True

    def test_is_false_when_absent(self) -> None:
        deck = DeckFile(HEADER + "SUMMARY\nFOPR\nSCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8")
        assert deck.has("RUNSUM") is False
        assert not deck.get("RUNSUM")


class TestReportControlEntries:
    """A report control reads the same entries whatever blanks surround the equals sign."""

    @pytest.mark.parametrize(
        "record",
        [
            "BASIC=2 FREQ=3",
            "BASIC = 2 FREQ = 3",
            "BASIC= 2 FREQ= 3",
            "BASIC =2 FREQ =3",
            "'BASIC = 2' 'FREQ = 3'",
            "'BASIC=2' 'FREQ = 3'",
        ],
    )
    def test_blanks_around_the_equals_sign_do_not_change_what_is_read(self, record: str) -> None:
        (read,) = DeckFile(
            HEADER + f"SCHEDULE\nRPTRST\n {record} /\nTSTEP\n 1 /\n", encoding="utf-8"
        ).get("RPTRST")
        assert read["mnemonics"] == {"BASIC": 2, "FREQ": 3}
        assert read["flags"] == []

    def test_an_equals_sign_with_nothing_around_it_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="non-integer level"):
            DeckFile(HEADER + "SCHEDULE\nRPTRST\n = /\nTSTEP\n 1 /\n", encoding="utf-8").get(
                "RPTRST"
            )
