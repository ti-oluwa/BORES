"""Tests for `bores.deck.keywords.schedule`."""

import pytest

from bores.deck import DeckFile
from bores.deck.core import DeckParseError


class TestSegmentKeywordHeader:
    """The first record of `WELSEGS`, which describes the top segment."""

    def test_a_deck_that_does_not_say_how_lengths_are_given_is_rejected(self) -> None:
        deck = DeckFile(
            "FIELD\nSCHEDULE\nWELSEGS\n 'P' 7990 7990 /\n 2 3 1 1 8050 8050 0.5 /\n/\n"
        )
        with pytest.raises(DeckParseError, match="length_depth_mode"):
            deck.get("WELSEGS")

    def test_a_defaulted_length_to_the_top_segment_is_zero(self) -> None:
        deck = DeckFile(
            "FIELD\nSCHEDULE\nWELSEGS\n 'P' 7990 1* 1* INC /\n 2 3 1 1 30 30 0.5 /\n/\n"
        )
        assert deck.get("WELSEGS")[0]["tubing_length_to_first_segment"] == 0.0


class TestConnectionLimitKeywords:
    """`CECON`, `WECONINJ`, `WELDRAW`, `WINJMULT`, `WDFACCOR` and `SOURCE`."""

    def test_cecon_takes_the_water_cut_then_the_gas_oil_ratio_then_the_water_gas_ratio_then_the_action(
        self,
    ) -> None:
        deck = DeckFile(
            "METRIC\nSCHEDULE\nCECON\n 'B-1H' 2* 3 4 2* 1e-08 '+CON' /\n 'B-2H' 2* 3 10 1* 400 1* 'CON' /\n"
            " 'B-3H' 2* 1 4 0.6 2* 'WELL' /\n/\n"
        )
        first, second, third = deck.get("CECON")
        assert (first["k1"], first["k2"], first["max_wgr"], first["workover_action"]) == (
            3,
            4,
            1e-08,
            "+CON",
        )
        assert (second["max_water_cut"], second["max_gor"], second["workover_action"]) == (
            None,
            400.0,
            "CON",
        )
        assert (third["max_water_cut"], third["max_gor"], third["workover_action"]) == (
            0.6,
            None,
            "WELL",
        )

    def test_winjmult_defaults_to_a_whole_well_reversible_rule(self) -> None:
        deck = DeckFile(
            "METRIC\nSCHEDULE\nWINJMULT\n 'INJ-1' 280.0 0.2 WREV /\n 'INJ-1' 280 0.3 CIRR 6 7 4 /\n/\n"
        )
        whole, one = deck.get("WINJMULT")
        assert (whole["mode"], whole["i"], whole["j"], whole["k"]) == ("WREV", 0, 0, 0)
        assert (one["mode"], one["i"], one["j"], one["k"]) == ("CIRR", 6, 7, 4)

    def test_weldraw_defaults_to_the_average_of_the_connections_and_the_preferred_phase(
        self,
    ) -> None:
        deck = DeckFile("METRIC\nSCHEDULE\nWELDRAW\n 'D-1H' 5.0 2* AVG /\n/\n")
        record = deck.get("WELDRAW")[0]
        assert record["max_drawdown"] == 5.0
        assert record["phase"] is None
        assert record["grid_blocks"] == "AVG"
