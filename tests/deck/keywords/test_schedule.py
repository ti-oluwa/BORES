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
