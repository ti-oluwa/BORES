"""Tests for `bores.simulation.ensemble.members`."""

import pickle

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.deck.keywords.base import ArrayKeyword
from bores.errors import ValidationError
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.members import DeckMember
from bores.types import UnitSystem
from tests.factories import SPE1_DECK


@pytest.mark.integration
class TestDeckMember:
    """A member as a deck and changes to it."""

    @pytest.fixture(scope="class")
    def deck_file(self) -> DeckFile:
        return DeckFile(SPE1_DECK, encoding="utf-8", unit_system=UnitSystem.FIELD)

    @pytest.mark.parametrize("source", ["path", "text", "deck file"])
    def test_it_builds_the_case_of_the_deck_with_the_changes(
        self, source: str, deck_file: DeckFile
    ) -> None:
        sources = {"path": SPE1_DECK, "text": SPE1_DECK.read_text(), "deck file": deck_file}
        member = DeckMember(
            deck=sources[source],
            encoding="utf-8" if source == "path" else None,
            title="from the deck",
            temperature=200.0,
            options={"load_summary": False},
            changes={"output_dtype": np.float32},
        )
        case = member.build()
        assert case.title == "from the deck"
        assert case.output_dtype == np.float32
        expected = SimulationCase.from_deck(deck_file, temperature=200.0)
        np.testing.assert_array_equal(case.initial_state.pressure, expected.initial_state.pressure)

    def test_a_pickle_of_a_parsed_deck_names_its_file(self, deck_file: DeckFile) -> None:
        member = DeckMember(deck=deck_file, temperature=200.0, changes={"title": "changed"})
        copy = pickle.loads(pickle.dumps(member))
        assert copy.deck == SPE1_DECK.resolve()
        assert (copy.encoding, copy.unit_system) == ("utf-8", UnitSystem.FIELD)
        assert (copy.temperature, copy.changes) == (200.0, {"title": "changed"})

    def test_a_parsed_deck_that_could_not_be_read_again_is_not_pickled(self) -> None:
        text = DeckFile(SPE1_DECK.read_text(), unit_system=UnitSystem.FIELD)
        with pytest.raises(ValidationError, match="parsed from text"):
            pickle.dumps(DeckMember(deck=text))
        custom = DeckFile(SPE1_DECK, encoding="utf-8")
        custom.add_keywords(ArrayKeyword("MYARRAY"))
        with pytest.raises(ValidationError, match="MYARRAY"):
            pickle.dumps(DeckMember(deck=custom))

    def test_settings_of_the_parser_are_refused_for_a_parsed_deck(
        self, deck_file: DeckFile
    ) -> None:
        with pytest.raises(ValidationError, match="encoding, strict"):
            DeckMember(deck=deck_file, encoding="utf-8", strict=True)
