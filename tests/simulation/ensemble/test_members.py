"""Tests for `bores.simulation.ensemble.members`."""

import os
import pickle
import typing
from pathlib import Path

import numpy as np
import pytest

import bores.simulation.ensemble.members as members_module
from bores.deck import DeckFile
from bores.deck.core import DeckParseError
from bores.deck.keywords.base import ArrayKeyword
from bores.errors import ValidationError
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.members import DeckMember, LastDeck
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
            changes={"output_precision": "single"},
        )
        case = member.build()
        assert case.title == "from the deck"
        assert case.output_precision.dtype == np.float32
        expected = SimulationCase.from_deck(deck_file, temperature=200.0)
        np.testing.assert_array_equal(case.initial_state.pressure, expected.initial_state.pressure)

    def test_a_pickle_of_a_parsed_deck_names_its_file(self, deck_file: DeckFile) -> None:
        member = DeckMember(deck=deck_file, temperature=200.0, changes={"title": "changed"})
        copy = pickle.loads(pickle.dumps(member))
        assert copy.deck == SPE1_DECK.resolve()
        assert (copy.encoding, copy.unit_system) == ("utf-8", UnitSystem.FIELD)
        assert (copy.temperature, copy.changes) == (200.0, {"title": "changed"})

    def test_the_include_root_survives_a_pickle(self, tmp_path: Path) -> None:
        member = DeckMember(deck=SPE1_DECK, include_root=tmp_path)
        assert pickle.loads(pickle.dumps(member)).include_root == tmp_path
        parsed = DeckMember(deck=DeckFile(SPE1_DECK, encoding="utf-8", include_root=tmp_path))
        assert pickle.loads(pickle.dumps(parsed)).include_root == tmp_path

    def test_a_member_builds_its_deck_with_its_include_root(self, tmp_path: Path) -> None:
        (tmp_path / "deck").mkdir()
        (tmp_path / "outside.inc").write_text("-- nothing\n")
        deck = tmp_path / "deck" / "main.DATA"
        deck.write_text("METRIC\nINCLUDE\n '../outside.inc' /\n")
        member = DeckMember(deck=deck, include_root=tmp_path / "deck")
        with pytest.raises(DeckParseError, match="include_root"):
            member.build()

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
        with pytest.raises(ValidationError, match="encoding, strict, include_root"):
            DeckMember(deck=deck_file, encoding="utf-8", strict=True, include_root="x")


class NamedPath(os.PathLike):
    """A path-like that is not a `Path`, and that gives its name as `bytes`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __fspath__(self) -> bytes:
        return os.fsencode(self.path)


class TestDeckKey:
    """What tells a worker that two members read the same deck."""

    DECK = "RUNSPEC\nFIELD\nDIMENS\n 1 1 1 /\n"

    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        path = tmp_path / "CASE.DATA"
        path.write_text(self.DECK, encoding="ascii")
        return path

    def test_a_path_and_a_path_like_of_one_file_are_one_deck(self, path: Path) -> None:
        keys = [
            LastDeck.make_key(source=source, settings={})
            for source in (path, str(path), NamedPath(path))
        ]
        assert keys[0] == keys[1] == keys[2]

    def test_a_file_that_changed_is_another_deck(self, path: Path) -> None:
        before = LastDeck.make_key(source=path, settings={})
        path.write_text(self.DECK + "\n", encoding="ascii")
        assert LastDeck.make_key(source=path, settings={}) != before

    def test_text_and_bytes_are_told_apart_and_are_not_held(self, path: Path) -> None:
        text = self.DECK * 200
        keys = [
            LastDeck.make_key(source=source, settings={})
            for source in (text, text.encode(), str(text.encode()), path)
        ]
        assert len(set(keys)) == len(keys)
        assert len(repr(keys[:2])) < 300

    def test_short_bytes_that_name_a_file_are_text_not_a_path(self, path: Path) -> None:
        name = str(path).encode()
        assert LastDeck.make_key(source=name, settings={}) != LastDeck.make_key(
            source=path, settings={}
        )

    def test_settings_are_part_of_the_key(self, path: Path) -> None:
        assert LastDeck.make_key(source=path, settings={}) != LastDeck.make_key(
            source=path, settings={"encoding": "utf-8"}
        )

    @pytest.mark.parametrize("kind", ["path", "string", "path-like", "text", "bytes"])
    def test_every_kind_of_source_is_read(self, path: Path, kind: str) -> None:
        sources = {
            "path": path,
            "string": str(path),
            "path-like": NamedPath(path),
            "text": self.DECK,
            "bytes": self.DECK.encode(),
        }
        deck = DeckFile(sources[kind])
        assert deck.dimensions is not None
        assert (deck.path is None) == (kind in ("text", "bytes"))

    def test_a_member_of_bytes_can_be_sent_to_another_process(self) -> None:
        member = DeckMember(deck=self.DECK.encode())
        assert pickle.loads(pickle.dumps(member)).deck == self.DECK.encode()


@pytest.mark.integration
class TestLastDeck:
    """A worker parses a deck once for the members that follow with the same one."""

    @staticmethod
    def count_parses(monkeypatch: pytest.MonkeyPatch) -> list[typing.Any]:
        parsed: list[typing.Any] = []

        class CountingDeckFile(DeckFile):
            def __init__(self, source: typing.Any, **settings: typing.Any) -> None:
                parsed.append(source)
                super().__init__(source, **settings)

        monkeypatch.setattr(members_module, "DeckFile", CountingDeckFile)
        return parsed

    @pytest.fixture
    def enabled(self) -> typing.Iterator[None]:
        members_module.LAST_DECK.is_enabled = True
        yield
        members_module.LAST_DECK.is_enabled = False
        members_module.LAST_DECK.clear()

    def test_members_of_one_deck_parse_it_once(
        self, enabled: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parsed = self.count_parses(monkeypatch)
        cases = [
            DeckMember(deck=SPE1_DECK, encoding="utf-8", temperature=200.0, title=title).build()
            for title in ("a", "b")
        ]
        assert len(parsed) == 1
        assert [case.title for case in cases] == ["a", "b"]

    def test_another_setting_or_deck_is_parsed_again(
        self, enabled: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parsed = self.count_parses(monkeypatch)
        for strict in (True, False, False):
            DeckMember(deck=SPE1_DECK, encoding="utf-8", strict=strict, temperature=200.0).build()
        assert len(parsed) == 2

    def test_a_deck_changed_on_disk_is_parsed_again(
        self, enabled: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "SPE1.DATA"
        path.write_text(SPE1_DECK.read_text())
        parsed = self.count_parses(monkeypatch)
        member = DeckMember(deck=path, encoding="utf-8", temperature=200.0)
        member.build()
        path.write_text(SPE1_DECK.read_text() + "\n-- changed\n")
        member.build()
        assert len(parsed) == 2

    def test_a_process_that_is_no_worker_parses_every_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parsed = self.count_parses(monkeypatch)
        for _ in range(2):
            DeckMember(deck=SPE1_DECK, encoding="utf-8", temperature=200.0).build()
        assert len(parsed) == 2
