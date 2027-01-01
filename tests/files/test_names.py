"""Tests for `bores.files.names`."""

import os
from pathlib import Path

import pytest

from bores.deck import DeckFile
from bores.files import names
from bores.files.names import get_path_length_problem, is_reserved_name, to_path
from bores.logs.sinks import FileSink
from bores.outputs.naming import CaseFiles
from bores.outputs.run import resolve_output_plan
from bores.serde.stores.factory import open_store
from bores.simulation.ensemble.members import DeckMember
from bores.simulation.runspec.options.output import OutputOptions


class TestIsReservedName:
    """Names that mean a device on Windows, with any extension."""

    @pytest.mark.parametrize(
        "name", ["con", "NUL.json", "aux.h5", "com1", "LPT\u00b2.txt", "prn . x"]
    )
    def test_a_device_name_is_reserved(self, name: str) -> None:
        assert is_reserved_name(name)

    @pytest.mark.parametrize("name", ["console", "data.h5", "nul1", "a.con"])
    def test_other_names_are_not(self, name: str) -> None:
        assert not is_reserved_name(name)


class TestPathLengthProblem:
    """A path that Windows cannot take is explained with its length and the limit."""

    def test_a_long_path_names_the_length_the_limit_and_the_advice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(names, "are_long_paths_enabled", lambda *, platform: False)
        problem = get_path_length_problem(Path("/" + "a" * 240), extra=40, platform="win32")
        assert problem is not None
        assert "281 characters" in problem
        assert "259" in problem
        assert "LongPathsEnabled" in problem

    def test_a_path_within_the_limit_is_fine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(names, "are_long_paths_enabled", lambda *, platform: False)
        assert get_path_length_problem(Path("/" + "a" * 200), extra=58, platform="win32") is None

    def test_a_system_with_long_paths_takes_any_length(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(names, "are_long_paths_enabled", lambda *, platform: True)
        assert get_path_length_problem(Path("/" + "a" * 400), platform="win32") is None

    def test_other_systems_are_not_asked(self) -> None:
        assert get_path_length_problem(Path("/" + "a" * 400), platform="linux") is None


class TextPath(os.PathLike):
    """A path-like that is not a `Path`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __fspath__(self) -> str:
        return str(self.path)


class BytesPath(TextPath):
    """A path-like that gives its name as `bytes`."""

    def __fspath__(self) -> bytes:
        return os.fsencode(self.path)


PATH_KINDS = [str, Path, TextPath, BytesPath]
"""Every way a caller may name a file."""

DECK = "RUNSPEC\nFIELD\nDIMENS\n 1 1 1 /\n"


@pytest.mark.parametrize("kind", PATH_KINDS)
class TestPathsOfEntryPoints:
    """Public entry points take any path and hold a `Path`."""

    def test_to_path(self, tmp_path: Path, kind) -> None:
        assert to_path(kind(tmp_path)) == tmp_path

    def test_a_deck_file(self, tmp_path: Path, kind) -> None:
        path = tmp_path / "CASE.DATA"
        path.write_text(DECK, encoding="ascii")
        deck = DeckFile(kind(path), include_root=kind(tmp_path))
        assert deck.path == path.resolve()
        assert deck.include_root == tmp_path

    def test_a_deck_member(self, tmp_path: Path, kind) -> None:
        member = DeckMember(deck=kind(tmp_path / "CASE.DATA"), include_root=kind(tmp_path))
        assert isinstance(member.include_root, Path)
        # A `str` may be deck text, so it is kept
        assert isinstance(member.deck, str if kind is str else Path)

    def test_a_store(self, tmp_path: Path, kind) -> None:
        store = open_store(kind(tmp_path / "entries.json"))
        assert store.filepath == tmp_path / "entries.json"

    def test_an_output_plan(self, tmp_path: Path, kind) -> None:
        plan = resolve_output_plan(kind(tmp_path), options=OutputOptions(), title="CASE")
        assert plan is not None
        assert plan.directory == tmp_path

    def test_the_files_of_a_case(self, tmp_path: Path, kind) -> None:
        files = CaseFiles.from_path(kind(tmp_path / "CASE.DATA"))
        assert files.directory == tmp_path

    def test_a_log_file(self, tmp_path: Path, kind) -> None:
        assert FileSink(kind(tmp_path / "run.log")).path == tmp_path / "run.log"
