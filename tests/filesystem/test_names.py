"""Tests for `bores.filesystem.names`."""

from pathlib import Path

import pytest

from bores.filesystem import names
from bores.filesystem.names import get_path_length_problem, is_reserved_name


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
