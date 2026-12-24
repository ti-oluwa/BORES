"""Tests for `bores.filesystem.files`."""

import typing
from pathlib import Path

import pytest

from bores.filesystem.files import retry_while_open, sync_directory
from bores.types import Number


class TestRetryWhileOpen:
    """Windows refuses to replace or remove a file another program has open."""

    @staticmethod
    def make_action(*, refusals: Number) -> tuple[typing.Callable[[], str], list[int]]:
        """An action that is refused some times, and its calls."""
        calls: list[int] = []

        def act() -> str:
            calls.append(1)
            if len(calls) <= refusals:
                raise PermissionError("in use")
            return "done"

        return act, calls

    def test_it_is_tried_again_on_windows(self) -> None:
        act, calls = self.make_action(refusals=2)
        assert retry_while_open(act, platform="win32") == "done"
        assert len(calls) == 3

    def test_a_file_that_stays_open_is_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("bores.filesystem.files.OPEN_FILE_DELAYS", (0.0,))
        act, calls = self.make_action(refusals=100)
        with pytest.raises(PermissionError):
            retry_while_open(act, platform="win32")
        assert len(calls) == 2

    def test_a_refusal_elsewhere_is_final(self) -> None:
        act, calls = self.make_action(refusals=1)
        with pytest.raises(PermissionError):
            retry_while_open(act, platform="linux")
        assert len(calls) == 1


class TestSyncDirectory:
    """A directory is synced where the system can, and left alone where it cannot."""

    def test_a_missing_directory_is_no_error(self, tmp_path: Path) -> None:
        sync_directory(tmp_path / "missing")

    def test_windows_does_nothing(self, tmp_path: Path) -> None:
        sync_directory(tmp_path, platform="win32")
