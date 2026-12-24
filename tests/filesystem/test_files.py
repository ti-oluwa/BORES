"""Tests for `bores.filesystem.files`."""

import typing
from pathlib import Path

import pytest

from bores.filesystem.files import read_file_bytes, retry_while_open, sync_directory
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


class TestReadFileBytes:
    """A reader meets the file at the moment a writer replaces it, which Windows refuses."""

    def test_a_file_that_is_being_replaced_is_read_when_it_is_free(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "a.json"
        path.write_bytes(b"[1]")
        monkeypatch.setattr("bores.filesystem.files.OPEN_FILE_DELAYS", (0.0, 0.0, 0.0))
        real_read = Path.read_bytes
        refusals = [1, 2]

        def read(self: Path) -> bytes:
            if refusals:
                refusals.pop()
                raise PermissionError(13, "in use")
            return real_read(self)

        monkeypatch.setattr(Path, "read_bytes", read)
        assert read_file_bytes(path, platform="win32") == b"[1]"
        assert refusals == []

    def test_a_refusal_elsewhere_is_final(self, tmp_path: Path) -> None:
        with pytest.raises(PermissionError):
            path = tmp_path / "locked"
            path.write_bytes(b"x")
            path.chmod(0)
            try:
                read_file_bytes(path, platform="linux")
            finally:
                path.chmod(0o600)
