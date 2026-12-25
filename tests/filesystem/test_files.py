"""Tests for `bores.filesystem.files`."""

import os
import typing
from pathlib import Path

import pytest

from bores.errors import UnsafeDataError
from bores.filesystem.files import (
    exists_now,
    read_file_bytes,
    read_regular_file,
    retry_while_open,
    sync_directory,
)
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


class StaleNameCache:
    """
    The directory cache of an NFS client: a name looked up while it was missing stays missing, for
    `Path.exists`, until the directory that holds it is opened.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, path: Path) -> None:
        self.refreshed: list[str] = []
        self.visible = False
        real_exists = Path.exists
        real_open = os.open
        stale = self

        def exists(self: Path, **kwargs: typing.Any) -> bool:
            if self == path and not stale.visible:
                return False
            return real_exists(self, **kwargs)

        def open_directory(
            name: typing.Any, flags: int, *args: typing.Any, **kwargs: typing.Any
        ) -> int:
            if Path(name) == path.parent:
                stale.visible = True
                stale.refreshed.append(str(name))
            return real_open(name, flags, *args, **kwargs)

        monkeypatch.setattr(Path, "exists", exists)
        monkeypatch.setattr(os, "open", open_directory)


class TestExistsNow:
    """A file another host just made is found, though this host remembers it as missing."""

    def test_a_name_remembered_as_missing_is_found_after_the_directory_is_opened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "summary.json"
        path.write_bytes(b"{}")
        stale = StaleNameCache(monkeypatch, path=path)
        assert exists_now(path)
        assert stale.refreshed == [str(tmp_path)]

    def test_a_file_that_is_there_costs_no_extra_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "summary.json"
        path.write_bytes(b"{}")
        stale = StaleNameCache(monkeypatch, path=path)
        stale.visible = True
        assert exists_now(path)
        assert stale.refreshed == []

    def test_a_file_that_is_not_there_is_missing(self, tmp_path: Path) -> None:
        assert not exists_now(tmp_path / "missing" / "summary.json")

    def test_windows_does_not_open_the_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "summary.json"
        path.write_bytes(b"{}")
        stale = StaleNameCache(monkeypatch, path=path)
        assert not exists_now(path, platform="win32")
        assert stale.refreshed == []


class TestReadRegularFile:
    """Only a regular file within the limit is read."""

    def test_a_file_at_the_limit_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "data"
        path.write_bytes(b"abcd")
        assert read_regular_file(path, maximum_bytes=4) == b"abcd"

    def test_a_limit_far_above_the_file_allocates_only_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "data"
        path.write_bytes(b"abcd")
        assert read_regular_file(path, maximum_bytes=2**46) == b"abcd"

    def test_a_file_over_the_limit_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "data"
        path.write_bytes(b"abcde")
        with pytest.raises(UnsafeDataError, match="limit"):
            read_regular_file(path, maximum_bytes=4)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_is_refused_without_waiting_for_a_writer(self, tmp_path: Path) -> None:
        path = tmp_path / "pipe"
        os.mkfifo(path)
        with pytest.raises(UnsafeDataError, match="not a regular file"):
            read_regular_file(path, maximum_bytes=4)

    def test_a_directory_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises((UnsafeDataError, OSError)):
            read_regular_file(tmp_path, maximum_bytes=4)

    def test_a_missing_file_raises_os_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_regular_file(tmp_path / "missing", maximum_bytes=4)
