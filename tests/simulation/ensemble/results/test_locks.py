"""Tests for `bores.simulation.ensemble.results.locks`."""

import errno
import importlib
import types
import typing
from pathlib import Path

import pytest

from bores.simulation.ensemble.results.locks import FileLock


class TestFileLock:
    """One holder at a time, until it lets go."""

    def test_a_held_lock_is_refused_until_it_is_released(self, tmp_path: Path) -> None:
        path = tmp_path / "locks" / "a.lock"
        first = FileLock(path=path)
        with pytest.raises(TimeoutError, match="another process"):
            FileLock(path=path, timeout=0.01)
        first.release()
        first.release()
        assert not first.is_held
        assert FileLock(path=path).is_held

    def test_a_file_system_without_locks_is_warned_about(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def refuse(descriptor: int, mode: int, count: int) -> None:
            raise OSError(errno.ENOSYS, "no locks here")

        module = types.SimpleNamespace(LK_NBLCK=2, locking=refuse)
        find = importlib.import_module
        monkeypatch.setattr(
            importlib,
            "import_module",
            lambda name, *rest: module if name == "msvcrt" else find(name, *rest),
        )
        lock = FileLock(path=tmp_path / "a.lock", platform="win32")
        assert lock.is_held
        assert "no locks here" in caplog.text

    @pytest.mark.parametrize("refusals", [0, 2])
    def test_windows_is_asked_again_while_another_holds_it(
        self, refusals: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[int] = []

        def lock(descriptor: int, mode: int, count: int) -> None:
            asked.append(count)
            if len(asked) <= refusals:
                raise OSError(errno.EACCES, "in use")

        module: typing.Any = types.SimpleNamespace(LK_NBLCK=2, locking=lock)
        find = importlib.import_module
        monkeypatch.setattr(
            importlib,
            "import_module",
            lambda name, *rest: module if name == "msvcrt" else find(name, *rest),
        )
        FileLock(path=tmp_path / "a.lock", timeout=60, platform="win32").release()
        assert len(asked) == refusals + 1
