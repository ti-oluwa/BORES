"""Tests for `bores.simulation.ensemble.executors.cache_lock`."""

import errno
import importlib
import logging
import multiprocessing
import os
import sys
import types
import typing
from multiprocessing.synchronize import Barrier
from pathlib import Path

import numba
import pytest
from numba.core import caching

from bores.simulation.ensemble.executors import cache_lock
from bores.simulation.ensemble.executors.cache_lock import (
    install_numba_cache_lock,
    lock_cache_directory,
)

INCREMENTS = 200

KERNEL_SOURCE = """
import numba

@numba.njit(cache=True)
def scale(value):
    return value * 45
"""


@pytest.fixture
def unpatched_save(monkeypatch: pytest.MonkeyPatch) -> typing.Callable[..., None]:
    """Numba's own save method, put back after the test, as is its load method."""
    save = caching.IndexDataCacheFile.save
    monkeypatch.setattr(caching.IndexDataCacheFile, "load", caching.IndexDataCacheFile.load)
    monkeypatch.setattr(caching.IndexDataCacheFile, "save", save)
    return save


def run_together(
    *, target: typing.Callable[..., None], arguments: typing.Sequence[tuple]
) -> list[int | None]:
    """Runs `target` in one spawned process for each entry, all released by one barrier."""
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(len(arguments))
    processes = [context.Process(target=target, args=(barrier, *entry)) for entry in arguments]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    return [process.exitcode for process in processes]


def increment_counter(barrier: Barrier, directory: Path) -> None:
    counter = directory / "counter"
    barrier.wait()
    for _ in range(INCREMENTS):
        with lock_cache_directory(directory=directory):
            counter.write_text(str(int(counter.read_text()) + 1))


def die_with_the_lock(barrier: Barrier, directory: Path) -> None:
    barrier.wait()
    with lock_cache_directory(directory=directory):
        os._exit(3)


def compile_kernel(barrier: Barrier, directory: Path, value: int | float) -> None:
    assert install_numba_cache_lock()
    sys.path.insert(0, str(directory))
    kernel = importlib.import_module("toy_kernel")
    barrier.wait()
    assert kernel.scale(value) == value * 45


def load_both_kernels(barrier: Barrier, directory: Path) -> None:
    sys.path.insert(0, str(directory))
    kernel = importlib.import_module("toy_kernel")
    barrier.wait()
    assert kernel.scale(3) == 135
    assert kernel.scale(3.5) == 157.5
    assert sum(kernel.scale.stats.cache_hits.values()) == 2
    assert not kernel.scale.stats.cache_misses


class TestLockCacheDirectory:
    """One holder at a time, across processes."""

    def test_processes_that_take_it_in_turn_lose_no_update(self, tmp_path: Path) -> None:
        (tmp_path / "counter").write_text("0")
        codes = run_together(target=increment_counter, arguments=[(tmp_path,), (tmp_path,)])
        assert codes == [0, 0]
        assert int((tmp_path / "counter").read_text()) == 2 * INCREMENTS

    def test_an_exception_inside_releases_it(self, tmp_path: Path) -> None:
        with (
            pytest.raises(RuntimeError, match="inside"),
            lock_cache_directory(directory=tmp_path),
        ):
            raise RuntimeError("inside")
        with lock_cache_directory(directory=tmp_path):
            pass

    def test_a_process_that_dies_holding_it_releases_it(self, tmp_path: Path) -> None:
        assert run_together(target=die_with_the_lock, arguments=[(tmp_path,)]) == [3]
        with lock_cache_directory(directory=tmp_path):
            pass

    def test_a_directory_that_cannot_be_written_is_locked_from_the_temporary_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        with lock_cache_directory(directory=tmp_path / "missing"):
            assert [path.suffix for path in tmp_path.iterdir()] == [".lock"]


class FakeMsvcrt:
    """The `msvcrt.locking` of Windows, with an owner that lets go after some tries."""

    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self, *, refusals: int = 0, error: int = errno.EACCES) -> None:
        self.refusals = refusals
        self.error = error
        self.is_locked = False
        self.calls: list[tuple[int, int, int]] = []
        """The mode, the position in the file and the byte count of each call."""

    def locking(self, descriptor: int, mode: int, count: int) -> None:
        self.calls.append((mode, os.lseek(descriptor, 0, os.SEEK_CUR), count))
        if mode == self.LK_UNLCK:
            assert self.is_locked
            self.is_locked = False
        elif self.is_locked or self.refusals > 0:
            self.refusals -= 1
            raise OSError(self.error, "refused")
        else:
            self.is_locked = True


class TestLockOnWindows:
    """The lock as it is taken on Windows, with a stand-in for its `msvcrt`."""

    @staticmethod
    def install(monkeypatch: pytest.MonkeyPatch, **options: int) -> FakeMsvcrt:
        fake = FakeMsvcrt(**options)
        monkeypatch.setitem(sys.modules, "msvcrt", typing.cast("types.ModuleType", fake))
        return fake

    def test_it_is_tried_for_until_the_owner_lets_go(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Longer than the ten tries of the call that waits by itself
        fake = self.install(monkeypatch, refusals=15)
        # The byte that is locked and unlocked has to be the same whatever the file holds
        (tmp_path / cache_lock.LOCK_FILE_NAME).write_bytes(b"content")
        with lock_cache_directory(directory=tmp_path, platform="win32"):
            assert fake.is_locked
        assert not fake.is_locked
        assert fake.calls == [(fake.LK_NBLCK, 0, 1)] * 16 + [(fake.LK_UNLCK, 0, 1)]

    def test_an_exception_inside_releases_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self.install(monkeypatch)
        with (
            pytest.raises(RuntimeError, match="inside"),
            lock_cache_directory(directory=tmp_path, platform="win32"),
        ):
            raise RuntimeError("inside")
        assert not fake.is_locked

    @pytest.mark.parametrize(
        ("error", "expected"), [(errno.EACCES, TimeoutError), (errno.EBADF, OSError)]
    )
    def test_a_lock_that_is_not_to_be_had_is_an_error(
        self,
        error: int,
        expected: type[OSError],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = self.install(monkeypatch, refusals=10**9, error=error)
        monkeypatch.setattr(cache_lock, "WINDOWS_LOCK_TIMEOUT", 0.05)
        with (
            pytest.raises(expected),
            lock_cache_directory(directory=tmp_path, platform="win32"),
        ):
            raise AssertionError("not locked")
        assert (len(fake.calls) > 1) == (error == errno.EACCES)

    def test_saves_and_loads_hold_it_and_may_be_nested(
        self, tmp_path: Path, unpatched_save, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self.install(monkeypatch)
        during: list[bool] = []

        def load(self: typing.Any, key: typing.Any) -> typing.Any:
            during.append(fake.is_locked)
            if key == "outer":
                return self.load("inner")
            return key

        monkeypatch.setattr(caching.IndexDataCacheFile, "load", load)
        assert install_numba_cache_lock(platform="win32")
        file = caching.IndexDataCacheFile(
            cache_path=str(tmp_path), filename_base="kernel", source_stamp=1
        )
        file.save("key", "data")
        assert len(fake.calls) == 2
        assert file.load("outer") == "inner"
        assert during == [True, True]
        assert len(fake.calls) == 4
        assert not fake.is_locked

    def test_a_load_goes_on_without_a_lock_and_a_save_does_not(
        self, tmp_path: Path, unpatched_save, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        file = caching.IndexDataCacheFile(
            cache_path=str(tmp_path), filename_base="kernel", source_stamp=1
        )
        file.save("old", "data")
        self.install(monkeypatch, refusals=10**9, error=errno.EBADF)
        assert install_numba_cache_lock(platform="win32")
        file.save("new", "data")
        assert (file.load("old"), file.load("new")) == ("data", None)


class TestInstallNumbaCacheLock:
    """The patch goes on once, and only on the numba it is meant for."""

    def test_installing_twice_wraps_the_save_once(self, unpatched_save) -> None:
        assert install_numba_cache_lock()
        wrapped = caching.IndexDataCacheFile.save
        assert install_numba_cache_lock()
        assert caching.IndexDataCacheFile.save is wrapped
        assert wrapped is not unpatched_save

    @pytest.mark.parametrize("version", ["0.62.1", "1.0.0", "unknown"])
    def test_another_numba_version_is_left_alone_with_a_warning(
        self,
        version: str,
        unpatched_save,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(numba, "__version__", version)
        with caplog.at_level(logging.WARNING):
            assert not install_numba_cache_lock()
        assert caching.IndexDataCacheFile.save is unpatched_save
        assert version in caplog.text

    def test_only_windows_locks_the_loads(self, unpatched_save) -> None:
        load = caching.IndexDataCacheFile.load
        assert install_numba_cache_lock(platform="darwin")
        assert caching.IndexDataCacheFile.load is load

    @pytest.mark.parametrize("missing", ["class", "method", "argument"])
    def test_a_numba_without_the_expected_class_is_left_alone_with_a_warning(
        self,
        missing: str,
        unpatched_save,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        if missing == "class":
            monkeypatch.delattr(caching, "IndexDataCacheFile")
        elif missing == "method":
            monkeypatch.delattr(caching.IndexDataCacheFile, "save")
        else:
            monkeypatch.setattr(caching.IndexDataCacheFile, "save", lambda self, entry: None)
        with caplog.at_level(logging.WARNING):
            assert not install_numba_cache_lock()
        assert "not locked" in caplog.text


class TestCachingWithTheLock:
    def test_versions_compiled_at_the_same_time_are_both_cached_and_right(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
        (tmp_path / "toy_kernel.py").write_text(KERNEL_SOURCE)
        codes = run_together(target=compile_kernel, arguments=[(tmp_path, 3), (tmp_path, 3.5)])
        assert codes == [0, 0]
        assert run_together(target=load_both_kernels, arguments=[(tmp_path,)]) == [0]
