"""Tests for `bores.simulation.ensemble.executors.cache_lock`."""

import errno
import hashlib
import importlib
import logging
import multiprocessing
import os
import stat
import sys
import types
import typing
from multiprocessing.synchronize import Barrier
from pathlib import Path

import numba
import pytest
from numba.core import caching

from bores.filesystem.locks import FileLock
from bores.simulation.ensemble.executors import cache_lock
from bores.simulation.ensemble.executors.cache_lock import (
    find_cache_directory_problem,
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
    """
    Numba's own save and load methods, put back after the test. A process executor that an
    earlier test started has already wrapped them, so the wrappers are taken off first.
    """

    def unwrap(function: typing.Callable[..., typing.Any]) -> typing.Callable[..., typing.Any]:
        while getattr(function, cache_lock._INSTALLED_MARK, False):
            function = function.__wrapped__  # type: ignore[attr-defined]
        return function

    save = unwrap(caching.IndexDataCacheFile.save)
    monkeypatch.setattr(
        caching.IndexDataCacheFile, "load", unwrap(caching.IndexDataCacheFile.load)
    )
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
            (private,) = tmp_path.iterdir()
            assert [path.suffix for path in private.iterdir()] == [".lock"]
            if sys.platform != "win32":
                assert stat.S_IMODE(private.stat().st_mode) == 0o700

    @pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX links")
    @pytest.mark.parametrize("plant", ["link to a file", "link to a directory", "foreign mode"])
    def test_a_fallback_that_was_planted_is_not_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str
    ) -> None:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        victim = tmp_path / "victim"
        victim.write_text("keep")
        private = tmp_path / f"bores-{os.getuid()}"
        if plant == "link to a directory":
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            private.symlink_to(elsewhere)
        elif plant == "foreign mode":
            private.mkdir(mode=0o777)
            private.chmod(0o777)
        else:
            private.mkdir(mode=0o700)
            key = hashlib.sha256(str((tmp_path / "missing").resolve()).encode()).hexdigest()[:16]
            (private / f"numba-cache-{key}.lock").symlink_to(victim)
        with (
            pytest.raises(OSError),
            lock_cache_directory(directory=tmp_path / "missing"),
        ):
            raise AssertionError("not locked")
        assert victim.read_text() == "keep"

    @pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX locks")
    def test_a_lock_that_is_held_is_given_up_after_the_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cache_lock, "LOCK_TIMEOUT", 0.2)
        with lock_cache_directory(directory=tmp_path):
            with (
                pytest.raises(TimeoutError),
                lock_cache_directory(directory=tmp_path),
            ):
                raise AssertionError("not locked")
        with lock_cache_directory(directory=tmp_path):
            pass


@pytest.mark.skipif(sys.platform == "win32", reason="needs owners and modes")
class TestFindCacheDirectoryProblem:
    """A cache directory that others can write to is named, one that only its user can is not."""

    @pytest.mark.parametrize(
        ("mode", "user_id", "group_ids", "problem"),
        [
            (0o700, None, None, None),
            (0o755, None, None, None),
            (0o777, None, None, "everybody"),
            (0o770, None, [os.getgid()], None),
            (0o770, None, [], None),
            (0o700, os.getuid() + 1, None, "belongs to"),
        ],
        ids=["private", "readable", "world", "own group", "own group, none listed", "foreign"],
    )
    def test_the_directory_is_judged_by_owner_and_mode(
        self,
        tmp_path: Path,
        mode: int,
        user_id: int | None,
        group_ids: list[int] | None,
        problem: str | None,
    ) -> None:
        directory = tmp_path / "cache"
        directory.mkdir()
        directory.chmod(mode)
        found = find_cache_directory_problem(
            directory=directory, user_id=user_id, group_ids=group_ids
        )
        assert (found is None) if problem is None else (problem in (found or ""))

    def test_a_group_writable_directory_of_another_group_is_named(self, tmp_path: Path) -> None:
        directory = tmp_path / "cache"
        directory.mkdir()
        directory.chmod(0o770)
        found = find_cache_directory_problem(directory=directory, group_ids=[os.getgid() + 1000])
        own_group = directory.stat().st_gid == os.getgid()
        assert (found is None) if own_group else ("group" in (found or ""))

    def test_a_missing_directory_and_windows_have_no_problem(self, tmp_path: Path) -> None:
        assert find_cache_directory_problem(directory=tmp_path / "missing") is None
        assert find_cache_directory_problem(directory=tmp_path, platform="win32") is None

    def test_the_warning_is_logged_once_for_a_directory_open_to_others(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        unpatched_save,
    ) -> None:
        tmp_path.chmod(0o777)
        monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(cache_lock, "_warned_directories", set())
        with caplog.at_level(logging.WARNING, logger=cache_lock.logger.name):
            install_numba_cache_lock()
            install_numba_cache_lock()
        assert [record.getMessage().count("cannot be trusted") for record in caplog.records] == [1]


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
        release = FileLock.release

        def release_and_unlock(lock: FileLock) -> None:
            # Windows lets go of a locked byte when its file is closed, which the stand-in cannot
            # see, so the unlock is made where the file is closed
            file = lock._file
            if file is not None:
                file.seek(0)
                fake.locking(file.fileno(), fake.LK_UNLCK, 1)
            release(lock)

        monkeypatch.setattr(FileLock, "release", release_and_unlock)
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
        monkeypatch.setattr(cache_lock, "LOCK_TIMEOUT", 0.05)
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
