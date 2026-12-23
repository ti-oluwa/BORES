"""Tests for `bores.simulation.ensemble.executors.numba_cache`."""

import importlib
import logging
import multiprocessing
import os
import sys
import typing
from multiprocessing.synchronize import Barrier
from pathlib import Path

import numba
import pytest
from numba.core import caching

from bores.simulation.ensemble.executors.numba_cache import (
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
    """Numba's own save method, put back after the test."""
    save = caching.IndexDataCacheFile.save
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
