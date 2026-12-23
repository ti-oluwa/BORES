"""Tests for `bores.simulation.ensemble.resources.threads`."""

import importlib
import multiprocessing
import os
import sys
import typing
from multiprocessing.connection import Connection

import numba
import numpy as np
import psutil
import pytest
from numba.np.ufunc import parallel

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.threads import (
    set_numba_thread_count,
    thread_budget_environment,
)
from bores.types import Integer

POOL_SIZE = numba.config.NUMBA_NUM_THREADS  # type: ignore[attr-defined]
"""Threads numba starts with in this process."""

IS_WINDOWS_VENV = sys.platform == "win32" and sys.prefix != sys.base_prefix
"""Whether Python starts a process from `os.environ`, so that it does not get numba's pool size."""


@numba.njit(parallel=True)
def count_threads(iterations: Integer) -> Integer:
    """How many threads the iterations of a parallel loop ran on."""
    seen = np.zeros(iterations, dtype=np.int64)
    for index in numba.prange(iterations):
        total = 0.0
        for value in range(20_000):
            total += np.sqrt(value + index)
        seen[index] = numba.get_thread_id() if total >= 0.0 else -1
    return np.unique(seen).size


def report_threads(*, outbox: Connection, thread_count: Integer) -> None:
    """What a worker does before its first member, then one kernel. The target of a process."""
    process = psutil.Process()
    before = process.num_threads()
    count = set_numba_thread_count(thread_count=thread_count)
    used = count_threads(2_000)
    outbox.send({
        "pool": POOL_SIZE,
        "count": count,
        "used": used,
        "layer": numba.threading_layer(),
        "started": process.num_threads() - before,
    })


def start_and_report(*, thread_count: Integer) -> dict[str, typing.Any]:
    """Runs `report_threads` in a process started as a worker is."""
    context = multiprocessing.get_context("spawn")
    inbox, outbox = context.Pipe(duplex=False)
    process = context.Process(
        target=report_threads, kwargs={"outbox": outbox, "thread_count": thread_count}
    )
    with thread_budget_environment(thread_count=thread_count):
        process.start()
    outbox.close()
    try:
        return inbox.recv()
    finally:
        process.join()
        inbox.close()


def can_load(layer: str) -> bool:
    """Whether numba can use a threading layer on this machine."""
    try:
        if layer == "tbb":
            parallel._check_tbb_version_compatible()
        importlib.import_module(f"numba.np.ufunc.{layer}pool")
    except ImportError:
        return False
    return True


class TestThreadBudgetEnvironment:
    """The BLAS and OpenMP variables are set around a start and restored."""

    def test_variables_are_set_inside_and_restored_after(self) -> None:
        environment = {"OMP_NUM_THREADS": "9", "KEEP": "1"}
        with thread_budget_environment(thread_count=3, environment=environment):
            assert environment["OMP_NUM_THREADS"] == "3"
            assert environment["OPENBLAS_NUM_THREADS"] == "3"
            assert environment["MKL_NUM_THREADS"] == "3"
        assert environment == {"OMP_NUM_THREADS": "9", "KEEP": "1"}

    def test_variables_are_restored_after_an_error(self) -> None:
        environment: dict[str, str] = {}
        with pytest.raises(RuntimeError):
            with thread_budget_environment(thread_count=2, environment=environment):
                raise RuntimeError("start failed")
        assert environment == {}

    def test_numba_threads_are_never_touched(self) -> None:
        environment: dict[str, str] = {}
        with thread_budget_environment(thread_count=2, environment=environment):
            assert "NUMBA_NUM_THREADS" not in environment

    @pytest.mark.parametrize("own", [None, "3"])
    def test_only_new_processes_see_the_numba_pool(
        self, monkeypatch: pytest.MonkeyPatch, own: str | None
    ) -> None:
        # What a new process inherits, which `os.environ` does not show
        inherited: dict[str, str] = {}
        monkeypatch.setattr(os, "putenv", inherited.__setitem__)
        monkeypatch.setattr(os, "unsetenv", inherited.pop)
        monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 3)
        if own is not None:
            monkeypatch.setitem(os.environ, "NUMBA_NUM_THREADS", own)
        else:
            monkeypatch.delitem(os.environ, "NUMBA_NUM_THREADS", raising=False)

        with thread_budget_environment(thread_count=2):
            assert inherited["NUMBA_NUM_THREADS"] == "2"
            assert os.environ.get("NUMBA_NUM_THREADS") == own
        assert inherited.get("NUMBA_NUM_THREADS") == own
        with thread_budget_environment(thread_count=8):
            assert inherited["NUMBA_NUM_THREADS"] == "3"

    def test_the_real_environment_is_used_by_default(self) -> None:
        before = os.environ.get("OMP_NUM_THREADS")
        with thread_budget_environment(thread_count=2):
            assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ.get("OMP_NUM_THREADS") == before

    def test_a_thread_count_below_one_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            with thread_budget_environment(thread_count=0, environment={}):
                pass


class TestSetNumbaThreadCount:
    """A worker can lower numba's threads but not raise them past its start-up count."""

    def test_the_count_is_clamped_and_applied(self) -> None:
        before = numba.get_num_threads()
        try:
            assert set_numba_thread_count(thread_count=1) == 1
            assert numba.get_num_threads() == 1
            assert set_numba_thread_count(thread_count=10**6) == POOL_SIZE
        finally:
            numba.set_num_threads(before)


@pytest.mark.slow
@pytest.mark.skipif(POOL_SIZE < 3, reason="needs three cores")
class TestThreadingLayers:
    """A worker keeps to its threads whichever threading layer numba uses."""

    @pytest.mark.parametrize("layer", ["tbb", "omp", "workqueue"])
    @pytest.mark.parametrize("thread_count", [1, 2])
    def test_a_kernel_of_a_worker_uses_no_more_than_its_threads(
        self, monkeypatch: pytest.MonkeyPatch, layer: str, thread_count: Integer
    ) -> None:
        if layer != "workqueue" and not can_load(layer):
            pytest.skip(f"numba cannot load {layer} here")
        monkeypatch.setenv("NUMBA_THREADING_LAYER", layer)
        report = start_and_report(thread_count=thread_count)
        assert report["layer"] == layer
        assert report["count"] == thread_count
        assert report["used"] <= thread_count
        if not IS_WINDOWS_VENV:
            assert report["pool"] == thread_count
            # `tbb` starts a thread per core whatever the pool, and those it does not use sleep
            if layer != "tbb":
                assert report["started"] <= thread_count
