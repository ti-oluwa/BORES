"""Tests for `bores.simulation.ensemble.resources.threads`."""

import os

import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.threads import (
    set_numba_thread_count,
    thread_budget_environment,
)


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
        import numba

        before = numba.get_num_threads()
        try:
            assert set_numba_thread_count(thread_count=1) == 1
            assert numba.get_num_threads() == 1
            assert set_numba_thread_count(thread_count=10**6) == numba.config.NUMBA_NUM_THREADS
        finally:
            numba.set_num_threads(before)
