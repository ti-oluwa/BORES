"""A run gives the same answer however many threads the kernels use."""

import numba
import numpy as np
import pytest

from tests.solvers.factories import make_tiny_case

make_fresh_case = make_tiny_case.__wrapped__

pytestmark = pytest.mark.integration


def run_final_fields(*, threads: int) -> dict[str, np.ndarray]:
    previous = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        case, _, _ = make_fresh_case(name="three_phase")
        *_, last = case.run(yield_states=True)
    finally:
        numba.set_num_threads(previous)
    reservoir = last.state.reservoir
    return {
        name: np.array(getattr(reservoir, name))
        for name in ("pressure", "water_saturation", "gas_saturation", "oil_saturation")
    }


class TestThreadDeterminism:
    @pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 2, reason="needs two threads")
    @pytest.mark.parametrize("name", ["pressure", "water_saturation", "gas_saturation"])
    def test_one_thread_and_many_threads_agree(self, name: str) -> None:
        single = run_final_fields(threads=1)
        many = run_final_fields(threads=numba.config.NUMBA_NUM_THREADS)
        np.testing.assert_allclose(many[name], single[name], rtol=1e-9, atol=1e-12)

    def test_running_twice_gives_identical_fields(self) -> None:
        first = run_final_fields(threads=numba.config.NUMBA_NUM_THREADS)
        second = run_final_fields(threads=numba.config.NUMBA_NUM_THREADS)
        for name, values in first.items():
            np.testing.assert_array_equal(values, second[name])
