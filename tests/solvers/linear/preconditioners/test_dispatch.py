"""Tests for `bores.solvers.linear.preconditioners.dispatch`."""

import numpy as np
import pytest

from bores.solvers.linear import dense
from bores.solvers.linear.preconditioners.data import KINDS
from tests.solvers.linear.factories import make_grid_matrix, make_operator

NAMES = pytest.mark.parametrize("name", sorted(KINDS))
SIZES = pytest.mark.parametrize("size", dense.BLOCK_SIZES)


class TestLinearity:
    """A preconditioner is a fixed linear operator, which the Krylov methods need."""

    @SIZES
    @NAMES
    def test_it_is_linear(self, size: int, name: str) -> None:
        matrix = make_grid_matrix(shape=(8, 6, 3), size=size, seed=size)
        _, _, _, apply = make_operator(matrix=matrix, name=name)
        generator = np.random.default_rng(1)
        n = (matrix.indptr.shape[0] - 1) * size
        first, second = generator.standard_normal((2, n))

        np.testing.assert_allclose(
            apply(1.5 * first - 0.5 * second),
            1.5 * apply(first) - 0.5 * apply(second),
            rtol=1e-9,
            atol=1e-11,
        )
