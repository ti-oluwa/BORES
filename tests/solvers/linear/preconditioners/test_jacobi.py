"""Tests for `bores.solvers.linear.preconditioners.jacobi`."""

import numpy as np
import pytest

from bores.solvers.linear import dense
from bores.solvers.linear.preconditioners import jacobi
from tests.solvers.linear.factories import make_grid_matrix, random_blocks

SIZES = pytest.mark.parametrize("size", (1, 2, 3, 4, 5))


class TestDiagonalInverses:
    """The inverted diagonal blocks and the block Jacobi product."""

    @SIZES
    def test_the_inverted_diagonal_times_the_diagonal_is_the_identity(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=size, seed=6)
        workspace = matrix.make_workspace()

        jacobi.invert_diagonals(
            block=workspace.block,
            values=matrix.values,
            diagonal_slots=workspace.diagonal_slots,
            inverses=workspace.inverses,
            ranges=workspace.ranges,
            failures=workspace.failures,
            pivots=np.zeros((workspace.ranges.shape[0] - 1, size)),
        )

        product = workspace.inverses @ matrix.values[workspace.diagonal_slots]
        np.testing.assert_allclose(
            product, np.broadcast_to(np.eye(size), product.shape), atol=1e-10
        )
        assert np.all(workspace.failures == -1)

    def test_a_singular_diagonal_block_is_reported_by_its_row(self) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3, seed=7)
        workspace = matrix.make_workspace()
        values = matrix.values.copy()
        values[workspace.diagonal_slots[5]] = 0.0

        jacobi.invert_diagonals(
            block=workspace.block,
            values=values,
            diagonal_slots=workspace.diagonal_slots,
            inverses=workspace.inverses,
            ranges=workspace.ranges,
            failures=workspace.failures,
            pivots=np.zeros((workspace.ranges.shape[0] - 1, 3)),
        )

        assert workspace.failures[0] == 5
        np.testing.assert_array_equal(workspace.inverses[5], np.eye(3))

    @SIZES
    def test_block_jacobi_solves_a_block_diagonal_system(self, size: int) -> None:
        count = 40
        blocks = random_blocks(count=count, size=size, seed=8)
        inverses = np.linalg.inv(blocks)
        rhs = np.random.default_rng(9).standard_normal(count * size)
        out = np.zeros_like(rhs)

        jacobi.multiply_by_inverse_diagonals(
            block=dense.get_block_tag(size=size),
            inverses=inverses,
            rhs=rhs,
            out=out,
            ranges=np.array([0, count], dtype=np.int32),
        )

        expected = np.linalg.solve(
            np.block([
                [blocks[i] if i == j else np.zeros((size, size)) for j in range(count)]
                for i in range(count)
            ]),
            rhs,
        )
        np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)
