"""Tests for `bores.solvers.linear.preconditioners.ilu`."""

import numpy as np
import pytest

from bores.solvers.linear import dense
from bores.solvers.linear.preconditioners import ilu
from bores.solvers.linear.workspace import LinearWorkspace
from tests.solvers.linear.factories import (
    BlockMatrix,
    make_grid_matrix,
    make_right_hand_side,
    make_tridiagonal_matrix,
    reference_block_ilu0,
)

SIZES = pytest.mark.parametrize("size", dense.BLOCK_SIZES)


def factor_and_apply(
    *,
    workspace: LinearWorkspace,
    matrix: BlockMatrix,
    rhs: np.ndarray,
    domains: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Factors the matrix with the kernels and applies the factorization to a vector."""
    factors = np.zeros_like(matrix.values)
    inverses = np.zeros_like(workspace.inverses)
    scratch = np.zeros((domains.shape[0] - 1, matrix.size))
    failures = np.full(domains.shape[0] - 1, -1, dtype=np.int32)
    ilu.factorize_ilu0(
        block=workspace.block,
        indptr=workspace.indptr,
        indices=workspace.indices,
        values=matrix.values,
        diagonal_slots=workspace.diagonal_slots,
        factors=factors,
        inverses=inverses,
        markers=np.zeros(workspace.n_rows, dtype=np.int32),
        scratch=scratch,
        domains=domains,
        failures=failures,
    )
    out = np.zeros_like(rhs)
    ilu.apply_ilu0(
        block=workspace.block,
        indptr=workspace.indptr,
        indices=workspace.indices,
        factors=factors,
        inverses=inverses,
        rhs=rhs,
        out=out,
        scratch=scratch,
        domains=domains,
    )
    return out, failures


class TestBlockIlu0:
    """The incomplete factorization and its sweeps."""

    @SIZES
    def test_it_is_exact_on_a_block_tridiagonal_matrix(self, size: int) -> None:
        matrix = make_tridiagonal_matrix(rows=40, size=size, seed=size)
        workspace = matrix.make_workspace()
        rhs = make_right_hand_side(matrix=matrix)

        out, failures = factor_and_apply(
            workspace=workspace,
            matrix=matrix,
            rhs=rhs,
            domains=ilu.build_single_domain(n_rows=workspace.n_rows),
        )

        np.testing.assert_allclose(matrix.to_scipy() @ out, rhs, rtol=1e-9, atol=1e-10)
        assert np.all(failures == -1)

    @SIZES
    def test_it_equals_a_dense_block_ilu0_on_a_grid_pattern(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(4, 3, 3), size=size, seed=size + 10)
        workspace = matrix.make_workspace()
        rhs = make_right_hand_side(matrix=matrix, seed=2)

        out, _ = factor_and_apply(
            workspace=workspace,
            matrix=matrix,
            rhs=rhs,
            domains=ilu.build_single_domain(n_rows=workspace.n_rows),
        )

        np.testing.assert_allclose(
            out, reference_block_ilu0(matrix=matrix)(rhs), rtol=1e-10, atol=1e-12
        )

    @SIZES
    def test_domains_are_factored_as_matrices_of_their_own(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(4, 3, 3), size=size, seed=size + 20)
        workspace = matrix.make_workspace()
        rhs = make_right_hand_side(matrix=matrix, seed=3)
        domains = np.array([0, 12, 25, workspace.n_rows], dtype=np.int32)

        out, _ = factor_and_apply(workspace=workspace, matrix=matrix, rhs=rhs, domains=domains)

        np.testing.assert_allclose(
            out, reference_block_ilu0(matrix=matrix, domains=domains)(rhs), rtol=1e-10, atol=1e-12
        )

    def test_a_singular_diagonal_block_is_reported_and_does_not_stop_the_factorization(
        self,
    ) -> None:
        matrix = make_grid_matrix(shape=(3, 3, 2), size=3, seed=4)
        workspace = matrix.make_workspace()
        values = matrix.values.copy()
        values[workspace.indptr[7] : workspace.indptr[8]] = 0.0
        broken = BlockMatrix(
            indptr=matrix.indptr, indices=matrix.indices, values=values, size=matrix.size
        )

        out, failures = factor_and_apply(
            workspace=workspace,
            matrix=broken,
            rhs=make_right_hand_side(matrix=matrix),
            domains=ilu.build_single_domain(n_rows=workspace.n_rows),
        )

        assert failures[0] >= 0
        assert np.all(np.isfinite(out))
