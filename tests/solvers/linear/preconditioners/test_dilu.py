"""Tests for `bores.solvers.linear.preconditioners.dilu`."""

import numpy as np
import pytest
from scipy import sparse

from bores.solvers.linear import status
from bores.solvers.linear.border import EMPTY_BORDER
from bores.solvers.linear.krylov.dispatch import DEFAULT_PARAMETERS, krylov_solve
from bores.solvers.linear.preconditioners import dilu, ilu
from bores.solvers.linear.preconditioners.data import get_preconditioner_parameters
from bores.solvers.linear.preconditioners.dispatch import setup_preconditioner
from tests.solvers.linear.factories import (
    BlockMatrix,
    make_grid_matrix,
    make_right_hand_side,
)

SIZES = pytest.mark.parametrize("size", (1, 2, 3, 4))


def apply(*, matrix: BlockMatrix, rhs: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """Factors the matrix with the DILU kernels and applies the factorization to a vector."""
    workspace = matrix.make_workspace()
    count = domains.shape[0] - 1
    inverses = np.zeros_like(workspace.inverses)
    scratch = np.zeros((count, matrix.size))
    failures = np.full(count, -1, dtype=np.int32)
    dilu.factorize_dilu(
        block=workspace.block,
        indptr=workspace.indptr,
        indices=workspace.indices,
        values=matrix.values,
        diagonal_slots=workspace.diagonal_slots,
        inverses=inverses,
        pivot_blocks=np.zeros((count, 2, matrix.size, matrix.size)),
        scratch=scratch,
        domains=domains,
        failures=failures,
    )
    assert np.all(failures == -1)
    out = np.zeros_like(rhs)
    dilu.apply_dilu(
        block=workspace.block,
        indptr=workspace.indptr,
        indices=workspace.indices,
        values=matrix.values,
        inverses=inverses,
        rhs=rhs,
        out=out,
        scratch=scratch,
        domains=domains,
    )
    return out


def make_coupled_matrix(*, size: int) -> BlockMatrix:
    """A grid matrix with couplings between cells two apart, so that neighbours of a row are
    neighbours of each other."""
    grid = make_grid_matrix(shape=(12, 1, 1), size=size, seed=size)
    dense = grid.to_scipy().toarray()
    for row in range(10):
        dense[row * size, (row + 2) * size] = -0.3
        dense[(row + 2) * size, row * size] = -0.2

    pattern = np.abs(dense).reshape(12, size, 12, size).max(axis=(1, 3)) > 0.0
    structure = sparse.csr_array(pattern)
    values = np.array([
        dense[row * size : (row + 1) * size, column * size : (column + 1) * size]
        for row in range(12)
        for column in structure.indices[structure.indptr[row] : structure.indptr[row + 1]]
    ])
    return BlockMatrix(
        indptr=structure.indptr.astype(np.int32),
        indices=structure.indices.astype(np.int32),
        values=values,
        size=size,
    )


def reference_dilu(*, matrix: BlockMatrix, rhs: np.ndarray) -> np.ndarray:
    """`((D + L) D^-1 (D + U))^-1 rhs` with dense blocks."""
    size = matrix.size
    dense = matrix.to_scipy().toarray()
    n = dense.shape[0] // size

    def block(row: int, column: int) -> np.ndarray:
        return dense[row * size : (row + 1) * size, column * size : (column + 1) * size]

    diagonals: list[np.ndarray] = []
    lower_and_diagonal = np.zeros_like(dense)
    upper = np.zeros_like(dense)
    inverse_diagonal = np.zeros_like(dense)
    for row in range(n):
        value = block(row, row).copy()
        for column in range(row):
            value -= block(row, column) @ np.linalg.inv(diagonals[column]) @ block(column, row)

        diagonals.append(value)
        here = slice(row * size, (row + 1) * size)
        inverse_diagonal[here, here] = np.linalg.inv(value)
        lower_and_diagonal[here, : row * size] = dense[here, : row * size]
        lower_and_diagonal[here, here] = value
        upper[here, (row + 1) * size :] = dense[here, (row + 1) * size :]

    product = lower_and_diagonal @ (np.eye(dense.shape[0]) + inverse_diagonal @ upper)
    return np.linalg.solve(product, rhs)


class TestBlockDilu:
    """The diagonal incomplete factorization and its sweeps."""

    @SIZES
    def test_it_equals_the_dense_formula(self, size: int) -> None:
        matrix = make_coupled_matrix(size=size)
        rhs = make_right_hand_side(matrix=matrix)

        out = apply(matrix=matrix, rhs=rhs, domains=ilu.build_single_domain(n_rows=12))

        np.testing.assert_allclose(out, reference_dilu(matrix=matrix, rhs=rhs), rtol=1e-9)

    def test_it_is_ilu0_where_no_neighbours_of_a_row_touch(self) -> None:
        matrix = make_grid_matrix(shape=(4, 3, 3), size=3, seed=5)
        rhs = make_right_hand_side(matrix=matrix)
        workspace = matrix.make_workspace()
        data_matrix = workspace.get_matrix(values=matrix.values)
        factored = setup_preconditioner(
            workspace=workspace, matrix=data_matrix, name="block_ilu0"
        ).data
        expected = np.zeros_like(rhs)
        ilu.apply_ilu0(
            block=workspace.block,
            indptr=workspace.indptr,
            indices=workspace.indices,
            factors=factored.factors,
            inverses=factored.ilu_inverses,
            rhs=rhs,
            out=expected,
            scratch=factored.scratch,
            domains=factored.domains,
            schedule=factored.schedule,
        )

        out = apply(matrix=matrix, rhs=rhs, domains=factored.domains)

        np.testing.assert_allclose(out, expected, rtol=1e-9)

    def test_a_coupling_between_domains_is_left_out(self) -> None:
        matrix = make_coupled_matrix(size=2)
        rhs = make_right_hand_side(matrix=matrix)

        split = apply(matrix=matrix, rhs=rhs, domains=np.array([0, 5, 12], dtype=np.int32))

        dense = matrix.to_scipy().toarray()
        dense[:10, 10:] = 0.0
        dense[10:, :10] = 0.0
        pattern = sparse.bsr_array(sparse.csr_array(dense), blocksize=(2, 2))
        pattern.sort_indices()
        cut = BlockMatrix(
            indptr=pattern.indptr.astype(np.int32),
            indices=pattern.indices.astype(np.int32),
            values=pattern.data,
            size=2,
        )
        np.testing.assert_allclose(split, reference_dilu(matrix=cut, rhs=rhs), rtol=1e-9)

    def test_cpr_with_it_solves_the_system(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=4, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace = matrix.make_workspace()
        data_matrix = workspace.get_matrix(values=matrix.values)
        setup = setup_preconditioner(
            workspace=workspace,
            matrix=data_matrix,
            name="cpr",
            parameters=get_preconditioner_parameters(second_stage="block_dilu"),
        )

        result = krylov_solve(
            workspace=workspace,
            matrix=data_matrix,
            data=setup.data,
            border=EMPTY_BORDER,
            rhs=rhs,
            solver="bicgstab",
            tolerance=1e-8,
            maximum_iterations=100,
            parameters=DEFAULT_PARAMETERS["bicgstab"],
        )

        assert setup.code == status.CONVERGED
        assert setup.data.factors.size == 0
        assert result.code == status.CONVERGED
        residual = np.linalg.norm(matrix.to_scipy() @ result.solution - rhs)
        assert residual <= 1e-7 * np.linalg.norm(rhs)
