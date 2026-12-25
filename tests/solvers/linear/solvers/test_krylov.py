"""Tests for `bores.solvers.linear.solvers.krylov`."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from bores.solvers.linear import dense, status
from bores.solvers.linear.border import LowRankTerm, build_border, build_empty_border
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.preconditioners.dispatch import (
    apply_preconditioner_to,
    setup_preconditioner,
)
from bores.solvers.linear.solvers.krylov import KrylovResult, solve_with_krylov
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from tests.solvers.linear.factories import (
    BlockMatrix,
    make_grid_matrix,
    make_right_hand_side,
)

SIZES = pytest.mark.parametrize("size", dense.BLOCK_SIZES)
SOLVERS = pytest.mark.parametrize("solver", ["bicgstab", "gmres"])
PRECONDITIONERS = pytest.mark.parametrize("name", ["block_jacobi", "block_ilu0"])


def prepare(
    *, matrix: BlockMatrix, name: str
) -> tuple[LinearWorkspace, MatrixData, PreconditionerData]:
    """The workspace of a matrix with a preconditioner set up."""
    workspace = matrix.make_workspace()
    data_matrix = workspace.get_matrix(values=matrix.values)
    result = setup_preconditioner(workspace=workspace, matrix=data_matrix, name=name)
    return workspace, data_matrix, result.data


def solve(
    *, matrix: BlockMatrix, rhs: np.ndarray, solver: str, name: str, tolerance: float = 1e-10
) -> KrylovResult:
    """Solves with the kernels, and copies the solution out of the workspace."""
    workspace, data_matrix, data = prepare(matrix=matrix, name=name)
    result = solve_with_krylov(
        workspace=workspace,
        matrix=data_matrix,
        data=data,
        border=build_empty_border(),
        rhs=rhs,
        solver=solver,
        tolerance=tolerance,
        maximum_iterations=200,
    )
    return result._replace(solution=result.solution.copy())


class TestKrylovSolve:
    """The solution of a system."""

    @SIZES
    @SOLVERS
    @PRECONDITIONERS
    def test_it_agrees_with_a_direct_solve(self, size: int, solver: str, name: str) -> None:
        matrix = make_grid_matrix(shape=(6, 5, 3), size=size, seed=size)
        rhs = make_right_hand_side(matrix=matrix)

        result = solve(matrix=matrix, rhs=rhs, solver=solver, name=name)

        expected = spsolve(matrix.to_scipy().tocsc(), rhs)
        assert result.code == status.CONVERGED
        np.testing.assert_allclose(result.solution, expected, rtol=1e-7, atol=1e-9)

    @SOLVERS
    def test_the_residual_it_reports_is_the_true_one(self, solver: str) -> None:
        matrix = make_grid_matrix(shape=(6, 5, 3), size=3, seed=5)
        rhs = make_right_hand_side(matrix=matrix)

        result = solve(matrix=matrix, rhs=rhs, solver=solver, name="block_ilu0", tolerance=1e-6)

        true = np.linalg.norm(matrix.to_scipy() @ result.solution - rhs) / np.linalg.norm(rhs)
        assert result.residual == pytest.approx(true, rel=1e-6)
        assert true <= 1e-6

    @SOLVERS
    def test_a_zero_right_hand_side_gives_zero_in_no_iterations(self, solver: str) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3)

        result = solve(
            matrix=matrix, rhs=np.zeros(matrix.size * 32), solver=solver, name="block_ilu0"
        )

        assert result.code == status.CONVERGED
        assert result.iterations == 0
        assert not np.any(result.solution)

    @SOLVERS
    def test_a_right_hand_side_that_is_not_finite_is_a_code(self, solver: str) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3)
        rhs = make_right_hand_side(matrix=matrix)
        rhs[3] = np.nan

        result = solve(matrix=matrix, rhs=rhs, solver=solver, name="block_ilu0")

        assert result.code == status.NON_FINITE_RHS

    @SOLVERS
    def test_the_iteration_limit_is_a_code_with_the_residual_reached(self, solver: str) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=6, heterogeneity=1.5)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_jacobi")

        result = solve_with_krylov(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=build_empty_border(),
            rhs=rhs,
            solver=solver,
            tolerance=1e-12,
            maximum_iterations=2,
        )

        assert result.code == status.ITERATION_LIMIT
        assert 0.0 < result.residual < 1.0

    def test_ilu_needs_fewer_iterations_than_jacobi(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=7, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)

        jacobi = solve(matrix=matrix, rhs=rhs, solver="bicgstab", name="block_jacobi")
        factored = solve(matrix=matrix, rhs=rhs, solver="bicgstab", name="block_ilu0")

        assert factored.iterations < jacobi.iterations

    @SOLVERS
    def test_the_solution_is_the_same_bits_on_any_number_of_threads(self, solver: str) -> None:
        import numba

        matrix = make_grid_matrix(shape=(20, 20, 8), size=3, seed=8)
        rhs = make_right_hand_side(matrix=matrix)
        kept = numba.get_num_threads()
        solutions = []
        try:
            for threads in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
                numba.set_num_threads(threads)
                solutions.append(
                    solve(matrix=matrix, rhs=rhs, solver=solver, name="block_ilu0").solution
                )
        finally:
            numba.set_num_threads(kept)

        np.testing.assert_array_equal(solutions[0], solutions[1])


def make_shift_matrix(*, rows: int) -> BlockMatrix:
    """A cyclic shift, with explicit zero diagonal blocks so the pattern has a diagonal."""
    index = np.arange(rows)
    matrix = sparse.coo_array(
        (
            np.concatenate([np.zeros(rows), np.ones(rows)]),
            (np.concatenate([index, index]), np.concatenate([index, (index + 1) % rows])),
        ),
        shape=(rows, rows),
    ).tocsr()
    matrix.sort_indices()
    values = matrix.data.reshape(-1, 1, 1).copy()
    return BlockMatrix(
        indptr=matrix.indptr.astype(np.int32),
        indices=matrix.indices.astype(np.int32),
        values=values,
        size=1,
    )


class TestFailureCodes:
    """Systems a method cannot solve end in a code."""

    def test_gmres_that_makes_no_progress_stagnates(self) -> None:
        matrix = make_shift_matrix(rows=200)
        rhs = np.zeros(200)
        rhs[0] = 1.0

        result = solve(matrix=matrix, rhs=rhs, solver="gmres", name="block_jacobi")

        assert result.code == status.STAGNATED

    def test_bicgstab_that_keeps_breaking_down_gives_up_with_a_code(self) -> None:
        matrix = BlockMatrix(
            indptr=np.array([0, 2, 4], dtype=np.int32),
            indices=np.array([0, 1, 0, 1], dtype=np.int32),
            values=np.array([0.0, 1.0, -1.0, 0.0]).reshape(-1, 1, 1),
            size=1,
        )

        result = solve(
            matrix=matrix, rhs=np.array([1.0, 0.0]), solver="bicgstab", name="block_jacobi"
        )

        assert result.code == status.BREAKDOWN
        assert result.notices & status.NOTICE_RESTARTED

    def test_gmres_solves_the_system_bicgstab_breaks_down_on(self) -> None:
        matrix = BlockMatrix(
            indptr=np.array([0, 2, 4], dtype=np.int32),
            indices=np.array([0, 1, 0, 1], dtype=np.int32),
            values=np.array([0.0, 1.0, -1.0, 0.0]).reshape(-1, 1, 1),
            size=1,
        )

        result = solve(
            matrix=matrix, rhs=np.array([1.0, 0.0]), solver="gmres", name="block_jacobi"
        )

        assert result.code == status.CONVERGED
        np.testing.assert_allclose(result.solution, [0.0, 1.0], atol=1e-10)


class TestLowRankTerm:
    """A low-rank term added to the matrix."""

    @SOLVERS
    @PRECONDITIONERS
    def test_the_solution_is_that_of_the_matrix_with_the_term(
        self, solver: str, name: str
    ) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=3, seed=9)
        workspace, data_matrix, data = prepare(matrix=matrix, name=name)
        n = workspace.n_unknowns
        generator = np.random.default_rng(10)
        u = sparse.csr_array(generator.standard_normal((n, 2)) * (generator.random((n, 2)) < 0.2))
        v = sparse.csr_array(generator.standard_normal((n, 2)) * (generator.random((n, 2)) < 0.2))
        rates = np.array([0.7, 1.3])
        border = build_border(
            term=LowRankTerm(u=u, v=v, rate_derivatives=rates),
            size=n,
            apply_preconditioner=lambda rhs, out: apply_preconditioner_to(
                workspace=workspace,
                matrix=data_matrix,
                data=data,
                border=build_empty_border(),
                rhs=rhs,
                out=out,
            ),
        )
        assert border is not None
        rhs = make_right_hand_side(matrix=matrix)

        result = solve_with_krylov(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=border,
            rhs=rhs,
            solver=solver,
            tolerance=1e-10,
            maximum_iterations=200,
        )

        full = matrix.to_scipy().toarray() + u.toarray() @ np.diag(rates) @ v.toarray().T
        np.testing.assert_allclose(result.solution, np.linalg.solve(full, rhs), rtol=1e-6)
