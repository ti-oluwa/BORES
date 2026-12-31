"""Tests for `bores.solvers.linear.krylov.dispatch`."""

import importlib
import typing

import numpy as np
import pytest
from numba.core.runtime import rtsys
from numba.core.runtime._nrt_python import memsys_enable_stats
from scipy import sparse
from scipy.sparse.linalg import spsolve

from bores.solvers.linear import status
from bores.solvers.linear.border import EMPTY_BORDER, LowRankTerm, build_border
from bores.solvers.linear.krylov import dispatch as dispatch_module
from bores.solvers.linear.krylov.bicgstab import (
    get_bicgstab_parameters,
    solve_bicgstab,
)
from bores.solvers.linear.krylov.dispatch import (
    DEFAULT_PARAMETERS,
    KrylovResult,
    krylov_solve,
)
from bores.solvers.linear.krylov.gmres import get_gmres_parameters, solve_gmres
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.preconditioners.dispatch import (
    apply_preconditioner_to,
    setup_preconditioner,
)
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from tests.solvers.linear.factories import (
    BlockMatrix,
    make_grid_matrix,
    make_right_hand_side,
)

SIZES = pytest.mark.parametrize("size", (1, 2, 3, 4, 5))
SOLVERS = pytest.mark.parametrize("solver", sorted(DEFAULT_PARAMETERS))
PRECONDITIONERS = pytest.mark.parametrize("name", ["block_jacobi", "block_ilu0", "cpr", "amg"])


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
    result = krylov_solve(
        workspace=workspace,
        matrix=data_matrix,
        data=data,
        border=EMPTY_BORDER,
        rhs=rhs,
        solver=solver,
        tolerance=tolerance,
        maximum_iterations=200,
        parameters=DEFAULT_PARAMETERS[solver],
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
        # The solve is held to a residual, so the error of a small entry is that times the condition
        np.testing.assert_allclose(result.solution, expected, rtol=1e-7, atol=5e-9)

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

        result = krylov_solve(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=EMPTY_BORDER,
            rhs=rhs,
            solver=solver,
            tolerance=1e-12,
            maximum_iterations=2,
            parameters=DEFAULT_PARAMETERS[solver],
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


def count_allocations(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    **solve_with: typing.Any,
) -> tuple[int, int]:
    """The NRT allocations and the iterations of one solve."""
    before = rtsys.get_allocation_stats().alloc
    result = krylov_solve(
        workspace=workspace,
        matrix=matrix,
        data=data,
        border=EMPTY_BORDER,
        maximum_iterations=200,
        **solve_with,
    )
    return rtsys.get_allocation_stats().alloc - before, result.iterations


class TestAllocations:
    """A solve allocates nothing for each iteration."""

    @SOLVERS
    def test_more_iterations_allocate_no_more(self, solver: str) -> None:
        memsys_enable_stats()
        matrix = make_grid_matrix(shape=(12, 12, 4), size=3, seed=11, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_ilu0")
        options = {"rhs": rhs, "solver": solver, "parameters": DEFAULT_PARAMETERS[solver]}
        # The first solve makes the work vectors of the workspace
        count_allocations(
            workspace=workspace, matrix=data_matrix, data=data, tolerance=1e-2, **options
        )

        few, few_iterations = count_allocations(
            workspace=workspace, matrix=data_matrix, data=data, tolerance=1e-2, **options
        )
        many, many_iterations = count_allocations(
            workspace=workspace, matrix=data_matrix, data=data, tolerance=1e-10, **options
        )

        assert many_iterations > few_iterations
        assert many == few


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
        assert result.notices & status.RESTARTED_NOTICE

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
                border=EMPTY_BORDER,
                rhs=rhs,
                out=out,
            ),
        )
        assert border.y_rows.shape[0] == 2
        rhs = make_right_hand_side(matrix=matrix)

        result = krylov_solve(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=border,
            rhs=rhs,
            solver=solver,
            tolerance=1e-10,
            maximum_iterations=200,
            parameters=DEFAULT_PARAMETERS[solver],
        )

        full = matrix.to_scipy().toarray() + u.toarray() @ np.diag(rates) @ v.toarray().T
        np.testing.assert_allclose(result.solution, np.linalg.solve(full, rhs), rtol=1e-6)


def make_low_rank_term(*, n: int, seed: int = 10) -> LowRankTerm:
    """A term of two columns holding a fifth of the unknowns each."""
    generator = np.random.default_rng(seed)
    u = sparse.csr_array(generator.standard_normal((n, 2)) * (generator.random((n, 2)) < 0.3))
    v = sparse.csr_array(generator.standard_normal((n, 2)) * (generator.random((n, 2)) < 0.3))
    return LowRankTerm(u=u, v=v, rate_derivatives=np.array([0.7, 1.3]))


def solve_with_term(
    *, matrix: BlockMatrix, name: str, solver: str, term: LowRankTerm, **border_options: float
) -> tuple[KrylovResult, np.ndarray, np.ndarray]:
    """Solves the matrix with the term, and gives the dense solution of the same system."""
    workspace, data_matrix, data = prepare(matrix=matrix, name=name)
    border = build_border(
        term=term,
        size=workspace.n_unknowns,
        apply_preconditioner=lambda rhs, out: apply_preconditioner_to(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=EMPTY_BORDER,
            rhs=rhs,
            out=out,
        ),
        **border_options,
    )
    rhs = make_right_hand_side(matrix=matrix)
    result = krylov_solve(
        workspace=workspace,
        matrix=data_matrix,
        data=data,
        border=border,
        rhs=rhs,
        solver=solver,
        tolerance=1e-10,
        maximum_iterations=300,
        parameters=DEFAULT_PARAMETERS[solver],
    )
    full = (
        matrix.to_scipy().toarray()
        + term.u.toarray() @ np.diag(term.rate_derivatives) @ term.v.toarray().T
    )
    return result, np.linalg.solve(full, rhs), rhs


class TestLowRankTermOfEachSize:
    """The term with every preconditioner and solver, and what happens when it cannot be corrected."""

    @pytest.mark.parametrize("size", [1, 3])
    @SOLVERS
    @PRECONDITIONERS
    def test_the_solution_is_that_of_the_dense_system(
        self, size: int, solver: str, name: str
    ) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=size, seed=size)
        term = make_low_rank_term(n=60 * size)

        result, expected, _ = solve_with_term(matrix=matrix, name=name, solver=solver, term=term)

        assert result.code == status.CONVERGED
        np.testing.assert_allclose(result.solution, expected, rtol=1e-6, atol=1e-8)

    @SOLVERS
    def test_a_term_too_large_to_correct_is_applied_in_the_product_alone(
        self, solver: str
    ) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=3, seed=3)
        term = make_low_rank_term(n=180)

        result, expected, _ = solve_with_term(
            matrix=matrix, name="block_ilu0", solver=solver, term=term, maximum_entries=1
        )

        assert result.code == status.CONVERGED
        np.testing.assert_allclose(result.solution, expected, rtol=1e-6, atol=1e-8)

    def test_a_term_with_no_correction_has_no_rows_of_y(self) -> None:
        term = make_low_rank_term(n=180)
        border = build_border(
            term=term,
            size=180,
            apply_preconditioner=lambda rhs, out: out.__setitem__(slice(None), rhs),
            maximum_entries=1,
        )
        assert border.y_rows.shape == (0, 180)
        assert border.rate_derivatives.shape[0] == 2

    def test_a_singular_schur_complement_is_left_uncorrected(self) -> None:
        n = 40
        u = sparse.csr_array(np.eye(n)[:, :1])
        v = sparse.csr_array(np.eye(n)[:, :1])
        term = LowRankTerm(u=u, v=v, rate_derivatives=np.array([1.0]))

        # With M^-1 = -I, S = 1/lambda + V^T Y = 1 - 1 = 0
        border = build_border(
            term=term,
            size=n,
            apply_preconditioner=lambda rhs, out: out.__setitem__(slice(None), -rhs),
        )

        assert border.y_rows.shape[0] == 0
        assert border.schur_inverse.shape == (0, 0)
        assert border.rate_derivatives.shape[0] == 1


class TestCompiledSpecializations:
    """The tunables are values, so a solve with other ones is the same compiled kernel."""

    def test_custom_parameters_do_not_compile_another_signature(self) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=3, seed=3)
        rhs = make_right_hand_side(matrix=matrix)
        solve(matrix=matrix, rhs=rhs, solver="bicgstab", name="block_ilu0")
        solve(matrix=matrix, rhs=rhs, solver="gmres", name="block_ilu0")
        bicgstab_signatures = len(solve_bicgstab.signatures)
        gmres_signatures = len(solve_gmres.signatures)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_ilu0")

        for solver, parameters in (
            ("bicgstab", get_bicgstab_parameters(maximum_restarts=1, stagnation_window=10)),
            ("gmres", get_gmres_parameters(restart=7, reorthogonalization_factor=0.5)),
        ):
            krylov_solve(
                workspace=workspace,
                matrix=data_matrix,
                data=data,
                border=EMPTY_BORDER,
                rhs=rhs,
                solver=solver,
                tolerance=1e-8,
                maximum_iterations=200,
                parameters=parameters,
            )

        assert len(solve_bicgstab.signatures) == bicgstab_signatures
        assert len(solve_gmres.signatures) == gmres_signatures

    def test_a_smaller_restart_changes_the_iteration_pattern(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=3, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_jacobi")

        def run(restart: int) -> int:
            return krylov_solve(
                workspace=workspace,
                matrix=data_matrix,
                data=data,
                border=EMPTY_BORDER,
                rhs=rhs,
                solver="gmres",
                tolerance=1e-8,
                maximum_iterations=2000,
                parameters=get_gmres_parameters(restart=restart),
            ).iterations

        assert run(5) != run(30)


class TestCompressedBasis:
    """The Krylov bases are single precision only for a tolerance single precision can reach."""

    @pytest.mark.parametrize(
        ("tolerance", "dtype"), [(1e-3, np.float32), (1e-8, np.float64)], ids=["loose", "tight"]
    )
    @pytest.mark.parametrize("solver", ["gmres", "fgmres", "gcrot"])
    def test_the_basis_is_kept_in_the_precision_the_tolerance_needs(
        self, solver: str, tolerance: float, dtype: type
    ) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=3, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_ilu0")

        result = krylov_solve(
            workspace=workspace,
            matrix=data_matrix,
            data=data,
            border=EMPTY_BORDER,
            rhs=rhs,
            solver=solver,
            tolerance=tolerance,
            maximum_iterations=50,
            parameters=DEFAULT_PARAMETERS[solver],
        )

        assert result.code == status.CONVERGED
        assert workspace.arrays[f"{solver}_basis"].dtype == dtype
        residual = np.linalg.norm(matrix.to_scipy() @ result.solution - rhs)
        assert residual <= tolerance * np.linalg.norm(rhs)


class TestReportedCounts:
    """The reported products and applications are those of an independent count."""

    @SOLVERS
    @PRECONDITIONERS
    def test_they_are_the_calls_the_solver_makes(
        self, solver: str, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=3, seed=3, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name=name)
        options = {
            "workspace": workspace,
            "matrix": data_matrix,
            "data": data,
            "border": EMPTY_BORDER,
            "rhs": rhs,
            "solver": solver,
            "tolerance": 1e-8,
            "maximum_iterations": 100,
            "parameters": DEFAULT_PARAMETERS[solver],
        }
        reported = krylov_solve(**options)

        # The same solve with the kernel run as Python, every call it makes counted
        module = importlib.import_module(f"bores.solvers.linear.krylov.{solver}")
        calls = {"products": 0, "applications": 0}

        def counted(function: typing.Callable, key: str) -> typing.Callable:
            def wrapper(**kwargs: typing.Any) -> typing.Any:
                calls[key] += 1
                return function(**kwargs)

            return wrapper

        monkeypatch.setattr(module, "apply_system", counted(module.apply_system, "products"))
        if hasattr(module, "compute_true_residual"):
            monkeypatch.setattr(
                module,
                "compute_true_residual",
                counted(module.compute_true_residual, "products"),
            )

        monkeypatch.setattr(
            module,
            "apply_preconditioner",
            counted(module.apply_preconditioner, "applications"),
        )
        kernel = getattr(module, f"solve_{solver}")
        monkeypatch.setattr(dispatch_module, f"solve_{solver}", kernel.py_func)
        independent = krylov_solve(**options)

        assert independent.iterations == reported.iterations
        assert reported.products == calls["products"]
        assert reported.applications == calls["applications"]
        assert reported.products >= reported.iterations


class TestRecycling:
    """GCROT starting from the pairs an earlier solve on the workspace kept."""

    def test_the_pairs_of_a_solve_help_the_next_one_on_a_changed_matrix(self) -> None:
        matrix = make_grid_matrix(shape=(12, 12, 4), size=3, seed=12, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, data = prepare(matrix=matrix, name="block_jacobi")
        options = {
            "rhs": rhs,
            "solver": "gcrot",
            "parameters": DEFAULT_PARAMETERS["gcrot"],
            "border": EMPTY_BORDER,
            "tolerance": 1e-8,
            "maximum_iterations": 50,
            "workspace": workspace,
            "data": data,
        }
        plain = krylov_solve(matrix=data_matrix, **options)
        assert plain.code == status.CONVERGED

        # The pairs hold the whole correction, so the same system again needs no step
        repeated = krylov_solve(matrix=data_matrix, recycled=True, **options)
        assert repeated.iterations == 0

        changed = workspace.get_matrix(values=matrix.values * 1.01)
        recycled = krylov_solve(matrix=changed, recycled=True, **options)

        assert recycled.code == status.CONVERGED
        assert recycled.iterations < plain.iterations
        residual = np.linalg.norm(matrix.to_scipy() @ recycled.solution * 1.01 - rhs)
        assert residual <= 1e-7 * np.linalg.norm(rhs)
