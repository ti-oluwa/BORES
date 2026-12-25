"""Tests for `bores.solvers.linear`."""

import attrs
import numpy as np
import pytest
from scipy import sparse

from bores.reservoir.boundary.aquifers import FetkovichAquifer
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly import assemble_system, begin_step
from bores.solvers.linear import (
    LinearSolveResult,
    build_coupling_matrix,
    build_jacobian_matrix,
    compute_forcing_term,
    solve_linear_system,
)
from bores.solvers.linear.blocks import (
    factorize_block_ilu0,
    factorize_block_ilu0_3x3,
    solve_block_ilu0,
    solve_block_ilu0_3x3,
)
from bores.solvers.linear.legacy_preconditioners import (
    make_amg_preconditioner,
    make_block_ilu_preconditioner,
    make_cpr_preconditioner,
)
from bores.solvers.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from bores.types import SolverStr
from tests.solvers.factories import (
    BorderedSystem,
    make_bordered_system,
    make_bounded_case,
)
from tests.solvers.scenarios import SCENARIOS, prepare_workspace, restore_workspace
from tests.solvers.test_assembly import dense_jacobian

TIME_STEP = 0.5
EXACT = NewtonOptions(use_compiled_solver=False)


@pytest.fixture(params=[s for s in SCENARIOS if s.tag is None], ids=repr)
def assembled(request: pytest.FixtureRequest) -> SolverWorkspace:
    """A workspace one small step away from its start, assembled."""
    workspace, saved = prepare_workspace(request.param)
    begin_step(workspace=workspace)
    workspace.state.x[:, 0] *= 1.001
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    yield workspace
    restore_workspace(workspace, saved)


class TestJacobianMatrix:
    def test_it_holds_the_blocks_at_their_rows_and_columns(
        self, assembled: SolverWorkspace
    ) -> None:
        np.testing.assert_array_equal(
            build_jacobian_matrix(workspace=assembled).toarray(), dense_jacobian(assembled)
        )


class TestDirectSolve:
    def test_the_update_solves_the_linear_system(self, assembled: SolverWorkspace) -> None:
        result = solve_linear_system(workspace=assembled, newton_options=EXACT)
        update = assembled.system.update.ravel()
        expected = np.linalg.solve(dense_jacobian(assembled), -assembled.system.residual.ravel())
        np.testing.assert_allclose(
            update, expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max()
        )
        assert result.residual_norm < 1e-10

    def test_a_newton_step_reduces_the_residual(self, assembled: SolverWorkspace) -> None:
        before = np.linalg.norm(assembled.system.residual)
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        update_variables(workspace=assembled, relaxation=1.0, newton_options=NewtonOptions())
        assemble_system(workspace=assembled, time_step_size=TIME_STEP)
        assert np.linalg.norm(assembled.system.residual) < 0.5 * before


class TestIterativeSolve:
    @pytest.mark.parametrize(
        ("solver", "preconditioner"),
        [("bicgstab", "ilu"), ("gmres", "cpr"), ("bicgstab", "cpr")],
    )
    def test_the_update_matches_the_direct_solve(
        self, assembled: SolverWorkspace, solver: str, preconditioner: str
    ) -> None:
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        direct = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(
                linear_solver=solver,
                linear_preconditioner=preconditioner,
                linear_tolerance=1e-12,
                fallback_to_direct=False,
            ),
        )
        np.testing.assert_allclose(
            assembled.system.update, direct, rtol=1e-6, atol=1e-8 * np.abs(direct).max()
        )
        assert result.residual_norm < 1e-8


class TestSolverDispatch:
    """Each named solver and preconditioner is run, and a name that is not one is refused."""

    @pytest.mark.parametrize(
        ("solver", "preconditioner"),
        [
            ("lgmres", "block_ilu"),
            ("gcrotmk", "block_ilu"),
            ("gmres", "block_ilu"),
            ("bicgstab", "block_jacobi"),
        ],
    )
    def test_the_update_matches_the_direct_solve(
        self, assembled: SolverWorkspace, solver: str, preconditioner: str
    ) -> None:
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        direct = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(
                linear_solver=solver,
                linear_preconditioner=preconditioner,
                linear_tolerance=1e-10,
                maximum_linear_iterations=500,
                use_compiled_solver=False,
                fallback_to_direct=False,
            ),
        )
        for column in range(direct.shape[1]):
            difference = np.linalg.norm(assembled.system.update[:, column] - direct[:, column])
            assert difference <= 1e-5 * np.linalg.norm(direct[:, column])

    def test_a_solver_that_is_not_one_is_refused(self) -> None:
        from bores.errors import ValidationError
        from bores.solvers.linear.legacy_solvers import solve_system

        matrix = sparse.identity(6, format="csr")
        with pytest.raises(ValidationError, match="Unknown solver"):
            solve_system(
                matrix,
                np.ones(6),
                maximum_iterations=10,
                rtol=1e-6,
                atol=1e-8,
                solver="cg",
                preconditioner=None,
            )

    def test_a_preconditioner_that_is_not_one_is_refused(self) -> None:
        from bores.errors import ValidationError
        from bores.solvers.linear.legacy_solvers import solve_system

        matrix = sparse.identity(6, format="csr")
        with pytest.raises(ValidationError, match="Unknown preconditioner"):
            solve_system(
                matrix,
                np.ones(6),
                maximum_iterations=10,
                rtol=1e-6,
                atol=1e-8,
                solver="bicgstab",
                preconditioner="polynomial",
            )

    @pytest.mark.parametrize("fallback", [True, False])
    def test_a_system_no_iterative_solver_reaches_is_solved_directly_if_allowed(
        self, assembled: SolverWorkspace, fallback: bool
    ) -> None:
        from bores.errors import SimulationError

        options = NewtonOptions(
            linear_solver="bicgstab",
            linear_preconditioner="block_jacobi",
            linear_tolerance=1e-14,
            maximum_linear_iterations=1,
            use_compiled_solver=False,
            fallback_to_direct=fallback,
        )
        if fallback:
            result = solve_linear_system(workspace=assembled, newton_options=options)
            assert result.residual_norm < 1e-8
        else:
            with pytest.raises(SimulationError):
                solve_linear_system(workspace=assembled, newton_options=options)


class TestDirectFallbackLimit:
    @pytest.mark.parametrize("limit_rows", [1, 10**9])
    def test_a_system_above_the_limit_is_not_solved_directly(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace, limit_rows: int
    ) -> None:
        from bores.errors import SimulationError
        from bores.solvers.linear import system

        monkeypatch.setattr(system, "DIRECT_FALLBACK_ROW_LIMIT", limit_rows)
        options = NewtonOptions(
            linear_solver="bicgstab",
            linear_preconditioner="block_jacobi",
            linear_tolerance=1e-14,
            maximum_linear_iterations=1,
            use_compiled_solver=False,
            fallback_to_direct=True,
        )
        if limit_rows == 1:
            with pytest.raises(SimulationError):
                solve_linear_system(workspace=assembled, newton_options=options)
        else:
            result = solve_linear_system(workspace=assembled, newton_options=options)
            assert result.residual_norm < 1e-8


class TestScaledSolve:
    @pytest.mark.parametrize(
        "scaling", ["row", "column", "diagonal", ("row", "column"), ("column", "row")]
    )
    @pytest.mark.parametrize("solver", ["bicgstab", "gmres"])
    def test_a_compiled_solve_of_the_scaled_system_gives_the_unscaled_update(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace, scaling, solver: str
    ) -> None:
        import bores.solvers.linear.system as system

        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        expected = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        real = system.krylov_solver
        seen: list[str] = []

        def spy(**kwargs: object):
            seen.append(kwargs["solver"])
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(
                linear_solver=solver,
                linear_scaling=scaling,
                linear_tolerance=1e-12,
                maximum_linear_iterations=500,
                fallback_to_direct=False,
            ),
        )
        assert seen
        np.testing.assert_allclose(
            assembled.system.update, expected, rtol=1e-5, atol=1e-7 * np.abs(expected).max()
        )
        assert result.residual_norm < 1e-8
        assert result.iterations > 0

    @pytest.mark.parametrize("scaling", ["row", "column", ("row", "column"), ("column", "row")])
    @pytest.mark.parametrize(
        ("solver", "preconditioner"), [("direct", None), ("gmres", "cpr"), ("bicgstab", "ilu")]
    )
    def test_the_update_is_the_one_of_the_system_as_assembled(
        self, assembled: SolverWorkspace, scaling, solver: str, preconditioner
    ) -> None:
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        expected = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(
                linear_solver=solver,
                linear_preconditioner=preconditioner,
                linear_scaling=scaling,
                linear_tolerance=1e-12,
                fallback_to_direct=False,
            ),
        )
        np.testing.assert_allclose(
            assembled.system.update, expected, rtol=1e-6, atol=1e-8 * np.abs(expected).max()
        )
        assert result.residual_norm < 1e-8


class TestCompiledSmallSolve:
    """A small system of 3x3 blocks is solved by the compiled BiCGSTAB with block ILU(0)."""

    def test_the_update_matches_the_direct_solve_to_the_solve_tolerance(
        self, assembled: SolverWorkspace
    ) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        solve_linear_system(workspace=assembled, newton_options=EXACT)
        exact = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(linear_solver="bicgstab", linear_tolerance=1e-8),
        )
        # Each unknown is compared on its own scale: pressure is in hundreds, saturations in thousandths
        for column in range(3):
            difference = np.linalg.norm(assembled.system.update[:, column] - exact[:, column])
            assert difference <= 1e-2 * np.linalg.norm(exact[:, column])
        assert result.residual_norm < 1e-5

    def test_a_system_with_a_singular_block_is_left_to_the_direct_solve(self) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        blocks = sparse.block_diag([np.eye(3), np.zeros((3, 3)), np.eye(3)], format="bsr")
        assert (
            solve_krylov_system(
                blocked=blocks,
                rhs=np.ones(9),
                solver="bicgstab",
                tolerance=1e-6,
                maximum_iterations=100,
            )
            is None
        )

    def test_a_system_that_does_not_converge_in_time_is_left_to_the_direct_solve(self) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        rng = np.random.default_rng(1)
        wide = make_block_tridiagonal(rows=30, size=3, seed=3).tolil()
        for row in range(26):
            wide[row * 3 : row * 3 + 3, (row + 4) * 3 : (row + 4) * 3 + 3] = (
                0.3 * rng.standard_normal((3, 3))
            )
        matrix = wide.tocsr().tobsr(blocksize=(3, 3))
        rhs = rng.standard_normal(90)
        # Dropped fill makes the preconditioner inexact, so one iteration cannot reach 1e-12
        assert (
            solve_krylov_system(
                blocked=matrix, rhs=rhs, solver="bicgstab", tolerance=1e-12, maximum_iterations=1
            )
            is None
        )
        result = solve_krylov_system(
            blocked=matrix, rhs=rhs, solver="bicgstab", tolerance=1e-6, maximum_iterations=100
        )
        assert result is not None
        solution = result.solution
        assert np.linalg.norm(matrix @ solution - rhs) <= 1e-5 * np.linalg.norm(rhs)

    def test_the_option_turns_it_off(self, monkeypatch: pytest.MonkeyPatch, assembled) -> None:
        import bores.solvers.linear.system as system

        def refuse(**kwargs: object) -> None:
            raise AssertionError("the compiled solve was used")

        monkeypatch.setattr(system, "krylov_solver", refuse)
        solve_linear_system(workspace=assembled, newton_options=EXACT)


COMPILED_SOLVERS = ["bicgstab", "gmres", "lgmres", "gcrotmk"]


def make_slowly_converging_system() -> tuple[sparse.bsr_array, np.ndarray]:
    """A wide-pattern system the block ILU(0) helps but does not solve: 38 to 52 Krylov steps."""
    rng = np.random.default_rng(1)
    rows = 200
    wide = make_block_tridiagonal(rows=rows, size=3, seed=3).tolil()
    for row in range(rows - 26):
        for reach in (6, 13, 25):
            wide[row * 3 : row * 3 + 3, (row + reach) * 3 : (row + reach) * 3 + 3] = (
                0.8 * rng.standard_normal((3, 3))
            )
            wide[(row + reach) * 3 : (row + reach) * 3 + 3, row * 3 : row * 3 + 3] = (
                0.8 * rng.standard_normal((3, 3))
            )
    matrix = (wide.tocsr() - 6.8 * sparse.identity(rows * 3)).tobsr(blocksize=(3, 3))
    return matrix, rng.standard_normal(rows * 3)


class TestCompiledSolvers:
    """Each compiled solver reaches the residual it is asked for, restarts and recycling included."""

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_the_solution_reaches_the_tolerance_and_matches_the_direct_solve(
        self, solver: str
    ) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, rhs = make_slowly_converging_system()
        result = solve_krylov_system(
            blocked=matrix, rhs=rhs, solver=solver, tolerance=1e-9, maximum_iterations=100
        )
        assert result is not None
        solution = result.solution
        assert np.linalg.norm(matrix @ solution - rhs) <= 1e-8 * np.linalg.norm(rhs)
        exact = sparse.linalg.spsolve(matrix.tocsc(), rhs)
        assert np.linalg.norm(solution - exact) <= 1e-6 * np.linalg.norm(exact)

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_the_iterations_and_the_true_residual_are_reported(self, solver: str) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, rhs = make_slowly_converging_system()
        result = solve_krylov_system(
            blocked=matrix, rhs=rhs, solver=solver, tolerance=1e-9, maximum_iterations=100
        )
        assert result is not None
        assert result.iterations > 0
        expected = np.linalg.norm(matrix @ result.solution - rhs) / np.linalg.norm(rhs)
        assert result.residual_norm == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_a_given_factorization_gives_the_same_solve_as_a_fresh_one(self, solver: str) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, rhs = make_slowly_converging_system()
        arguments = {"rhs": rhs, "solver": solver, "tolerance": 1e-9, "maximum_iterations": 100}
        fresh = solve_krylov_system(blocked=matrix, **arguments)
        reused = solve_krylov_system(
            blocked=matrix, factorization=fresh.factorization, **arguments
        )
        assert reused.iterations == fresh.iterations
        assert np.array_equal(reused.solution, fresh.solution)

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_a_system_that_does_not_converge_in_the_cycles_given_is_returned_as_none(
        self, solver: str
    ) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, rhs = make_slowly_converging_system()
        assert (
            solve_krylov_system(
                blocked=matrix, rhs=rhs, solver=solver, tolerance=1e-12, maximum_iterations=1
            )
            is None
        )

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_a_zero_right_hand_side_gives_a_zero_solution(self, solver: str) -> None:
        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, _ = make_slowly_converging_system()
        result = solve_krylov_system(
            blocked=matrix,
            rhs=np.zeros(matrix.shape[0]),
            solver=solver,
            tolerance=1e-6,
            maximum_iterations=10,
        )
        assert result is not None and not result.solution.any()
        assert result.iterations == 0 and result.residual_norm == 0.0

    @pytest.mark.parametrize("solver", ["gmres", "lgmres", "gcrotmk"])
    def test_a_named_solver_runs_compiled_with_the_forcing_tolerance(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace, solver: str
    ) -> None:
        import bores.solvers.linear.system as system

        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        real = system.krylov_solver
        seen: list[tuple[str, float]] = []

        def spy(**kwargs: object):
            seen.append((kwargs["solver"], kwargs["tolerance"]))
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        options = NewtonOptions(linear_solver=solver, linear_preconditioner="block_ilu")
        solve_linear_system(workspace=assembled, newton_options=options, tolerance=1e-7)
        assert seen == [(solver, 1e-7)]
        assembled.system.update[:] = 0.0
        result = solve_linear_system(workspace=assembled, newton_options=options)
        assert result.residual_norm < 1e-3

    def test_auto_on_a_large_system_runs_compiled_bicgstab_at_the_forcing_tolerance(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        real = system.krylov_solver
        seen: list[tuple[str, float]] = []

        def spy(**kwargs: object):
            seen.append((kwargs["solver"], kwargs["tolerance"]))
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(linear_solver="auto", direct_solve_row_limit=1),
            tolerance=1e-7,
        )
        assert seen == [("bicgstab", 1e-7)]

    @staticmethod
    def spy_on_compiled(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
        import bores.solvers.linear.system as system

        real = system.krylov_solver
        seen: list[tuple[str, float]] = []

        def spy(**kwargs: object):
            seen.append((kwargs["solver"], kwargs["tolerance"]))
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        return seen

    def test_auto_on_a_small_system_runs_compiled_bicgstab_at_the_linear_tolerance(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        seen = self.spy_on_compiled(monkeypatch)
        options = NewtonOptions(linear_solver="auto", linear_tolerance=1e-8)
        solve_linear_system(workspace=assembled, newton_options=options, tolerance=1e-2)
        # The forcing term given is ignored for a small system
        assert seen == [("bicgstab", options.linear_tolerance)]

    def test_auto_on_a_small_system_gives_the_update_of_the_direct_solve(
        self, assembled: SolverWorkspace
    ) -> None:
        solve_linear_system(
            workspace=assembled, newton_options=NewtonOptions(linear_solver="direct")
        )
        direct = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(linear_solver="auto", linear_tolerance=1e-8),
        )
        # Each unknown is compared on its own scale: pressure is in hundreds, saturations in
        # thousandths
        for column in range(direct.shape[1]):
            difference = np.linalg.norm(assembled.system.update[:, column] - direct[:, column])
            assert difference <= 1e-6 * np.linalg.norm(direct[:, column])
        assert result.residual_norm < 1e-7

    def test_auto_on_a_small_system_falls_back_to_the_direct_solve_when_it_does_not_converge(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        seen = self.spy_on_compiled(monkeypatch)
        solve_linear_system(
            workspace=assembled, newton_options=NewtonOptions(linear_solver="direct")
        )
        direct = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(linear_solver="auto", maximum_linear_iterations=1),
        )
        assert [name for name, _ in seen] == ["bicgstab"]
        assert result.iterations == 0
        assert result.residual_norm < 1e-10
        np.testing.assert_allclose(
            assembled.system.update, direct, rtol=1e-8, atol=1e-10 * np.abs(direct).max()
        )

    def test_an_explicit_direct_is_the_sparse_lu(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        def refuse(**kwargs: object) -> None:
            raise AssertionError("the compiled solve was used")

        monkeypatch.setattr(system, "krylov_solver", refuse)
        result = solve_linear_system(
            workspace=assembled, newton_options=NewtonOptions(linear_solver="direct")
        )
        assert result.residual_norm < 1e-10

    def test_auto_on_a_small_system_is_the_sparse_lu_without_the_compiled_solver(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        def refuse(**kwargs: object) -> None:
            raise AssertionError("the compiled solve was used")

        monkeypatch.setattr(system, "krylov_solver", refuse)
        result = solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(linear_solver="auto", use_compiled_solver=False),
        )
        assert result.residual_norm < 1e-10

    def test_a_generator_of_solver_names_still_solves(self, assembled: SolverWorkspace) -> None:
        options = NewtonOptions(
            linear_solver=(name for name in ("bicgstab", "gmres")), linear_tolerance=1e-10
        )
        result = solve_linear_system(workspace=assembled, newton_options=options)
        assert result.residual_norm < 1e-8

    def test_a_sequence_is_compiled_up_to_its_first_solver_without_a_compiled_form(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        real = system.krylov_solver
        seen: list[str] = []

        def spy(**kwargs: object):
            seen.append(kwargs["solver"])
            return None if kwargs["solver"] == "bicgstab" else real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        options = NewtonOptions(linear_solver=("bicgstab", "gmres", "direct", "lgmres"))
        solve_linear_system(workspace=assembled, newton_options=options)
        assert seen == ["bicgstab", "gmres"]

    def test_another_preconditioner_leaves_a_large_system_to_scipy(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        def refuse(**kwargs: object) -> None:
            raise AssertionError("the compiled solve was used")

        monkeypatch.setattr(system, "krylov_solver", refuse)
        solve_linear_system(
            workspace=assembled,
            newton_options=NewtonOptions(
                linear_solver="bicgstab",
                linear_preconditioner="block_jacobi",
                direct_solve_row_limit=1,
                maximum_linear_iterations=500,
            ),
        )

    @pytest.mark.parametrize("fallback", [True, False])
    def test_a_preconditioner_that_cannot_be_built_is_a_failed_solve(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace, fallback: bool
    ) -> None:
        import bores.solvers.linear.legacy_preconditioners as preconditioners
        from bores.errors import PreconditionerError, SimulationError

        def broken(*args: object, **kwargs: object) -> None:
            raise PreconditionerError("The block ILU(0) factorization is not finite.")

        monkeypatch.setattr(preconditioners, "make_block_ilu_preconditioner", broken)
        options = NewtonOptions(
            linear_solver="bicgstab",
            linear_preconditioner="block_ilu",
            use_compiled_solver=False,
            fallback_to_direct=fallback,
        )
        if fallback:
            result = solve_linear_system(workspace=assembled, newton_options=options)
            assert result.residual_norm < 1e-8
        else:
            with pytest.raises(SimulationError):
                solve_linear_system(workspace=assembled, newton_options=options)


class TestParallelProduct:
    """A large system's products run on all the numba threads and give the same numbers."""

    @staticmethod
    def large_system() -> tuple[sparse.bsr_array, np.ndarray]:
        from bores.solvers.linear.blocks import PARALLEL_BLOCK_ROWS

        rows = PARALLEL_BLOCK_ROWS + 500
        rng = np.random.default_rng(5)
        indptr = np.concatenate([[0], np.cumsum([2] + [3] * (rows - 2) + [2])])
        indices = np.concatenate([
            [r for r in (row - 1, row, row + 1) if 0 <= r < rows] for row in range(rows)
        ])
        data = 0.3 * rng.standard_normal((indices.shape[0], 3, 3))
        diagonal = indices == np.repeat(np.arange(rows), np.diff(indptr))
        data[diagonal] += 6.0 * np.eye(3)
        matrix = sparse.bsr_array((data, indices, indptr), shape=(3 * rows, 3 * rows))
        return matrix, rng.standard_normal(3 * rows)

    def test_the_parallel_product_is_bit_for_bit_the_serial_one(self) -> None:
        from bores.solvers.linear.blocks import multiply_blocks_3x3, multiply_blocks_3x3_parallel

        matrix, vector = self.large_system()
        serial = np.empty_like(vector)
        parallel = np.empty_like(vector)
        arguments = {
            "indptr": matrix.indptr.astype(np.int64),
            "indices": matrix.indices.astype(np.int64),
            "data": matrix.data,
            "x": vector,
        }
        multiply_blocks_3x3(out=serial, **arguments)
        multiply_blocks_3x3_parallel(out=parallel, **arguments)
        assert np.array_equal(serial, parallel)
        assert np.allclose(serial, matrix @ vector, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("solver", COMPILED_SOLVERS)
    def test_a_large_system_is_solved_to_the_tolerance_whatever_the_thread_count(
        self, solver: str
    ) -> None:
        import numba

        from bores.solvers.linear.krylov import solve_system as solve_krylov_system

        matrix, rhs = self.large_system()
        threads = numba.get_num_threads()
        solutions = []
        try:
            for count in (1, threads):
                numba.set_num_threads(count)
                solutions.append(
                    solve_krylov_system(
                        blocked=matrix.copy(),
                        rhs=rhs,
                        solver=solver,
                        tolerance=1e-8,
                        maximum_iterations=50,
                    )
                )
        finally:
            numba.set_num_threads(threads)
        assert all(result is not None for result in solutions)
        assert np.linalg.norm(matrix @ solutions[0].solution - rhs) <= 1e-7 * np.linalg.norm(rhs)
        assert np.array_equal(solutions[0].solution, solutions[1].solution)


class TestLinearIterations:
    """A solve reports the Krylov iterations it made."""

    def test_a_compiled_solve_reports_a_positive_count(self, assembled: SolverWorkspace) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        options = NewtonOptions(linear_solver="bicgstab", linear_preconditioner="block_ilu")
        result = solve_linear_system(workspace=assembled, newton_options=options, tolerance=1e-10)
        assert result.iterations > 0

    def test_a_direct_solve_reports_none(self, assembled: SolverWorkspace) -> None:
        options = NewtonOptions(linear_solver="direct")
        assert solve_linear_system(workspace=assembled, newton_options=options).iterations == 0


class TestFactorizationReuse:
    """With `reuse_factorization` a Newton loop's later solves precondition with the first's factors."""

    @staticmethod
    def factorizations_used(
        monkeypatch: pytest.MonkeyPatch, workspace: SolverWorkspace, options: NewtonOptions
    ) -> list[object]:
        import bores.solvers.linear.system as system
        from bores.solvers.linear import LinearSolveMemory

        real = system.krylov_solver
        seen: list[object] = []

        def spy(**kwargs: object):
            seen.append(kwargs["factorization"])
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        memory = LinearSolveMemory()
        for _ in range(2):
            solve_linear_system(
                workspace=workspace, newton_options=options, tolerance=1e-7, memory=memory
            )
        return seen

    def test_the_second_solve_uses_the_first_ones_factors(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        options = NewtonOptions(
            linear_solver="bicgstab",
            linear_preconditioner="block_ilu",
            reuse_factorization=True,
            factorization_refresh_iterations=1000,
        )
        first, second = self.factorizations_used(monkeypatch, assembled, options)
        assert first is None and second is not None

    @pytest.mark.parametrize("reuse", [False, True])
    def test_a_solve_after_a_long_one_or_without_the_option_factors_again(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace, reuse: bool
    ) -> None:
        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        options = NewtonOptions(
            linear_solver="bicgstab",
            linear_preconditioner="block_ilu",
            reuse_factorization=reuse,
            factorization_refresh_iterations=0,
        )
        assert all(
            factorization is None
            for factorization in self.factorizations_used(monkeypatch, assembled, options)
        )


class TestAutoSolver:
    """`linear_solver="auto"` factors small systems and iterates on large ones."""

    @staticmethod
    def chosen_solver(
        monkeypatch: pytest.MonkeyPatch, workspace: SolverWorkspace, *, row_limit: int
    ) -> object:
        import bores.solvers.linear.system as system

        real = system.solve_system
        seen: dict[str, object] = {}

        def spy(*args: object, **kwargs: object):
            seen["solver"] = kwargs["solver"]
            return real(*args, **kwargs)

        monkeypatch.setattr(system, "solve_system", spy)
        solve_linear_system(
            workspace=workspace,
            newton_options=NewtonOptions(
                linear_solver="auto",
                direct_solve_row_limit=row_limit,
                use_compiled_solver=False,
                linear_tolerance=1e-8,
            ),
        )
        return seen["solver"]

    def test_a_system_within_the_row_limit_is_solved_directly(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        rows = assembled.system.update.size
        assert self.chosen_solver(monkeypatch, assembled, row_limit=rows) == "direct"

    def test_a_larger_system_is_iterated_on_and_gets_the_same_update(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        solve_linear_system(
            workspace=assembled, newton_options=NewtonOptions(linear_solver="direct")
        )
        direct = assembled.system.update.copy()
        assert self.chosen_solver(monkeypatch, assembled, row_limit=1) == ("bicgstab", "gmres")
        np.testing.assert_allclose(
            assembled.system.update, direct, rtol=1e-5, atol=1e-5 * np.abs(direct).max()
        )


class TestForcingTerm:
    def term(
        self, *, current: float, previous: float | None, last: float = 0.1, **options
    ) -> float:
        return compute_forcing_term(
            newton_options=NewtonOptions(**{
                "maximum_forcing_term": 0.1,
                "linear_tolerance": 1e-8,
                "eisenstat_walker": True,
                **options,
            }),
            current=current,
            previous=previous,
            last_term=last,
        )

    def test_the_first_iteration_is_held_to_the_loosest_tolerance(self) -> None:
        assert self.term(current=1.0, previous=None) == pytest.approx(0.1)

    def test_a_fast_drop_tightens_the_tolerance_with_the_square_of_the_ratio(self) -> None:
        assert self.term(current=0.01, previous=1.0, last=0.01) == pytest.approx(0.9e-4)

    def test_it_never_leaves_the_bounds(self) -> None:
        assert self.term(current=1e-12, previous=1.0, last=0.0) == pytest.approx(1e-8)
        assert self.term(current=5.0, previous=1.0) == pytest.approx(0.1)

    def test_it_is_the_fixed_tolerance_when_switched_off(self) -> None:
        assert self.term(current=0.5, previous=1.0, eisenstat_walker=False) == pytest.approx(1e-8)


def make_block_tridiagonal(*, rows: int, size: int, seed: int) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    blocks = sparse.lil_matrix((rows * size, rows * size))
    for row in range(rows):
        for column in (row - 1, row, row + 1):
            if 0 <= column < rows:
                block = rng.standard_normal((size, size))
                if column == row:
                    block += 4.0 * size * np.eye(size)
                blocks[row * size : (row + 1) * size, column * size : (column + 1) * size] = block
    return blocks.tocsr()


class TestBlockIlu:
    @pytest.mark.parametrize("size", [2, 3])
    def test_a_block_tridiagonal_matrix_is_inverted_exactly(self, size: int) -> None:
        # No fill is dropped from a block tridiagonal pattern, so ILU(0) is the exact LU
        matrix = make_block_tridiagonal(rows=12, size=size, seed=size)
        operator = make_block_ilu_preconditioner(matrix, block_size=size)
        rhs = np.random.default_rng(0).standard_normal(matrix.shape[0])
        assert np.allclose(matrix @ operator.matvec(rhs), rhs, atol=1e-10)

    def test_it_drops_the_fill_of_a_wider_pattern_and_still_helps_the_solver(self) -> None:
        rng = np.random.default_rng(1)
        size, rows = 3, 30
        matrix = make_block_tridiagonal(rows=rows, size=size, seed=5).tolil()
        for row in range(rows - 4):
            matrix[row * size : (row + 1) * size, (row + 4) * size : (row + 5) * size] = (
                0.3 * rng.standard_normal((size, size))
            )
        matrix = matrix.tocsr()
        operator = make_block_ilu_preconditioner(matrix, block_size=size)
        rhs = rng.standard_normal(matrix.shape[0])
        residual = np.linalg.norm(matrix @ operator.matvec(rhs) - rhs) / np.linalg.norm(rhs)
        assert 1e-12 < residual < 0.5

    def test_the_3x3_kernels_give_the_generic_factors_and_solution_bit_for_bit(self) -> None:
        rng = np.random.default_rng(7)
        size, rows = 3, 40
        matrix = make_block_tridiagonal(rows=rows, size=size, seed=11).tolil()
        for row in range(rows - 5):
            matrix[row * size : (row + 1) * size, (row + 5) * size : (row + 6) * size] = (
                0.3 * rng.standard_normal((size, size))
            )
        blocked = matrix.tocsr().tobsr(blocksize=(size, size))
        blocked.sort_indices()
        indptr = blocked.indptr.astype(np.int64)
        indices = blocked.indices.astype(np.int64)
        rhs = rng.standard_normal(rows * size)

        results = []
        for factorize, solve in (
            (factorize_block_ilu0, solve_block_ilu0),
            (factorize_block_ilu0_3x3, solve_block_ilu0_3x3),
        ):
            data = np.ascontiguousarray(blocked.data, dtype=np.float64).copy()
            inverses = np.zeros((rows, size, size))
            factorize(indptr, indices, data, inverses)
            out = np.empty_like(rhs)
            solve(indptr, indices, data, inverses, rhs, out)
            results.append((data, inverses, out))

        for generic, unrolled in zip(*results, strict=True):
            np.testing.assert_array_equal(unrolled, generic)

    @pytest.mark.parametrize("size", [2, 4])
    def test_other_block_sizes_still_use_the_generic_kernels(self, size: int) -> None:
        matrix = make_block_tridiagonal(rows=10, size=size, seed=size)
        operator = make_block_ilu_preconditioner(matrix, block_size=size)
        rhs = np.random.default_rng(0).standard_normal(matrix.shape[0])
        assert np.allclose(matrix @ operator.matvec(rhs), rhs, atol=1e-10)

    def test_it_is_a_cpr_smoother(self) -> None:
        matrix = make_block_tridiagonal(rows=12, size=3, seed=2)
        operator = make_cpr_preconditioner(matrix, n_variables_per_cell=3, smoother="block_ilu")
        rhs = np.random.default_rng(3).standard_normal(matrix.shape[0])
        assert np.all(np.isfinite(operator.matvec(rhs)))


class TestWellsInThePreconditioner:
    """A well's bottom-hole pressure is condensed into the cell equations, so the matrix a
    preconditioner (CPR's pressure stage included) is built from already carries it."""

    def test_the_preconditioner_is_built_from_the_matrix_with_the_wells_coupling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.solvers.linear.legacy_preconditioners as preconditioners
        from tests.factories import build_five_spot_text
        from tests.solvers.factories import DECKS, make_case_with_wells

        # A rate-controlled well through three layers ties its cells' equations together
        monkeypatch.setitem(DECKS, "_layered", lambda: build_five_spot_text(size=5, layers=3))
        _, workspace = make_case_with_wells(name="_layered")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        seen: list[sparse.csr_matrix] = []

        real = preconditioners.make_block_ilu_preconditioner

        def spy(matrix: sparse.csr_matrix, **kwargs: object):
            seen.append(matrix)
            return real(matrix, **kwargs)

        monkeypatch.setattr(preconditioners, "make_block_ilu_preconditioner", spy)
        solve_linear_system(
            workspace=workspace,
            newton_options=NewtonOptions(
                linear_solver="bicgstab",
                linear_preconditioner="block_ilu",
                use_compiled_solver=False,
            ),
        )
        blocks_only = build_jacobian_matrix(workspace=workspace).tocsr()
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None and coupling.nnz > 0
        difference = abs(seen[0] - blocks_only)
        assert difference.sum() == pytest.approx(abs(coupling).sum(), rel=1e-9)


class TestSystemMatrices:
    """The block form handed to the block ILU is the matrix the solve is on, and it factors the same."""

    @staticmethod
    def layered_workspace(monkeypatch: pytest.MonkeyPatch) -> SolverWorkspace:
        from tests.factories import build_five_spot_text
        from tests.solvers.factories import DECKS, make_case_with_wells

        monkeypatch.setitem(DECKS, "_layered", lambda: build_five_spot_text(size=5, layers=3))
        _, workspace = make_case_with_wells(name="_layered")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        return workspace

    @staticmethod
    def assert_same_preconditioner(workspace: SolverWorkspace) -> None:
        from bores.solvers.linear import build_system_matrices

        size = workspace.system.update.shape[1]
        values_before = workspace.system.block_values.copy()
        matrix, blocked = build_system_matrices(workspace=workspace)
        rebuilt = make_block_ilu_preconditioner(matrix, block_size=size)
        handed = make_block_ilu_preconditioner(matrix, block_size=size, blocked=blocked)
        vector = np.random.default_rng(3).standard_normal(matrix.shape[0])
        np.testing.assert_array_equal(handed @ vector, rebuilt @ vector)
        # The factorization works on a copy of the workspace's blocks
        np.testing.assert_array_equal(workspace.system.block_values, values_before)

    def test_the_matrix_is_the_blocks_plus_the_wells_coupling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        workspace = self.layered_workspace(monkeypatch)
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None and coupling.nnz > 0
        old = sparse.csr_array(build_jacobian_matrix(workspace=workspace).tocsr() + coupling)
        matrix, blocked = build_system_matrices(workspace=workspace)
        assert abs(matrix - old).max() == 0.0
        assert abs(sparse.csr_array(blocked.tocsr()) - old).max() == 0.0

    def test_with_wells_coupling_the_hint_gives_the_preconditioner_of_the_matrix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.assert_same_preconditioner(self.layered_workspace(monkeypatch))

    def test_without_coupling_the_hint_gives_the_preconditioner_of_the_matrix(
        self, assembled: SolverWorkspace
    ) -> None:
        self.assert_same_preconditioner(assembled)


@pytest.fixture
def layered(monkeypatch: pytest.MonkeyPatch) -> SolverWorkspace:
    """A five-spot of three layers, whose wells connect several cells, assembled."""
    from tests.factories import build_five_spot_text
    from tests.solvers.factories import DECKS, make_case_with_wells

    monkeypatch.setitem(DECKS, "_layered", lambda: build_five_spot_text(size=5, layers=3))
    _, workspace = make_case_with_wells(name="_layered")
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    return workspace


def sum_with_scipy(*, workspace: SolverWorkspace) -> tuple[sparse.csr_array, sparse.bsr_array]:
    """The matrix as SciPy sums it: blocks plus coupling, zero blocks and entries dropped."""
    blocked = build_jacobian_matrix(workspace=workspace)
    coupling = build_coupling_matrix(workspace=workspace)
    assert coupling is not None
    size = blocked.blocksize[0]
    summed = sparse.bsr_array(blocked + sparse.bsr_array(coupling, blocksize=(size, size)))
    matrix = sparse.csr_array(summed.tocsr())
    matrix.eliminate_zeros()
    return matrix, summed


def sort_matrix(matrix: sparse.csr_array | sparse.bsr_array) -> None:
    """Puts the entries of each row in column order, in place."""
    matrix.sort_indices()


AQUIFER = FetkovichAquifer(
    initial_pressure=9000.0,
    aquifer_productivity_index=50.0,
    initial_aquifer_water_volume=1e9,
    aquifer_compressibility=3e-6,
)


@pytest.fixture
def aquifer_workspace() -> SolverWorkspace:
    """A case with an aquifer along its west side and no wells, assembled."""
    _, workspace = make_bounded_case(name="dead_oil_water", sides={"west": AQUIFER})
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
    return workspace


class TestLazyMatrix:
    """The CSR form of the system is converted only when something reads it."""

    def test_it_is_converted_once_and_is_the_matrix_of_the_blocks(
        self, monkeypatch: pytest.MonkeyPatch, layered: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        real = system.convert_blocks_to_matrix
        converted: list[object] = []

        def spy(**kwargs: object):
            converted.append(kwargs["blocked"])
            return real(**kwargs)

        monkeypatch.setattr(system, "convert_blocks_to_matrix", spy)
        blocked, get_matrix = system.build_blocked_system(workspace=layered)
        assert not converted
        matrix = get_matrix()
        assert get_matrix() is matrix and len(converted) == 1
        np.testing.assert_allclose(matrix.toarray(), blocked.toarray(), rtol=1e-14, atol=0.0)

    def test_a_compiled_solve_never_asks_for_it(
        self, monkeypatch: pytest.MonkeyPatch, assembled: SolverWorkspace
    ) -> None:
        import bores.solvers.linear.system as system

        if assembled.system.update.shape[1] != 3:
            pytest.skip("The compiled solve is for three unknowns per cell")
        real = system.build_blocked_system

        def refuse() -> None:
            raise AssertionError("the CSR matrix was asked for")

        def build(**kwargs: object):
            blocked, _ = real(**kwargs)
            return blocked, refuse

        monkeypatch.setattr(system, "build_blocked_system", build)
        options = NewtonOptions(linear_solver="bicgstab", linear_preconditioner="block_ilu")
        result = solve_linear_system(workspace=assembled, newton_options=options)
        assert result.iterations > 0 and result.residual_norm < 1e-3


class TestMergedMatrices:
    """The matrix built on the kept block pattern is the one SciPy sums."""

    def test_it_is_the_matrix_scipy_sums(self, layered: SolverWorkspace) -> None:
        from bores.solvers.linear import build_system_matrices

        matrix, blocked = build_system_matrices(workspace=layered)
        reference, summed = sum_with_scipy(workspace=layered)
        for built, expected in ((matrix, reference), (blocked, summed)):
            sort_matrix(built)
            sort_matrix(expected)
            np.testing.assert_array_equal(built.indptr, expected.indptr)
            np.testing.assert_array_equal(built.indices, expected.indices)
            np.testing.assert_allclose(built.data, expected.data, rtol=1e-14, atol=0.0)

    def test_it_holds_no_all_zero_block_and_no_zero_entry(self, layered: SolverWorkspace) -> None:
        from bores.solvers.linear import build_system_matrices

        matrix, blocked = build_system_matrices(workspace=layered)
        assert blocked.data.any(axis=(1, 2)).all()
        assert (matrix.data != 0.0).all()

    def test_the_pattern_is_kept_between_assemblies(self, layered: SolverWorkspace) -> None:
        from bores.solvers.linear import build_system_matrices

        assert layered.wells is not None
        build_system_matrices(workspace=layered)
        kept = layered.wells.matrix_cache["pattern"]
        assemble_system(workspace=layered, time_step_size=TIME_STEP)
        build_system_matrices(workspace=layered)
        assert layered.wells.matrix_cache["pattern"] is kept

    def test_the_arrays_are_the_same_while_the_same_blocks_are_kept(
        self, layered: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        _, blocked = build_system_matrices(workspace=layered)
        values, indices = blocked.data, blocked.indices
        assemble_system(workspace=layered, time_step_size=TIME_STEP)
        _, again = build_system_matrices(workspace=layered)
        assert np.shares_memory(again.indices, indices)
        assert np.shares_memory(again.data, values)

    def test_the_layout_follows_the_blocks_that_are_not_all_zero(
        self, layered: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        _, blocked = build_system_matrices(workspace=layered)
        kept = blocked.indices.shape[0]
        # One cell block that holds something and is not a cross entry's, zeroed
        base = layered.system.block_values
        pattern = layered.topology.pattern
        off_diagonal = np.setdiff1d(np.arange(base.shape[0]), pattern.diagonal_slot)
        original = base[off_diagonal].copy()
        base[off_diagonal] = 0.0
        try:
            _, thinner = build_system_matrices(workspace=layered)
            _, summed = sum_with_scipy(workspace=layered)
            assert thinner.indices.shape[0] < kept
            sort_matrix(summed)
            np.testing.assert_array_equal(thinner.indices, summed.indices)
            np.testing.assert_allclose(thinner.data, summed.data, rtol=1e-14, atol=0.0)
        finally:
            base[off_diagonal] = original

    def test_a_pattern_without_a_cross_entry_is_rebuilt_with_it(
        self, layered: SolverWorkspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.solvers.linear import build_system_matrices, merge

        assert layered.wells is not None
        empty = np.zeros(0, dtype=np.int64)
        with monkeypatch.context() as patch:
            patch.setattr(merge, "collect_coupled_pairs", lambda **_: (empty, empty))
            narrow = merge.get_merged_pattern(workspace=layered, terms=layered.wells)
        assert narrow is not None
        assert narrow.indices.shape[0] == layered.topology.pattern.indices.shape[0]
        matrix, _ = build_system_matrices(workspace=layered)
        reference, _ = sum_with_scipy(workspace=layered)
        sort_matrix(matrix)
        sort_matrix(reference)
        np.testing.assert_array_equal(matrix.indices, reference.indices)
        np.testing.assert_allclose(matrix.data, reference.data, rtol=1e-14, atol=0.0)
        assert layered.wells.matrix_cache["pattern"].indices.shape[0] > narrow.indices.shape[0]

    def test_the_pattern_is_rebuilt_when_a_wells_connections_change(
        self, layered: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        assert layered.wells is not None
        build_system_matrices(workspace=layered)
        kept = layered.wells.matrix_cache["pattern"]
        cells = layered.wells.compiled.perforations.cell_indices
        original = cells.copy()
        cells[:] = cells[::-1]
        try:
            build_system_matrices(workspace=layered)
            assert layered.wells.matrix_cache["pattern"] is not kept
        finally:
            cells[:] = original

    def test_a_group_couples_the_cells_of_its_members(self) -> None:
        from bores.solvers.linear import merge
        from tests.solvers.factories import make_case_with_wells

        _, workspace = make_case_with_wells(name="three_phase_group_shortfall")
        assert workspace.wells is not None
        compiled = workspace.wells.compiled
        rows, columns = merge.collect_coupled_pairs(workspace=workspace, terms=workspace.wells)  # type: ignore[misc]
        coupled = set(zip(rows.tolist(), columns.tolist(), strict=True))
        cell_to_row = workspace.topology.active.cell_to_row
        offsets = compiled.perforations.well_offsets
        first, second = (
            int(cell_to_row[compiled.perforations.cell_indices[offsets[well]]])
            for well in (compiled.names.index("PROD"), compiled.names.index("PROD2"))
        )
        assert (first, second) in coupled and (second, first) in coupled

    def test_it_is_the_matrix_scipy_sums_with_the_coupling_of_an_aquifer(
        self, aquifer_workspace: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices, merge

        matrix, blocked = build_system_matrices(workspace=aquifer_workspace, aquifers=True)
        assert aquifer_workspace.boundary is not None
        assert merge.get_pattern_key(aquifers=True) in aquifer_workspace.boundary.matrix_cache
        reference, summed = sum_with_scipy(workspace=aquifer_workspace)
        for built, expected in ((matrix, reference), (blocked, summed)):
            sort_matrix(built)
            sort_matrix(expected)
            np.testing.assert_array_equal(built.indptr, expected.indptr)
            np.testing.assert_array_equal(built.indices, expected.indices)
            np.testing.assert_allclose(built.data, expected.data, rtol=1e-14, atol=0.0)
        assert (matrix.data != 0.0).all()

    def test_a_pattern_with_the_aquifers_is_kept_between_assemblies(
        self, aquifer_workspace: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        assert aquifer_workspace.boundary is not None
        build_system_matrices(workspace=aquifer_workspace, aquifers=True)
        kept = aquifer_workspace.boundary.matrix_cache["aquifer_pattern"]
        assemble_system(workspace=aquifer_workspace, time_step_size=2.0, time=2.0)
        build_system_matrices(workspace=aquifer_workspace, aquifers=True)
        assert aquifer_workspace.boundary.matrix_cache["aquifer_pattern"] is kept

    def test_the_pattern_is_rebuilt_when_the_faces_of_an_aquifer_change(
        self, aquifer_workspace: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import build_system_matrices

        boundary = aquifer_workspace.boundary
        assert boundary is not None
        build_system_matrices(workspace=aquifer_workspace, aquifers=True)
        kept = boundary.matrix_cache["aquifer_pattern"]
        positions = boundary.compiled.aquifers.face_positions
        original = positions.copy()
        positions[:] = positions[::-1]
        try:
            build_system_matrices(workspace=aquifer_workspace, aquifers=True)
            assert boundary.matrix_cache["aquifer_pattern"] is not kept
        finally:
            positions[:] = original

    def test_more_coupled_pairs_than_the_budget_are_summed_with_scipy(
        self, aquifer_workspace: SolverWorkspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.solvers.linear import build_system_matrices, merge

        monkeypatch.setattr(merge, "MAXIMUM_EXTRA_PAIRS", 1)
        assert merge.build_merged_matrices(workspace=aquifer_workspace, aquifers=True) is None
        matrix, blocked = build_system_matrices(workspace=aquifer_workspace, aquifers=True)
        reference, summed = sum_with_scipy(workspace=aquifer_workspace)
        for built, expected in ((matrix, reference), (blocked, summed)):
            sort_matrix(built)
            sort_matrix(expected)
            np.testing.assert_array_equal(built.indices, expected.indices)
            np.testing.assert_allclose(built.data, expected.data, rtol=1e-14, atol=0.0)

    def test_a_matrix_without_the_aquifers_has_no_cross_entries_to_merge(
        self, aquifer_workspace: SolverWorkspace
    ) -> None:
        from bores.solvers.linear import merge

        assert merge.build_merged_matrices(workspace=aquifer_workspace, aquifers=False) is None


class TestAmgPreconditioner:
    """The AMG preconditioner is built from a matrix whatever its index width."""

    @pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
    def test_a_matrix_with_either_index_width_gives_a_working_preconditioner(
        self, index_dtype: type[np.integer]
    ) -> None:
        n = 40
        laplacian = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
        matrix = sparse.csr_array(
            (
                laplacian.data,
                laplacian.indices.astype(index_dtype),
                laplacian.indptr.astype(index_dtype),
            ),
            shape=(n, n),
        )
        assert matrix.indices.dtype == index_dtype
        preconditioner = make_amg_preconditioner(matrix)
        residual = np.ones(n)
        correction = preconditioner.matvec(residual)
        assert np.linalg.norm(residual - laplacian @ correction) < np.linalg.norm(residual)


COMPILED_NAMES = ["bicgstab", "gmres", "lgmres", "gcrotmk"]


def make_aquifer_workspace(*, sides: list[str]) -> SolverWorkspace:
    """A three-phase case with an aquifer on each of `sides`, no wells, assembled."""
    aquifers = {
        side: attrs.evolve(AQUIFER, initial_pressure=AQUIFER.initial_pressure + 100.0 * index)
        for index, side in enumerate(sides)
    }
    _, workspace = make_bounded_case(name="three_phase", sides=aquifers)
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
    return workspace


def solve_update(
    *, workspace: SolverWorkspace, options: NewtonOptions
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solves the workspace's system and returns its update and the result."""
    result = solve_linear_system(workspace=workspace, newton_options=options)
    return workspace.system.update.copy(), result


class TestCompiledSolveWithAquifer:
    """A compiled solve carries the aquifer coupling as a low-rank term, and reaches the update
    the bordered system has."""

    @pytest.mark.parametrize("sides", [["west"], ["west", "east"]], ids=["one", "several"])
    @pytest.mark.parametrize("name", COMPILED_NAMES)
    def test_it_matches_the_bordered_solves_of_scipy_and_the_direct_solve(
        self, monkeypatch: pytest.MonkeyPatch, name: SolverStr, sides: list[str]
    ) -> None:
        import bores.solvers.linear.system as system

        workspace = make_aquifer_workspace(sides=sides)
        terms = system.get_aquifer_low_rank(workspace=workspace)
        assert terms is not None and terms.size >= len(sides)

        direct, _ = solve_update(
            workspace=workspace,
            options=NewtonOptions(linear_solver="direct", linear_tolerance=1e-13),
        )
        scipy_update, _ = solve_update(
            workspace=workspace,
            options=NewtonOptions(
                linear_solver=name, linear_tolerance=1e-12, use_compiled_solver=False
            ),
        )
        seen: list[object] = []
        real = system.krylov_solver

        def spy(**kwargs: object):
            seen.append(kwargs["update"])
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        compiled, result = solve_update(
            workspace=workspace, options=NewtonOptions(linear_solver=name, linear_tolerance=1e-12)
        )
        assert seen and all(update is not None for update in seen)
        np.testing.assert_allclose(scipy_update, direct, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(compiled, direct, rtol=1e-6, atol=1e-9)
        assert result.iterations > 0
        assert result.residual_norm < 1e-10

    def test_the_residual_is_the_one_of_the_system_with_the_coupling(self) -> None:
        workspace = make_aquifer_workspace(sides=["west", "east"])
        options = NewtonOptions(linear_solver="bicgstab", linear_tolerance=1e-9)
        update, result = solve_update(workspace=workspace, options=options)
        scipy_update, scipy_result = solve_update(
            workspace=workspace,
            options=NewtonOptions(
                linear_solver="bicgstab", linear_tolerance=1e-9, use_compiled_solver=False
            ),
        )
        assert 0.0 < result.residual_norm <= 1e-8
        assert scipy_result.residual_norm <= 1e-8
        np.testing.assert_allclose(update, scipy_update, rtol=1e-5, atol=1e-8)

    def test_a_border_above_the_size_limit_is_solved_by_scipy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.solvers.linear.system as system

        workspace = make_aquifer_workspace(sides=["west"])
        direct, _ = solve_update(
            workspace=workspace,
            options=NewtonOptions(linear_solver="direct", linear_tolerance=1e-13),
        )
        real = system.krylov_solver
        calls: list[object] = []

        def spy(**kwargs: object):
            calls.append(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(system, "krylov_solver", spy)
        limited, result = solve_update(
            workspace=workspace,
            options=NewtonOptions(
                linear_solver="bicgstab", linear_tolerance=1e-12, compiled_border_size_limit=1
            ),
        )
        assert not calls
        np.testing.assert_allclose(limited, direct, rtol=1e-6, atol=1e-9)
        assert result.residual_norm < 1e-10

        solve_update(
            workspace=workspace,
            options=NewtonOptions(linear_solver="bicgstab", linear_tolerance=1e-12),
        )
        assert calls

    @pytest.mark.parametrize("name", ["bicgstab", "gmres"])
    def test_a_reused_factorization_gives_the_same_update_as_a_fresh_one(self, name: str) -> None:
        import bores.solvers.linear.system as system

        workspace = make_aquifer_workspace(sides=["west", "east"])
        options = NewtonOptions(
            linear_solver=name,
            linear_tolerance=1e-12,
            reuse_factorization=True,
            factorization_refresh_iterations=100,
        )
        memory = system.LinearSolveMemory()
        first = solve_linear_system(workspace=workspace, newton_options=options, memory=memory)
        assert memory.factorization is not None
        kept = memory.factorization
        # The next iteration's matrix and coupling differ a little from the factored ones
        workspace.state.x[:, 0] *= 1.002
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        solve_linear_system(workspace=workspace, newton_options=options, memory=memory)
        assert memory.factorization is kept
        reused = workspace.system.update.copy()

        direct, _ = solve_update(
            workspace=workspace,
            options=NewtonOptions(linear_solver="direct", linear_tolerance=1e-13),
        )
        np.testing.assert_allclose(reused, direct, rtol=1e-6, atol=1e-9)
        assert first.residual_norm < 1e-10


class TestCompiledSolveOfALargeSystemWithAquifer:
    """The compiled solve of a large block system with dense aquifer coupling against SciPy's
    bordered solve and the direct one."""

    SHAPE = (50, 50, 10)

    @pytest.fixture(scope="class")
    def large(self) -> tuple[BorderedSystem, sparse.csr_array, np.ndarray, np.ndarray]:
        """The system, its bordered matrix and right-hand side, and the direct solution."""
        from scipy.sparse.linalg import spsolve

        from bores.solvers.linear.system import build_bordered_matrix

        system = make_bordered_system(shape=self.SHAPE, aquifer_sides=2)
        bordered = build_bordered_matrix(matrix=system.matrix, border=system.border)
        extended = np.concatenate([system.rhs, np.zeros(system.border.u.shape[1])])
        direct = spsolve(bordered.tocsc(), extended)[: system.rhs.shape[0]]
        return system, bordered, extended, direct

    @pytest.mark.slow
    @pytest.mark.parametrize("name", COMPILED_NAMES)
    def test_it_agrees_with_the_bordered_solves_and_is_faster_than_scipy(
        self,
        name: SolverStr,
        large: tuple[BorderedSystem, sparse.csr_array, np.ndarray, np.ndarray],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import time

        from bores.solvers.linear.krylov import LowRankUpdate
        from bores.solvers.linear.krylov import solve_system as solve_compiled
        from bores.solvers.linear.legacy_preconditioners import build_preconditioner
        from bores.solvers.linear.legacy_solvers import solve_system as solve_scipy
        from bores.solvers.linear.system import make_bordered_preconditioner

        system, bordered, extended, direct = large
        border = system.border
        size = system.rhs.shape[0]
        tolerance = 1e-10

        update = LowRankUpdate(u=border.u, v=border.v, rate_derivatives=border.rate_derivatives)
        solve_compiled(
            blocked=system.sparse_part,
            rhs=system.rhs,
            solver=name,
            tolerance=1e-3,
            maximum_iterations=50,
            update=update,
        )  # compiled before the clock starts
        started = time.perf_counter()
        compiled = solve_compiled(
            blocked=system.sparse_part,
            rhs=system.rhs,
            solver=name,
            tolerance=tolerance,
            maximum_iterations=200,
            update=update,
        )
        compiled_seconds = time.perf_counter() - started
        assert compiled is not None

        started = time.perf_counter()
        preconditioner = make_bordered_preconditioner(
            inner=build_preconditioner(
                name="block_ilu",
                matrix=system.matrix,
                block_size=3,
                blocked=sparse_bsr(system.matrix),
            ),
            border=border,
        )
        scipy_solution = solve_scipy(
            bordered,
            extended,
            maximum_iterations=200,
            rtol=tolerance,
            atol=tolerance * float(np.linalg.norm(extended)),
            solver=name,
            preconditioner=preconditioner,
            block_size=3,
        )[:size]
        scipy_seconds = time.perf_counter() - started

        np.testing.assert_allclose(compiled.solution, direct, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(scipy_solution, direct, rtol=1e-6, atol=1e-8)
        assert compiled.residual_norm <= 10 * tolerance
        assert compiled.iterations < 200
        with capsys.disabled():
            print(
                f"\n{name}: n={size} m={border.u.shape[1]} iterations={compiled.iterations} "
                f"compiled={compiled_seconds:.2f}s scipy={scipy_seconds:.2f}s "
                f"speedup={scipy_seconds / compiled_seconds:.1f}x"
            )
        assert compiled_seconds < scipy_seconds


def sparse_bsr(matrix: sparse.csr_array) -> sparse.bsr_array:
    """The matrix as 3x3 blocks."""
    return sparse.bsr_array(matrix, blocksize=(3, 3))
