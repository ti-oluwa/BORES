"""Tests for `bores.solvers.linear.preconditioners.cpr`."""

import numba
import numpy as np
import pytest

from bores.solvers.linear import status
from bores.solvers.linear.border import EMPTY_BORDER
from bores.solvers.linear.krylov.dispatch import DEFAULT_PARAMETERS, krylov_solve
from bores.solvers.linear.preconditioners.data import KINDS, get_preconditioner_parameters
from bores.solvers.linear.preconditioners.dispatch import setup_preconditioner
from tests.solvers.linear.factories import make_grid_matrix, make_operator, make_right_hand_side

NAMES = pytest.mark.parametrize("name", sorted(KINDS))

MULTIGRID = get_preconditioner_parameters(direct_pressure_operations=0)
"""Parameters under which the pressure equations of CPR go to the multigrid at any size."""


class TestCpr:
    """The constrained pressure residual preconditioner."""

    def test_it_takes_fewer_iterations_than_ilu_on_a_layered_system(self) -> None:
        matrix = make_grid_matrix(
            shape=(16, 16, 8), size=3, seed=2, heterogeneity=1.5, vertical=0.05
        )
        rhs = make_right_hand_side(matrix=matrix)
        counts = {}
        for name in ("block_ilu0", "cpr"):
            workspace, data_matrix, result, _ = make_operator(matrix=matrix, name=name)
            solved = krylov_solve(
                workspace=workspace,
                matrix=data_matrix,
                data=result.data,
                border=EMPTY_BORDER,
                rhs=rhs,
                solver="bicgstab",
                tolerance=1e-8,
                maximum_iterations=300,
                parameters=DEFAULT_PARAMETERS["bicgstab"],
            )
            assert solved.code == status.CONVERGED
            counts[name] = solved.iterations

        assert counts["cpr"] < counts["block_ilu0"]

    def test_with_one_unknown_the_multigrid_preconditioner_is_the_pressure_stage_of_cpr(
        self,
    ) -> None:
        matrix = make_grid_matrix(shape=(10, 10, 4), size=1, seed=3)
        _, _, cpr, apply_cpr = make_operator(matrix=matrix, name="cpr", parameters=MULTIGRID)
        _, _, _, apply_amg = make_operator(matrix=matrix, name="amg")
        rhs = make_right_hand_side(matrix=matrix)

        apply_cpr(rhs)

        np.testing.assert_allclose(
            apply_amg(rhs), cpr.data.amg.solution[: rhs.shape[0]], rtol=1e-12, atol=1e-14
        )

    @pytest.mark.parametrize("smoother", ["gauss_seidel", "jacobi"])
    @NAMES
    def test_each_preconditioner_solves_a_three_unknown_system(
        self, name: str, smoother: str
    ) -> None:
        matrix = make_grid_matrix(shape=(10, 10, 4), size=3, seed=4, heterogeneity=0.5)
        rhs = make_right_hand_side(matrix=matrix)
        workspace, data_matrix, result, _ = make_operator(
            matrix=matrix, name=name, smoother=smoother
        )

        solved = krylov_solve(
            workspace=workspace,
            matrix=data_matrix,
            data=result.data,
            border=EMPTY_BORDER,
            rhs=rhs,
            solver="gmres",
            tolerance=1e-8,
            maximum_iterations=400,
            parameters=DEFAULT_PARAMETERS["gmres"],
        )

        assert solved.code == status.CONVERGED
        residual = np.linalg.norm(matrix.to_scipy() @ solved.solution - rhs)
        assert residual <= 1e-7 * np.linalg.norm(rhs)

    def test_the_sweep_before_the_pressure_solve_is_composed_with_the_two_stages(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 3), size=3, seed=9, heterogeneity=0.5)
        rhs = make_right_hand_side(matrix=matrix)
        *_, apply_two_stage = make_operator(matrix=matrix, name="cpr")
        *_, apply_ilu = make_operator(matrix=matrix, name="block_ilu0")
        *_, apply_three_stage = make_operator(
            matrix=matrix,
            name="cpr",
            parameters=get_preconditioner_parameters(pre_sweep=True),
        )

        first = apply_ilu(rhs)
        expected = first + apply_two_stage(rhs - matrix.to_scipy() @ first)

        np.testing.assert_allclose(apply_three_stage(rhs), expected, rtol=1e-10, atol=1e-12)

    def test_a_cell_whose_block_cannot_be_inverted_gets_unit_weights_and_a_notice(self) -> None:
        matrix = make_grid_matrix(shape=(6, 6, 2), size=3, seed=5)
        workspace = matrix.make_workspace()
        values = matrix.values.copy()
        values[workspace.diagonal_slots[10]] = 0.0
        data_matrix = workspace.get_matrix(values=values)

        result = setup_preconditioner(workspace=workspace, matrix=data_matrix, name="cpr")

        assert result.notices & status.PRESSURE_WEIGHT_NOTICE
        np.testing.assert_array_equal(result.data.weights[10], np.ones(3))

    def test_the_solve_is_the_same_bits_on_any_number_of_threads(self) -> None:
        matrix = make_grid_matrix(shape=(24, 24, 8), size=3, seed=6, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)
        solutions = []
        kept = numba.get_num_threads()
        try:
            for threads in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
                numba.set_num_threads(threads)
                workspace, data_matrix, result, _ = make_operator(
                    matrix=matrix, name="cpr", smoother="jacobi"
                )
                solved = krylov_solve(
                    workspace=workspace,
                    matrix=data_matrix,
                    data=result.data,
                    border=EMPTY_BORDER,
                    rhs=rhs,
                    solver="bicgstab",
                    tolerance=1e-8,
                    maximum_iterations=100,
                    parameters=DEFAULT_PARAMETERS["bicgstab"],
                )
                solutions.append(solved.solution.copy())
        finally:
            numba.set_num_threads(kept)

        np.testing.assert_array_equal(solutions[0], solutions[1])


class TestPressureSystem:
    """What a setup makes of the blocks for the pressure stage."""

    def test_the_pressure_matrix_is_the_weighted_pressure_column(self) -> None:
        matrix = make_grid_matrix(shape=(6, 6, 2), size=3, seed=7, heterogeneity=0.5)
        workspace = matrix.make_workspace()
        data_matrix = workspace.get_matrix(values=matrix.values)

        result = setup_preconditioner(
            workspace=workspace, matrix=data_matrix, name="cpr", parameters=MULTIGRID
        )

        weights = result.data.weights
        np.testing.assert_array_equal(result.data.pressure_column, matrix.values[:, :, 0])
        rows = np.repeat(np.arange(workspace.n_rows), np.diff(matrix.indptr))
        expected = np.einsum("ea,ea->e", weights[rows], matrix.values[:, :, 0])
        entries = matrix.values.shape[0]
        np.testing.assert_allclose(
            result.data.amg.values[:entries, 0, 0], expected, rtol=1e-13, atol=0.0
        )

    def test_a_kept_pressure_solve_refreshes_the_second_stage_alone(self) -> None:
        matrix = make_grid_matrix(shape=(6, 6, 2), size=3, seed=8, heterogeneity=0.5)
        workspace = matrix.make_workspace()
        first = setup_preconditioner(
            workspace=workspace, matrix=workspace.get_matrix(values=matrix.values), name="cpr"
        )
        hierarchy = first.data.amg.values.copy()
        weights = first.data.weights.copy()
        factors = first.data.factors.copy()
        changed = matrix.values * 2.0
        changed[:, :, 0] *= 3.0

        second = setup_preconditioner(
            workspace=workspace,
            matrix=workspace.get_matrix(values=changed),
            name="cpr",
            keep_pressure=True,
        )

        assert second.code == status.CONVERGED
        np.testing.assert_array_equal(second.data.amg.values, hierarchy)
        np.testing.assert_array_equal(second.data.weights, weights)
        np.testing.assert_array_equal(second.data.pressure_column, changed[:, :, 0])
        assert not np.array_equal(second.data.factors, factors)
