"""Tests for `bores.solvers.linear`."""

import numpy as np
import pytest

from bores.simulation.options import NewtonOptions
from bores.solvers.assembly import assemble_system, begin_step
from bores.solvers.linear import build_jacobian_matrix, solve_direct
from bores.solvers.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import SCENARIOS, prepare_workspace, restore_workspace
from tests.solvers.test_assembly import dense_jacobian

TIME_STEP = 0.5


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
        result = solve_direct(workspace=assembled)
        update = assembled.system.update.ravel()
        expected = np.linalg.solve(dense_jacobian(assembled), -assembled.system.residual.ravel())
        np.testing.assert_allclose(
            update, expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max()
        )
        assert result.residual_norm < 1e-10

    def test_a_newton_step_reduces_the_residual(self, assembled: SolverWorkspace) -> None:
        before = np.linalg.norm(assembled.system.residual)
        solve_direct(workspace=assembled)
        update_variables(workspace=assembled, relaxation=1.0, newton_options=NewtonOptions())
        assemble_system(workspace=assembled, time_step_size=TIME_STEP)
        assert np.linalg.norm(assembled.system.residual) < 0.5 * before
