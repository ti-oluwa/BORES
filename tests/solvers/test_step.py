"""Tests for `bores.solvers.step`."""

import numpy as np

from bores.simulation.options import NewtonOptions
from bores.solvers.newton import NewtonFailure
from bores.solvers.step import solve_timestep
from tests.solvers.factories import make_case_with_wells


class TestSolveTimestep:
    def test_a_converged_step_leaves_the_new_state(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        start = workspace.state.x.copy()
        result = solve_timestep(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.converged
        assert not np.array_equal(workspace.state.x, start)

    def test_a_failed_step_puts_the_state_back(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        x, tag = workspace.state.x.copy(), workspace.state.tag.copy()
        result = solve_timestep(
            workspace=workspace,
            time_step_size=30.0,
            time=30.0,
            newton_options=NewtonOptions(maximum_newton_iterations=2),
        )
        assert not result.converged
        np.testing.assert_array_equal(workspace.state.x, x)
        np.testing.assert_array_equal(workspace.state.tag, tag)

    def test_a_pressure_change_over_the_limit_refuses_a_converged_step(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        x = workspace.state.x.copy()
        result = solve_timestep(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(),
            maximum_pressure_change=1.0,
        )
        assert not result.converged
        assert result.reason is NewtonFailure.STEP_LIMIT
        np.testing.assert_array_equal(workspace.state.x, x)

    def test_a_retry_after_a_failure_matches_a_direct_run_of_the_same_step(self) -> None:
        _, direct = make_case_with_wells(name="three_phase")
        solve_timestep(
            workspace=direct, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        _, retried = make_case_with_wells(name="three_phase")
        solve_timestep(
            workspace=retried,
            time_step_size=30.0,
            time=30.0,
            newton_options=NewtonOptions(maximum_newton_iterations=2),
        )
        solve_timestep(
            workspace=retried, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        np.testing.assert_allclose(retried.state.x, direct.state.x, rtol=1e-12)
