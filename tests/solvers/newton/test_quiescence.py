"""A quiescent start takes the initial state's own flow off every residual."""

import numpy as np
import pytest

from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.newton.quiescence import compute_quiescent_source
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_bounded_case


def make_unbalanced_workspace() -> SolverWorkspace:
    _, workspace = make_bounded_case(name="three_phase", sides={})
    workspace.state.x[:, 0] += np.linspace(0.0, 80.0, workspace.state.x.shape[0])
    return workspace


def assembled_residual(workspace: SolverWorkspace) -> np.ndarray:
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=1.0)
    return workspace.system.residual.copy()


class TestQuiescentStart:
    def test_a_state_that_is_not_in_balance_has_a_residual_without_it(self) -> None:
        residual = assembled_residual(make_unbalanced_workspace())
        assert np.abs(residual).max() > 1e-3

    def test_with_it_the_unbalanced_state_is_at_rest(self) -> None:
        workspace = make_unbalanced_workspace()
        plain = assembled_residual(workspace)
        quiet = workspace._replace(quiescent_source=np.zeros_like(plain))
        compute_quiescent_source(workspace=quiet)
        assert np.abs(assembled_residual(quiet)).max() < 1e-9 * np.abs(plain).max()

    def test_it_adds_to_a_change_from_the_start_instead_of_hiding_it(self) -> None:
        workspace = make_unbalanced_workspace()
        quiet = workspace._replace(quiescent_source=np.zeros_like(workspace.system.residual))
        compute_quiescent_source(workspace=quiet)
        rest = assembled_residual(quiet)
        quiet.state.x[0, 0] += 100.0  # a disturbance after the source was taken
        disturbed = assembled_residual(quiet)
        assert np.abs(disturbed - rest).max() > 1e-3

    def test_nothing_is_stored_unless_the_case_asked(self) -> None:
        workspace = make_unbalanced_workspace()
        assert workspace.quiescent_source is None
        before = assembled_residual(workspace)
        compute_quiescent_source(workspace=workspace)
        np.testing.assert_array_equal(assembled_residual(workspace), before)


@pytest.mark.parametrize("flag", [True, False])
def test_the_case_option_decides_whether_a_source_exists(flag: bool) -> None:
    import attrs

    from tests.solvers.factories import make_tiny_case

    case, _, _ = make_tiny_case(name="three_phase")
    equilibration = attrs.evolve(case.runspec.equilibration_options, quiescent_start=flag)
    case = attrs.evolve(
        case, runspec=attrs.evolve(case.runspec, equilibration_options=equilibration)
    )
    from bores.solvers.workspace import build_solver_workspace

    _, simulation_workspace, _ = make_tiny_case(name="three_phase")
    workspace = build_solver_workspace(case=case, simulation_workspace=simulation_workspace)
    assert (workspace.quiescent_source is not None) is flag
