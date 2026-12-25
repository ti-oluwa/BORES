"""Tests for `bores.solvers.unknowns.update`."""

import numpy as np
import pytest

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.unknowns.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import Scenario, prepare_workspace, restore_workspace

OPTIONS = NewtonOptions()


@pytest.mark.integration
class TestUpdateLimits:
    """Whatever the linear solve returned, one update stays inside the limits."""

    def test_pressure_and_saturation_changes_stay_within_their_limits(
        self, workspace: SolverWorkspace
    ) -> None:
        rng = np.random.default_rng(2)
        begin_step(workspace=workspace)
        pressure = workspace.state.x[:, 0].copy()
        update = workspace.system.update
        update[:] = rng.normal(size=update.shape)
        update[:, 0] *= 5.0 * pressure
        result = update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        applied = workspace.state.applied_update
        assert np.all(
            np.abs(applied[:, 0])
            <= OPTIONS.maximum_pressure_change_relative * pressure * (1 + 1e-12)
        )
        assert result.maximum_saturation_change <= OPTIONS.maximum_newton_saturation_change + 1e-12
        assert np.all(np.isfinite(workspace.state.x))

    def test_the_next_assembly_is_finite_after_an_update(self, workspace: SolverWorkspace) -> None:
        rng = np.random.default_rng(4)
        begin_step(workspace=workspace)
        workspace.system.update[:] = 1e-3 * rng.normal(size=workspace.system.update.shape)
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        assemble_system(workspace=workspace, time_step_size=1.0)
        assert np.all(np.isfinite(workspace.system.residual))
        assert np.all(np.isfinite(workspace.system.block_values))


@pytest.mark.integration
class TestUpdateSwitches:
    """An update that takes a ratio past its curve switches the row to free gas."""

    def test_oil_pushed_past_its_bubble_point_gets_free_gas(self) -> None:
        workspace, saved = prepare_workspace(Scenario("three_phase", None))
        try:
            begin_step(workspace=workspace)
            curve = workspace.pvt_cache.saturated_solution_gas_oil_ratio[
                workspace.topology.active.row_to_cell
            ]
            update = workspace.system.update
            update[:] = 0.0
            update[:, workspace.phase_system.switch_column] = 10.0 * curve
            result = update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
            assert result.switches == workspace.state.x.shape[0]
            assert np.all(workspace.state.tag == VariableTag.SATURATED)
            assert np.all(workspace.state.x[:, workspace.phase_system.switch_column] >= 0.0)
            assert np.all(workspace.state.switch_count == 1)
        finally:
            restore_workspace(workspace, saved)


@pytest.mark.integration
class TestUpdateAfterASwitchingUpdate:
    """Only the curves the switching tests read are evaluated once an update was not reusable."""

    @staticmethod
    def record_evaluations(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
        import bores.solvers.unknowns.update as update_module

        curves_only: list[bool] = []
        original = update_module.evaluate_properties

        def recorded(**kwargs: object) -> object:
            curves_only.append(bool(kwargs.get("curves_only")))
            return original(**kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(update_module, "evaluate_properties", recorded)
        return curves_only

    def test_an_update_after_a_reusable_one_evaluates_everything_and_after_another_the_curves(
        self, workspace: SolverWorkspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if workspace.phase_system.switch_column < 0:
            pytest.skip("No switching tests without a gas column to switch")
        begin_step(workspace=workspace)
        workspace.state.last_update_reusable[0] = True
        evaluations = self.record_evaluations(monkeypatch)
        workspace.system.update[:] = 0.0
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        workspace.state.last_update_reusable[0] = False
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        assert evaluations == [False, True]

    def test_curves_only_never_leaves_the_next_assembly_to_reuse_stale_properties(
        self, workspace: SolverWorkspace
    ) -> None:
        begin_step(workspace=workspace)
        workspace.state.last_update_reusable[0] = False
        workspace.system.update[:] = 0.0
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        assert not workspace.state.properties_current[0]

    def test_an_update_that_changes_nothing_is_reusable_and_keeps_its_evaluation_for_the_assembly(
        self, workspace: SolverWorkspace
    ) -> None:
        if workspace.phase_system.switch_column < 0:
            pytest.skip("No switching tests without a gas column to switch")
        begin_step(workspace=workspace)
        workspace.state.last_update_reusable[0] = True
        workspace.system.update[:] = 0.0
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        state = workspace.state
        assert state.last_update_reusable[0]
        assert state.properties_current[0]
        assert state.evaluated[0]
        np.testing.assert_array_equal(state.evaluated_x, state.x)
        np.testing.assert_array_equal(state.evaluated_tag, state.tag)

    def test_a_cheap_update_that_changes_nothing_makes_the_next_one_evaluate_in_full(
        self, workspace: SolverWorkspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if workspace.phase_system.switch_column < 0:
            pytest.skip("No switching tests without a gas column to switch")
        begin_step(workspace=workspace)
        workspace.state.last_update_reusable[0] = False
        evaluations = self.record_evaluations(monkeypatch)
        workspace.system.update[:] = 0.0
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        assert workspace.state.last_update_reusable[0]
        assert not workspace.state.properties_current[0]
        update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
        assert evaluations == [True, False]

    def test_the_choice_of_evaluation_carries_over_to_the_next_step(
        self, workspace: SolverWorkspace
    ) -> None:
        begin_step(workspace=workspace)
        workspace.state.last_update_reusable[0] = False
        begin_step(workspace=workspace)
        assert not workspace.state.last_update_reusable[0]
