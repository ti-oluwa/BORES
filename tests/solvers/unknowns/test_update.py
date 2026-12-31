"""Tests for `bores.solvers.unknowns.update`."""

import numpy as np
import pytest

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.unknowns.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import Scenario, prepare_workspace, restore_workspace

OPTIONS = NewtonOptions()

VAPORIZED_OIL_DERIVATIVES = ("pvt.dbg_drv", "pvt.dμg_drv", "pvt.dρg_drv")
"""Derivatives in `Rv`, not a variable where the gas is saturated. Nothing writes them there, and
with water vapor what they hold depends on the evaluations before."""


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


@pytest.mark.integration
class TestPartialEvaluation:
    """Evaluating only the rows an update switched gives what evaluating every row gives."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_properties_are_the_same_bits_as_a_full_evaluation(
        self, workspace: SolverWorkspace, seed: int
    ) -> None:
        if workspace.phase_system.switch_column < 0:
            pytest.skip("No switching tests without a gas column to switch")
        begin_step(workspace=workspace)
        rng = np.random.default_rng(seed)
        update = workspace.system.update
        column = workspace.phase_system.switch_column
        state = workspace.state
        switches = 0
        # Repeated, so that saturations walk out of their range a limited change at a time
        for _ in range(6):
            update[:] = 0.0
            picked = rng.random(update.shape[0]) < 0.4
            scale = 10.0 * np.maximum(np.abs(state.x[picked, column]), 1.0)
            update[picked, column] = rng.choice([-1.0, 1.0], size=int(picked.sum())) * scale
            state.last_update_reusable[0] = True
            result = update_variables(workspace=workspace, relaxation=1.0, newton_options=OPTIONS)
            switches += result.switches
            assert state.properties_current[0]

            partial = copy_evaluation(workspace=workspace)
            state.properties_current[0] = False
            evaluate_properties(workspace=workspace)
            full = copy_evaluation(workspace=workspace)
            for name, values in full.items():
                left = partial[name]
                if name in VAPORIZED_OIL_DERIVATIVES:
                    read = ~workspace.regime_buffers[1]
                    left, values = left[read], values[read]
                np.testing.assert_array_equal(left, values, err_msg=name)

        if switches == 0:
            pytest.skip("No row of this scenario switched")


def copy_evaluation(*, workspace: SolverWorkspace) -> dict[str, np.ndarray]:
    """Every array an evaluation leaves."""
    kept = {}
    for group, holder in (
        ("properties", workspace.properties),
        ("pvt", workspace.pvt_cache),
        ("satfunc", workspace.satfunc_cache),
    ):
        for name, value in holder._asdict().items():
            if isinstance(value, np.ndarray):
                kept[f"{group}.{name}"] = value.copy()

    state = workspace.inputs.reservoir
    for name in ("water_saturation", "oil_saturation", "gas_saturation", "solution_gor"):
        kept[f"state.{name}"] = getattr(state, name).copy()

    if workspace.packed_rows is not None:
        kept["packed"] = workspace.packed_rows.values.copy()
    return kept
