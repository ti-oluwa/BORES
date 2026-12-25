"""Tests for `bores.solvers.unknowns.ratio_limits`: DRSDT and DRVDT."""

import numpy as np
import pytest

from bores.solvers.assembly.assembly import begin_step
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_limited_workspace
from tests.solvers.scenarios import switch_to_saturated_gas

OIL = 0
TIME_STEP = 2.0


def with_free_gas(workspace: SolverWorkspace, *, gas_saturation: float = 0.1) -> SolverWorkspace:
    """Puts every row of the workspace in the saturated regime with free gas."""
    switch_to_saturated_gas(workspace, gas_saturation=gas_saturation)
    # The ratios a step starts from are those of the state it starts in
    evaluate_properties(workspace=workspace)
    workspace.state.step_start_solution_gor[:] = workspace.properties.ratios[:, OIL]
    workspace.state.step_start_vaporized_oil_ratio[:] = workspace.properties.ratios[:, 2]
    return workspace


def rs_of(workspace: SolverWorkspace) -> np.ndarray:
    evaluate_properties(workspace=workspace)
    return workspace.properties.ratios[:, OIL].copy()


class TestDissolvedGasLimit:
    def test_a_huge_limit_is_the_same_as_none(self) -> None:
        free = with_free_gas(make_limited_workspace(name="three_phase"))
        limited = with_free_gas(
            make_limited_workspace(name="three_phase", maximum_solution_gor_increase_rate=1e12)
        )
        begin_step(workspace=free, time_step_size=TIME_STEP)
        begin_step(workspace=limited, time_step_size=TIME_STEP)
        for name in ("mass", "ratios", "volume_factors", "mobilities"):
            np.testing.assert_array_equal(
                getattr(limited.properties, name), getattr(free.properties, name)
            )

    @pytest.mark.parametrize("rate", [0.0, 3.0])
    def test_rising_pressure_cannot_take_more_gas_into_solution_than_the_limit(
        self, rate: float
    ) -> None:
        workspace = with_free_gas(
            make_limited_workspace(name="three_phase", maximum_solution_gor_increase_rate=rate)
        )
        start = rs_of(workspace)
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 1.2
        np.testing.assert_allclose(rs_of(workspace), start + rate * TIME_STEP, rtol=1e-12)

    def test_falling_pressure_frees_gas_whatever_the_limit(self) -> None:
        workspace = with_free_gas(
            make_limited_workspace(name="three_phase", maximum_solution_gor_increase_rate=0.0)
        )
        start = rs_of(workspace)
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 0.8
        rs = rs_of(workspace)
        curve = workspace.pvt_cache.saturated_solution_gas_oil_ratio[
            workspace.topology.active.row_to_cell
        ]
        np.testing.assert_allclose(rs, curve, rtol=1e-12)
        assert (rs < start).all()

    def test_the_value_of_an_accepted_step_is_what_the_next_one_is_limited_from(self) -> None:
        from bores.solvers.unknowns.ratio_limits import commit_ratios

        workspace = with_free_gas(
            make_limited_workspace(name="three_phase", maximum_solution_gor_increase_rate=0.0)
        )
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 0.8
        lower = rs_of(workspace)
        commit_ratios(workspace=workspace)
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 1.5
        np.testing.assert_allclose(rs_of(workspace), lower, rtol=1e-12)

    def test_a_limited_cell_has_oil_properties_at_its_limited_ratio_and_no_ratio_slope(
        self,
    ) -> None:
        workspace = with_free_gas(
            make_limited_workspace(name="three_phase", maximum_solution_gor_increase_rate=0.0)
        )._replace(detailed_rows=None)
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 1.2
        evaluate_properties(workspace=workspace)
        properties = workspace.properties
        assert (properties.ratio_derivatives[:, OIL, 0] == 0.0).all()
        # the oil volume factor follows pressure at the fixed ratio
        pressure = workspace.state.x[:, 0].copy()
        step = 1e-4 * pressure
        values = []
        for sign in (1.0, -1.0):
            workspace.state.x[:, 0] = pressure + sign * step
            evaluate_properties(workspace=workspace)
            values.append(workspace.properties.volume_factors[:, OIL].copy())
        workspace.state.x[:, 0] = pressure
        evaluate_properties(workspace=workspace)
        numeric = (values[0] - values[1]) / (2.0 * step)
        np.testing.assert_allclose(
            properties.volume_factor_derivatives[:, OIL, 0], numeric, rtol=1e-2, atol=1e-12
        )

    def test_free_limits_only_cells_that_held_free_gas_at_the_step_start(self) -> None:
        workspace = with_free_gas(
            make_limited_workspace(
                name="three_phase",
                maximum_solution_gor_increase_rate=0.0,
                solution_gor_limit_applies_to_all_cells=False,
            )
        )
        half = workspace.state.x.shape[0] // 2
        # Start below the top of the PVT tables, so that pressure has room to rise
        workspace.state.x[:, 0] *= 0.5
        workspace.state.x[:half, workspace.phase_system.switch_column] = 0.0
        start = rs_of(workspace)
        workspace.state.step_start_solution_gor[:] = start
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 1.2
        rs = rs_of(workspace)
        np.testing.assert_allclose(rs[half:], start[half:], rtol=1e-12)
        assert (rs[:half] > start[:half]).all()


class TestVaporizedOilLimit:
    GAS = 2

    @staticmethod
    def workspace(rate: float) -> SolverWorkspace:
        workspace = with_free_gas(
            make_limited_workspace(
                name="wet_gas", maximum_vaporized_oil_gas_ratio_increase_rate=rate
            )
        )
        workspace.state.x[:, 0] *= 0.5
        evaluate_properties(workspace=workspace)
        workspace.state.step_start_vaporized_oil_ratio[:] = workspace.properties.ratios[:, 2]
        return workspace

    def rv_of(self, workspace: SolverWorkspace) -> np.ndarray:
        evaluate_properties(workspace=workspace)
        return workspace.properties.ratios[:, self.GAS].copy()

    @pytest.mark.parametrize("rate", [0.0, 1e-5])
    def test_rising_pressure_cannot_vaporize_more_oil_than_the_limit(self, rate: float) -> None:
        workspace = self.workspace(rate)
        start = self.rv_of(workspace)
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= 1.2
        rv = self.rv_of(workspace)
        assert (workspace.pvt_cache.saturated_vaporized_oil_gas_ratio > start + 1e-12).any()
        expected = np.minimum(
            workspace.pvt_cache.saturated_vaporized_oil_gas_ratio[
                workspace.topology.active.row_to_cell
            ],
            start + rate * TIME_STEP,
        )
        np.testing.assert_allclose(rv, expected, rtol=1e-9)
        assert (rv <= start + rate * TIME_STEP + 1e-12).all()


class TestCappedCellsEvaluatedInOnePass:
    """A capped cell is evaluated once, as an undersaturated oil (gas) at its ceiling."""

    @pytest.mark.parametrize(
        ("case", "limits", "pressure_factor"),
        [
            ("three_phase", {"maximum_solution_gor_increase_rate": 0.0}, 1.2),
            ("three_phase", {"maximum_solution_gor_increase_rate": 3.0}, 1.2),
            ("wet_gas", {"maximum_vaporized_oil_gas_ratio_increase_rate": 0.0}, 1.2),
        ],
    )
    def test_the_pvt_is_evaluated_once_and_the_capped_cells_sit_at_their_ceiling(
        self,
        monkeypatch: pytest.MonkeyPatch,
        case: str,
        limits: dict,
        pressure_factor: float,
    ) -> None:
        import bores.solvers.assembly.properties as properties_module

        if case == "wet_gas":
            workspace = TestVaporizedOilLimit.workspace(
                limits["maximum_vaporized_oil_gas_ratio_increase_rate"]
            )
        else:
            workspace = with_free_gas(make_limited_workspace(name=case, **limits))
        begin_step(workspace=workspace, time_step_size=TIME_STEP)
        workspace.state.x[:, 0] *= pressure_factor

        original = properties_module.compute_pvt_cache
        calls = []

        def counted(**arguments):
            calls.append(arguments)
            return original(**arguments)

        monkeypatch.setattr(properties_module, "compute_pvt_cache", counted)
        evaluate_properties(workspace=workspace)
        assert len(calls) == 1

        cache = workspace.pvt_cache
        cells = workspace.topology.active.row_to_cell
        if case == "wet_gas":
            ceiling = workspace.state.vaporized_oil_ratio_ceiling
            saturated, effective = (
                cache.saturated_vaporized_oil_gas_ratio[cells],
                cache.vaporized_oil_gas_ratio[cells],
            )
            slope = cache.drv_dp[cells]
        else:
            ceiling = workspace.state.solution_gor_ceiling
            saturated, effective = (
                cache.saturated_solution_gas_oil_ratio[cells],
                cache.solution_gas_oil_ratio[cells],
            )
            slope = cache.drs_dp[cells]
        capped = (workspace.state.tag == VariableTag.SATURATED) & (
            saturated > ceiling * (1.0 + 1e-9) + 1e-9
        )
        assert capped.any()
        np.testing.assert_allclose(effective[capped], ceiling[capped], rtol=1e-12)
        assert (slope[capped] == 0.0).all()
