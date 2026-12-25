"""Tests for `bores.solvers.newton.newton`."""

import types

import attrs
import numpy as np
import pytest

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import begin_step
from bores.solvers.newton import newton
from bores.solvers.newton.newton import NewtonFailure, _rings, run_newton
from tests.solvers.factories import make_case_with_bhp_wells, make_case_with_wells


class TestConvergence:
    def test_a_small_step_converges_within_the_tolerance(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        options = NewtonOptions()
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=options
        )
        assert result.converged
        assert result.reason is None
        assert result.iterations <= 5
        assert result.report.cnv.max() <= options.newton_tolerance
        assert result.report.mass_balance.max() <= options.newton_tolerance

    def test_separate_tolerances_for_cnv_and_the_mass_balance_are_held(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        options = NewtonOptions(
            newton_tolerance=1e-2, mass_balance_tolerance=1e-7, relaxed_newton_tolerance=1.0
        )
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=options
        )
        assert result.converged
        assert result.report.mass_balance.max() <= 1e-7
        assert result.report.cnv.max() <= 1.0

    def test_a_step_with_bottom_hole_pressure_wells_converges(self) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="three_phase", producer_bhp=2500.0, injector_bhp=6500.0
        )
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace, time_step_size=2.0, time=2.0, newton_options=NewtonOptions()
        )
        assert result.converged

    def test_the_update_moves_the_state(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        run_newton(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert not np.array_equal(workspace.state.x, workspace.state.step_start_x)


class TestMinimumIterations:
    @pytest.mark.parametrize(("minimum", "expected"), [(0, 0), (1, 1), (3, 3)])
    def test_a_loose_tolerance_still_takes_the_minimum_number_of_updates(
        self, minimum: int, expected: int
    ) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(
                newton_tolerance=1e-2,
                mass_balance_tolerance=1.0,
                relaxed_newton_tolerance=1e3,
                relaxed_pore_volume_fraction=1.0,
                minimum_newton_iterations=minimum,
            ),
        )
        assert result.converged
        assert result.iterations == expected


class TestFailure:
    def test_too_few_iterations_for_a_large_step_is_reported(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace,
            time_step_size=30.0,
            time=30.0,
            newton_options=NewtonOptions(maximum_newton_iterations=2),
        )
        assert not result.converged
        assert result.reason is NewtonFailure.MAX_ITERATIONS
        assert result.iterations == 2


class TestWellFailure:
    """A well that does not settle fails the iterate, not the run."""

    @staticmethod
    def failing_after(monkeypatch: pytest.MonkeyPatch, *, calls: int) -> None:
        import bores.solvers.newton.newton as newton
        from bores.errors import WellConvergenceError

        real = newton.assemble_iterate
        seen = {"calls": 0}

        def assemble(**kwargs):
            seen["calls"] += 1
            if seen["calls"] > calls:
                raise WellConvergenceError("Well 'INJ': did not settle")
            return real(**kwargs)

        monkeypatch.setattr(newton, "assemble_iterate", assemble)

    @pytest.mark.parametrize("calls", [0, 1])
    def test_it_is_a_failed_step_whether_or_not_an_iterate_was_measured(
        self, monkeypatch: pytest.MonkeyPatch, calls: int
    ) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        self.failing_after(monkeypatch, calls=calls)
        result = run_newton(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert not result.converged
        assert result.reason is NewtonFailure.WELL_SOLVE
        assert (result.report is None) == (calls == 0)


class TestOscillationDetector:
    def test_a_residual_that_returns_to_where_it_was_rings(self) -> None:
        assert _rings([1.0, 0.2], 1.0)

    @pytest.mark.parametrize("history", [[1.0, 0.5], [1.0, 0.1], []])
    def test_a_falling_residual_does_not_ring(self, history: list[float]) -> None:
        latest = history[-1] * 0.5 if history else 1.0
        assert not _rings(history, latest)


class TestPropertiesReuse:
    def test_properties_the_update_made_are_reused_and_equal_a_fresh_evaluation(
        self, monkeypatch
    ) -> None:
        from bores.solvers.assembly import properties

        calls: list[int] = []
        original = properties.compute_pvt_cache

        def counting(**arguments):
            calls.append(1)
            return original(**arguments)

        monkeypatch.setattr(properties, "compute_pvt_cache", counting)
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.converged
        # An evaluation at every assembly and every update, begin_step's one, and one fewer where
        # the update switched nothing
        assert len(calls) < 1 + 2 * result.iterations + 1

        kept = [np.array(array) for array in workspace.properties]
        workspace.state.properties_current[0] = False
        properties.evaluate_properties(workspace=workspace)
        for before, after in zip(kept, workspace.properties, strict=True):
            np.testing.assert_array_equal(before, np.asarray(after))


class TestRelaxation:
    @pytest.mark.parametrize(
        ("residuals", "expected"),
        [
            pytest.param([1.0, 2.0, 0.4, 0.2, 0.1], [1.0, 1.0, 1.0, 1.0], id="one rise"),
            pytest.param([1.0, 0.2, 1.0, 0.2, 0.1], [1.0, 1.0, 0.9, 0.8], id="back and forth"),
        ],
    )
    def test_only_a_residual_that_rings_lowers_the_relaxation(
        self, monkeypatch: pytest.MonkeyPatch, residuals: list[float], expected: list[float]
    ) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        worst_cnv = iter(residuals)
        relaxations: list[float] = []

        def convergence(**_: object) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                finite=True,
                cnv=np.array([next(worst_cnv)]),
                mass_balance=np.array([1.0]),
                pore_volume_fraction_over=np.array([0.0]),
            )

        def update(*, relaxation: float, **_: object) -> types.SimpleNamespace:
            relaxations.append(relaxation)
            return types.SimpleNamespace(
                switches=0, maximum_pressure_change=0.0, maximum_saturation_change=0.0
            )

        monkeypatch.setattr(newton, "assemble_iterate", lambda **_: 0)
        monkeypatch.setattr(newton, "compute_convergence", convergence)
        monkeypatch.setattr(newton, "solve_linear_system", lambda **_: None)
        monkeypatch.setattr(newton, "compute_forcing_term", lambda **_: 0.1)
        monkeypatch.setattr(newton, "update_variables", update)
        result = run_newton(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(
                maximum_newton_iterations=4, newton_tolerance=1e-12, newton_stagnation_patience=9
            ),
        )
        assert result.reason is NewtonFailure.MAX_ITERATIONS
        assert relaxations == pytest.approx(expected)


class TestWellTolerancePerIteration:
    """The loop tells the wells which Newton iteration they are solved at."""

    @staticmethod
    def get_relaxed_iterations(*, strict_iterations: int, monkeypatch: pytest.MonkeyPatch) -> list:
        _, workspace = make_case_with_wells(name="three_phase")
        asked: list[bool] = []
        real = newton.assemble_iterate

        def record(**kwargs: object) -> int:
            asked.append(bool(kwargs["relax_wells"]))
            return real(**kwargs)

        monkeypatch.setattr(newton, "assemble_iterate", record)
        begin_step(workspace=workspace)
        run_newton(
            workspace=workspace,
            time_step_size=20.0,
            time=20.0,
            newton_options=NewtonOptions(
                strict_well_newton_iterations=strict_iterations,
                newton_tolerance=1e-6,
                mass_balance_tolerance=1e-9,
                relaxed_newton_tolerance=None,
            ),
        )
        return asked

    @pytest.mark.parametrize("strict_iterations", [0, 1, 2])
    def test_the_first_iterations_are_strict_and_the_rest_relaxed(
        self, strict_iterations: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked = self.get_relaxed_iterations(
            strict_iterations=strict_iterations, monkeypatch=monkeypatch
        )
        assert len(asked) > strict_iterations
        assert asked == [False] * strict_iterations + [True] * (len(asked) - strict_iterations)


class TestWellFailureDetail:
    """A step that fails because a well does not settle says which one."""

    def test_the_result_names_the_well_and_its_control(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        # A copy: the options is shared with every case built from the same factory
        options = attrs.evolve(
            terms.options,
            maximum_well_iterations=1,
            well_convergence_tolerance=1e-14,
            relaxed_well_convergence_tolerance=1e-14,
        )
        workspace = workspace._replace(wells=terms._replace(options=options))
        begin_step(workspace=workspace)
        result = run_newton(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.reason is NewtonFailure.WELL_SOLVE
        assert result.detail is not None
        assert "Well 'PROD', under OIL_RATE control with a target of 20000.0" in result.detail
