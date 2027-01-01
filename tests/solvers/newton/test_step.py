"""Tests for `bores.solvers.newton.step`."""

import numpy as np
import pytest

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import begin_step
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.assembly.wells import WellTerms, couple_wells, refresh_well_layout
from bores.solvers.newton.newton import NewtonFailure
from bores.solvers.newton.step import advance_hysteresis, solve_timestep
from bores.wells.base import CompletionStatus
from bores.wells.runtime.compile import get_well_open_status_tag
from tests.solvers.factories import (
    make_case_with_wells,
    make_fresh_case,
    make_hysteresis_workspace,
    make_limited_workspace,
    make_tiny_case,
)


class TestSolveTimestep:
    def test_a_converged_step_leaves_the_new_state(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        start = workspace.state.x.copy()
        result = solve_timestep(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.converged
        assert not np.array_equal(workspace.state.x, start)

    def test_the_reported_pressure_change_is_the_change_over_the_step(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        start = workspace.state.x[:, 0].copy()
        result = solve_timestep(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.converged
        change = np.abs(workspace.state.x[:, 0] - start).max()
        assert result.maximum_pressure_change == change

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

    @pytest.mark.parametrize("preconditioner", ["block_ilu0", "cpr"])
    def test_a_retry_after_a_failure_matches_a_direct_run_of_the_same_step(
        self, preconditioner: str
    ) -> None:
        _, direct = make_case_with_wells(name="three_phase")
        solve_timestep(
            workspace=direct,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(linear_preconditioner=preconditioner),
        )
        _, retried = make_case_with_wells(name="three_phase")
        solve_timestep(
            workspace=retried,
            time_step_size=30.0,
            time=30.0,
            newton_options=NewtonOptions(
                maximum_newton_iterations=2, linear_preconditioner=preconditioner
            ),
        )
        solve_timestep(
            workspace=retried,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(linear_preconditioner=preconditioner),
        )
        np.testing.assert_allclose(retried.state.x, direct.state.x, rtol=1e-12)


class TestAdvanceHysteresis:
    """The saturation history moves on once, to the accepted step."""

    def test_a_rising_water_saturation_is_imbibition_and_sets_the_maximum(self) -> None:
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        begin_step(workspace=workspace)
        reservoir = workspace.inputs.reservoir
        history = workspace.inputs.hysteresis
        assert history is not None
        before = reservoir.water_saturation.copy()
        assert not history.water_imbibition_flag.any()
        reservoir.water_saturation[:] = before + 0.05
        advance_hysteresis(workspace=workspace)
        assert history.water_imbibition_flag.all()
        np.testing.assert_allclose(history.max_water_saturation, before + 0.05)

    def test_the_history_is_left_alone_until_a_step_is_accepted(self) -> None:
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        history = workspace.inputs.hysteresis
        assert history is not None
        flags = history.water_imbibition_flag.copy()
        begin_step(workspace=workspace)
        workspace.inputs.reservoir.water_saturation[:] += 0.05
        np.testing.assert_array_equal(history.water_imbibition_flag, flags)

    def test_a_case_without_hysteresis_has_nothing_to_advance(self) -> None:
        _, _, workspace = make_tiny_case(name="three_phase")
        assert workspace.inputs.hysteresis is None
        advance_hysteresis(workspace=workspace)

    def test_an_accepted_step_advances_the_history_and_a_refused_one_does_not(self) -> None:
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        history = workspace.inputs.hysteresis
        assert history is not None
        start = history.max_water_saturation.copy()
        refused = solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(),
            maximum_pressure_change=1e-12,
        )
        assert not refused.converged
        np.testing.assert_array_equal(history.max_water_saturation, start)
        accepted = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert accepted.converged
        reservoir = workspace.inputs.reservoir
        assert (history.max_water_saturation >= reservoir.water_saturation - 1e-12).all()
        assert not np.array_equal(history.max_water_saturation, start)


class TestThreadsOfASmallStep:
    """A small system runs its step on one numba thread and hands the thread count back."""

    @pytest.fixture(autouse=True)
    def two_threads(self):
        import numba

        if numba.config.NUMBA_NUM_THREADS < 2:
            pytest.skip("Needs more than one numba thread")
        before = numba.get_num_threads()
        numba.set_num_threads(2)
        yield
        numba.set_num_threads(before)

    @staticmethod
    def threads_inside_the_step(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        import numba

        import bores.solvers.newton.step as step

        seen: list[int] = []
        real = step.solve_step

        def spy(**kwargs: object):
            seen.append(numba.get_num_threads())
            return real(**kwargs)

        monkeypatch.setattr(step, "solve_step", spy)
        return seen

    def test_a_small_system_is_solved_on_one_thread_and_the_count_is_restored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numba

        _, _, workspace = make_fresh_case(name="three_phase")
        seen = self.threads_inside_the_step(monkeypatch)
        solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert seen == [1]
        assert numba.get_num_threads() == 2

    def test_a_limit_of_zero_keeps_every_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, workspace = make_fresh_case(name="three_phase")
        seen = self.threads_inside_the_step(monkeypatch)
        solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(serial_row_limit=0),
        )
        assert seen == [2]

    def test_a_larger_system_is_cut_to_the_default_count_and_the_count_is_restored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numba

        import bores.solvers.newton.step as step

        pool = numba.get_num_threads()
        monkeypatch.setattr(step, "choose_thread_count", lambda *, current: max(1, current - 1))
        _, _, workspace = make_fresh_case(name="three_phase")
        seen = self.threads_inside_the_step(monkeypatch)
        solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(serial_row_limit=0),
        )
        assert seen == [max(1, pool - 1)]
        assert numba.get_num_threads() == pool

    def test_the_count_is_restored_when_the_step_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numba

        import bores.solvers.newton.step as step

        def fail(**kwargs: object):
            raise RuntimeError("boom")

        monkeypatch.setattr(step, "solve_step", fail)
        _, _, workspace = make_fresh_case(name="three_phase")
        with pytest.raises(RuntimeError):
            solve_timestep(
                workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
            )
        assert numba.get_num_threads() == 2

    def test_one_thread_gives_the_solution_of_all_of_them(self) -> None:
        solutions = []
        for limit in (0, 4096):
            _, _, workspace = make_fresh_case(name="three_phase")
            solve_timestep(
                workspace=workspace,
                time_step_size=1.0,
                time=1.0,
                newton_options=NewtonOptions(serial_row_limit=limit),
            )
            solutions.append(workspace.state.x.copy())
        np.testing.assert_allclose(solutions[1], solutions[0], rtol=1e-12)


class TestStepSaturationChange:
    """The saturation change reported is the change over the step, and a limit refuses a step."""

    def test_it_is_the_largest_change_of_any_phase_over_the_step(self) -> None:
        _, _, workspace = make_fresh_case(name="three_phase")
        reservoir = workspace.inputs.reservoir
        water_start = np.array(reservoir.water_saturation, copy=True)
        gas_start = np.array(reservoir.gas_saturation, copy=True)
        result = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert result.converged
        water = np.asarray(reservoir.water_saturation) - water_start
        gas = np.asarray(reservoir.gas_saturation) - gas_start
        expected = max(np.abs(water).max(), np.abs(gas).max(), np.abs(water + gas).max())
        assert result.maximum_saturation_change == pytest.approx(expected)

    def test_a_step_over_the_limit_is_refused_and_the_state_restored(self) -> None:
        _, _, free_workspace = make_fresh_case(name="three_phase")
        free = solve_timestep(
            workspace=free_workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(),
        )
        assert free.maximum_saturation_change > 0.0
        _, _, workspace = make_fresh_case(name="three_phase")
        refused = solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(),
            maximum_saturation_change=free.maximum_saturation_change / 2.0,
        )
        assert refused.reason is NewtonFailure.STEP_LIMIT
        np.testing.assert_array_equal(workspace.state.x, workspace.state.step_start_x)

    def test_a_limit_of_zero_refuses_nothing(self) -> None:
        _, _, workspace = make_fresh_case(name="three_phase")
        result = solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(),
            maximum_saturation_change=0.0,
        )
        assert result.converged


class TestHysteresisCurves:
    """With hysteresis on, a cell on its imbibition path is evaluated on the imbibition curves."""

    OIL = 0
    WATER = 1

    def test_the_roles_are_read_from_the_tables(self) -> None:
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        assert workspace.inputs.hysteresis_roles == (True, False)

    def test_oil_that_water_imbibes_into_follows_the_imbibition_curve(self) -> None:
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        history = workspace.inputs.hysteresis
        assert history is not None
        water_column = workspace.phase_system.water_column
        workspace.state.x[:, water_column] = 0.40
        evaluate_properties(workspace=workspace)
        drainage = workspace.properties.relative_permeabilities.copy()

        history.water_imbibition_flag[:] = True
        history.min_water_saturation[:] = 0.20
        history.water_reversal_saturation[:] = 0.20
        history.max_water_saturation[:] = 0.40
        evaluate_properties(workspace=workspace)
        imbibition = workspace.properties.relative_permeabilities
        # Oil is the non-wetting phase of the oil-water pair, so it is the one whose curve
        # depends on the path; the wetting phase stays on its drainage curve unless asked
        assert not np.allclose(imbibition[:, self.OIL], drainage[:, self.OIL], rtol=1e-3)
        np.testing.assert_allclose(imbibition[:, self.WATER], drainage[:, self.WATER], rtol=1e-12)

    def test_a_run_with_hysteresis_keeps_its_history_ahead_of_its_saturations(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase_hysteresis")
        generator = case.run(yield_states=True)
        states = [next(generator).state for _ in range(6)]
        generator.close()
        last = states[-1].reservoir
        assert last.hysteresis is not None
        assert np.isfinite(last.pressure).all()
        assert (last.hysteresis.max_gas_saturation >= last.gas_saturation - 1e-6).all()
        assert (last.hysteresis.max_water_saturation >= last.water_saturation - 1e-6).all()
        assert last.hysteresis.max_gas_saturation.max() > 0.0


class TestWellVolumes:
    """Well totals grow by the rate of an accepted step times its size, and only then."""

    def test_an_accepted_step_adds_its_volumes_and_a_refused_one_adds_nothing(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        wells = terms.workspace
        refused = solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.0,
            newton_options=NewtonOptions(),
            maximum_pressure_change=1e-12,
        )
        assert not refused.converged
        assert not wells.cumulative_gas_volumes.any()
        accepted = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert accepted.converged
        np.testing.assert_allclose(wells.cumulative_oil_volumes, wells.surface_oil_rates * 1.0)
        np.testing.assert_allclose(wells.cumulative_gas_volumes, wells.surface_gas_rates * 1.0)
        assert wells.cumulative_oil_volumes.any()


class TestEconomicLimits:
    """Economic limits are judged on the converged state and shut a well, as a workover would."""

    def producer_row(self, terms: WellTerms) -> int:
        return list(terms.compiled.names).index("PROD")

    def test_a_well_under_its_rate_floor_is_shut_after_the_step_that_found_it(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase_economic_limit")
        terms = workspace.wells
        assert terms is not None
        producer = self.producer_row(terms)
        result = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert result.converged
        assert terms.compiled.open_statuses[producer] == get_well_open_status_tag(
            status=CompletionStatus.SHUT
        )
        # the step's own production counted before the well was shut
        produced = terms.workspace.cumulative_oil_volumes[producer]
        assert produced > 0.0
        later = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=2.0, newton_options=NewtonOptions()
        )
        assert later.converged
        assert terms.workspace.surface_oil_rates[producer] == 0.0
        assert terms.workspace.cumulative_oil_volumes[producer] == produced

    def test_the_step_that_shuts_a_well_reports_the_rates_it_flowed_and_the_next_reports_zero(
        self,
    ) -> None:
        _, workspace = make_case_with_wells(name="three_phase_economic_limit")
        terms = workspace.wells
        assert terms is not None
        producer = self.producer_row(terms)
        wells = terms.workspace
        first = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert first.converged
        assert terms.compiled.open_statuses[producer] == get_well_open_status_tag(
            status=CompletionStatus.SHUT
        )
        flowed = wells.surface_oil_rates[producer]
        assert flowed != 0.0
        # the step's volume is the rate it reports, and the connections add up to the well
        np.testing.assert_allclose(wells.cumulative_oil_volumes[producer], flowed * 1.0)
        assert wells.economic_shutins[producer] == 0
        assert np.isfinite(wells.bhps[producer])
        assert first.report is not None
        # the ledger of the step closes on what flowed
        assert float(first.report.mass_balance.max()) < 1e-3

        second = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=2.0, newton_options=NewtonOptions()
        )
        assert second.converged
        assert wells.surface_oil_rates[producer] == 0.0
        assert wells.surface_water_rates[producer] == 0.0
        assert wells.surface_gas_rates[producer] == 0.0
        assert np.isnan(wells.bhps[producer])
        np.testing.assert_allclose(wells.cumulative_oil_volumes[producer], flowed * 1.0)

    def test_a_well_that_is_stopped_when_closed_takes_the_stopped_status(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase_economic_limit")
        terms = workspace.wells
        assert terms is not None
        producer = self.producer_row(terms)
        stopped = get_well_open_status_tag(status=CompletionStatus.STOP)
        # The tags belong to the case, which is shared between tests, so a copy replaces them
        tags = terms.compiled.shut_in_tags.copy()
        tags[producer] = stopped
        workspace = workspace._replace(
            wells=terms._replace(compiled=terms.compiled._replace(shut_in_tags=tags))
        )
        terms = workspace.wells
        assert terms is not None
        for time in (1.0, 2.0):
            result = solve_timestep(
                workspace=workspace, time_step_size=1.0, time=time, newton_options=NewtonOptions()
            )
            assert result.converged
        assert terms.compiled.open_statuses[producer] == stopped
        assert terms.workspace.surface_oil_rates[producer] == pytest.approx(0.0, abs=1e-2)

    def test_a_schedule_can_open_the_shut_well_again(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase_economic_limit")
        terms = workspace.wells
        assert terms is not None
        producer = self.producer_row(terms)
        solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        terms.compiled.set_open_status(well_row=producer, status=CompletionStatus.OPEN)
        refresh_well_layout(workspace=workspace, cell_center_depths=terms.cell_center_depths)
        assert terms.workspace.economic_shutins[producer] == 0
        # Open again, its rate is back as soon as it is resolved, though the floor shuts it once
        # more at the end of the step that finds it still under
        couple_wells(workspace=workspace)
        assert terms.workspace.surface_oil_rates[producer] > 0.0

    def test_a_well_above_its_floor_stays_open(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        result = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert result.converged
        assert not terms.workspace.economic_shutins.any()
        assert (
            terms.compiled.open_statuses == get_well_open_status_tag(status=CompletionStatus.OPEN)
        ).all()


class TestEconomicLimitsGate:
    def test_only_a_case_with_a_limit_is_judged_at_acceptance(self) -> None:
        from bores.solvers.assembly.wells import has_economic_limits

        _, plain = make_case_with_wells(name="three_phase")
        _, limited = make_case_with_wells(name="three_phase_economic_limit")
        assert not has_economic_limits(terms=plain.wells)
        assert has_economic_limits(terms=limited.wells)

    @pytest.mark.parametrize("with_limit", [False, True], ids=["none", "group_limit_only"])
    def test_a_group_limit_alone_is_judged_at_acceptance(self, with_limit: bool) -> None:
        from types import SimpleNamespace

        from bores.solvers.assembly.wells import has_economic_limits
        from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction
        from tests.wells.resolution.groups.factories import make_group_deck

        limits = (
            (
                EconomicLimit(
                    quantity=EconomicQuantity.GOR,
                    max_value=2000.0,
                    workover_action=WorkoverAction.WELL,
                ),
            )
            if with_limit
            else ()
        )
        deck = make_group_deck(group_limits=limits)
        terms = SimpleNamespace(compiled=deck.compiled, plan_cache={})
        assert has_economic_limits(terms=terms) is with_limit  # type: ignore[arg-type]


class TestStepStartEvaluationReuse:
    """The first assembly of a step reuses what `begin_step` evaluated, and answers the same."""

    @staticmethod
    def march(
        monkeypatch: pytest.MonkeyPatch, workspace, *, reuse: bool, step_size: float
    ) -> tuple:
        import bores.solvers.newton.step as step

        original = step.begin_step

        def begin(*, workspace, time_step_size=None):
            reusable = original(workspace=workspace, time_step_size=time_step_size)
            return reusable and reuse

        monkeypatch.setattr(step, "begin_step", begin)
        iterations = []
        for index in range(3):
            result = solve_timestep(
                workspace=workspace,
                time_step_size=step_size,
                time=(index + 1) * step_size,
                newton_options=NewtonOptions(),
            )
            iterations.append((result.converged, result.iterations))
        return workspace.state.x.copy(), workspace.state.tag.copy(), iterations

    @pytest.mark.parametrize("limit", [None, 0.5])
    def test_the_steps_are_bitwise_those_without_reuse(
        self, monkeypatch: pytest.MonkeyPatch, limit: float | None
    ) -> None:
        def build():
            if limit is None:
                return make_case_with_wells(name="three_phase")[1]
            return make_limited_workspace(
                name="three_phase", maximum_solution_gor_increase_rate=limit
            )

        step_size = 1.0 if limit is None else 0.02
        reused = self.march(monkeypatch, build(), reuse=True, step_size=step_size)
        fresh = self.march(monkeypatch, build(), reuse=False, step_size=step_size)
        np.testing.assert_array_equal(reused[0], fresh[0])
        np.testing.assert_array_equal(reused[1], fresh[1])
        assert reused[2] == fresh[2]
        assert any(converged for converged, _ in reused[2])

    def test_without_limits_the_evaluation_serves_the_first_assembly(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        assert begin_step(workspace=workspace, time_step_size=1.0)

    def test_with_a_limit_the_evaluation_is_not_reused_when_the_ceilings_moved(self) -> None:
        workspace = make_limited_workspace(
            name="three_phase", maximum_solution_gor_increase_rate=0.5
        )
        assert not begin_step(workspace=workspace, time_step_size=1.0)


class TestStartMassWithHysteresis:
    """With saturation hysteresis a step starts from the mass the last one ended with."""

    @staticmethod
    def accept_a_step():
        workspace = make_hysteresis_workspace(name="three_phase_hysteresis")
        result = solve_timestep(
            workspace=workspace, time_step_size=0.5, time=0.5, newton_options=NewtonOptions()
        )
        assert result.converged
        return workspace

    def test_the_mass_the_step_ended_with_is_the_next_ones_start(self) -> None:
        workspace = self.accept_a_step()
        state = workspace.state
        assert state.accepted_mass_valid[0]
        # What the end of the step held, which a re-evaluation with moved history may not give
        state.accepted_mass[:] *= 1.5
        begin_step(workspace=workspace)
        np.testing.assert_array_equal(state.step_start_mass, state.accepted_mass)

    def test_an_edit_of_the_model_makes_the_next_step_start_from_what_it_evaluates(self) -> None:
        workspace = self.accept_a_step()
        state = workspace.state
        state.accepted_mass[:] *= 1.5
        state.accepted_mass_valid[0] = False
        begin_step(workspace=workspace)
        np.testing.assert_array_equal(state.step_start_mass, workspace.properties.mass)
        assert not np.array_equal(state.step_start_mass, state.accepted_mass)

    def test_the_mass_the_history_moves_to_is_not_the_mass_a_step_starts_from(self) -> None:
        """
        With a capillary pressure that differs on imbibition the evaluation after the history
        moved gives another mass than the step ended with (1.5e-5 of the largest after one day of
        SPE1): without the carry that difference would be made or lost between two steps.
        """
        workspace = make_hysteresis_workspace(name="three_phase_capillary_hysteresis")
        result = solve_timestep(
            workspace=workspace, time_step_size=1.0, time=1.0, newton_options=NewtonOptions()
        )
        assert result.converged
        state = workspace.state
        accepted = state.accepted_mass.copy()
        state.evaluated[0] = False
        state.properties_current[0] = False
        evaluate_properties(workspace=workspace, clip_saturations=True)
        reevaluated = workspace.properties.mass.copy()
        assert np.abs(reevaluated - accepted).max() > 1e-7 * np.abs(accepted).max()
        begin_step(workspace=workspace)
        np.testing.assert_array_equal(state.step_start_mass, accepted)


class TestExtrapolatedInitialGuess:
    """A step started from the trend of the last one."""

    def run_steps(self, *, initial_guess: str, sizes: tuple[float, ...]) -> tuple:
        _, workspace = make_case_with_wells(name="three_phase")
        options = NewtonOptions(initial_guess=initial_guess)  # type: ignore[arg-type]
        time, iterations = 0.0, []
        for size in sizes:
            time += size
            result = solve_timestep(
                workspace=workspace, time_step_size=size, time=time, newton_options=options
            )
            assert result.converged
            iterations.append(result.iterations)
        return workspace, iterations

    def test_the_first_step_is_the_one_from_the_previous_values(self) -> None:
        expected, _ = self.run_steps(initial_guess="previous", sizes=(0.5,))

        workspace, _ = self.run_steps(initial_guess="extrapolated", sizes=(0.5,))

        np.testing.assert_array_equal(workspace.state.x, expected.state.x)

    def test_later_steps_reach_the_same_answer_within_the_tolerances(self) -> None:
        expected, _ = self.run_steps(initial_guess="previous", sizes=(0.5, 0.5, 1.0))

        workspace, _ = self.run_steps(initial_guess="extrapolated", sizes=(0.5, 0.5, 1.0))

        np.testing.assert_allclose(workspace.state.x, expected.state.x, rtol=1e-2, atol=1e-3)

    def test_a_refused_step_leaves_nothing_to_extrapolate_from(self) -> None:
        workspace, _ = self.run_steps(initial_guess="extrapolated", sizes=(0.5,))
        start = workspace.state.x.copy()

        result = solve_timestep(
            workspace=workspace,
            time_step_size=1.0,
            time=1.5,
            newton_options=NewtonOptions(initial_guess="extrapolated"),
            maximum_pressure_change=1e-9,
        )

        assert not result.converged
        assert workspace.state.earlier_step[1] == 0.0
        np.testing.assert_array_equal(workspace.state.x, start)
