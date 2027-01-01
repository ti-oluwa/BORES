"""Tests for `bores.simulation.case.run`."""

import collections.abc
import itertools
import logging
import re
import threading
import time as clock
import types
import typing

import attrs
import numpy as np
import pytest

import bores
import bores.simulation.case.changes as case_changes
import bores.simulation.case.run as case_run
from bores.blackoil.state import BlackOilModelState
from bores.constants import get_constants
from bores.deck import DeckFile
from bores.errors import CaseValidationError, SimulationCaseError, TimingError, ValidationError
from bores.precision import Precision
from bores.schedule.actions import EndRun
from bores.schedule.base import Schedule
from bores.schedule.summary import SummaryReport
from bores.schedule.utils import at
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import RunSummary, RunUpdate
from bores.simulation.case.run import run_case
from bores.simulation.control import RunHandle, RunStatus
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.simulation.run import run
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.timestep.schedule import RetuneTimer
from bores.types import Integer, Number
from bores.validation import ValidationReport
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from tests.factories import (
    CO2STORE_GAS_WATER_DECK,
    GAS_WATER_VAPWAT_DECK,
    OIL_GAS_WATER_VAPWAT_DECK,
)
from tests.simulation.factories import (
    build_case,
    build_failing_case,
    compute_step,
    timer_of,
    with_action,
)
from tests.solvers.factories import (
    DECKS,
    make_case_with_tubing_limit,
    make_fresh_case,
    make_tiny_case,
)


def drain(
    case: SimulationCase,
) -> tuple[list[BlackOilModelState], RunSummary]:
    """Runs `case` to the end, returning its states and summary."""
    updates = list(run(case, yield_states=True))
    return [update.state for update in updates], updates[-1].summary


@pytest.mark.integration
class TestSpe1Run:
    @pytest.fixture(scope="class")
    def outcome(self) -> tuple[SimulationCase, list[BlackOilModelState], RunSummary]:
        case, _, _ = make_fresh_case(name="three_phase")
        states, summary = drain(case)
        return case, states, summary

    def test_the_initial_state_comes_first_and_the_last_is_at_the_end_time(self, outcome) -> None:
        case, states, _ = outcome
        assert states[0].time == 0.0
        assert states[-1].time == pytest.approx(timer_of(case).simulation_time)

    def test_every_step_is_yielded_by_default(self, outcome) -> None:
        _, states, summary = outcome
        assert len(states) == summary.steps + 1
        assert summary.rejections <= 1

    def test_the_producer_holds_its_oil_rate_until_the_gas_arrives_and_its_minimum_pressure_binds(
        self, outcome
    ) -> None:
        case, _, _ = outcome
        frame = case.summary.as_dataframe()
        held = frame["FOPR"].to_numpy() >= 20000.0 * (1.0 - 1e-4)
        # The rate is held for the first part of the run, then falls for good
        first_lost = int(np.argmin(held))
        assert first_lost > 20
        assert held[:first_lost].all() and not held[first_lost:].any()
        # While the oil is produced with its solution gas, and before the free gas arrives
        # the producer's gas-oil ratio is the solution gas-oil ratio of the deck
        ratio = frame["FGOR"].to_numpy()[:first_lost]
        np.testing.assert_allclose(ratio[: first_lost // 2], 1270.0, rtol=0.1)
        assert ratio[-1] > 2 * 1270.0
        assert frame["WBHP:PROD"].to_numpy()[-1] == pytest.approx(1000.0, rel=1e-3)

    def test_the_reservoir_pressure_rises_under_gas_injection_until_the_gas_is_produced(
        self, outcome
    ) -> None:
        _, states, _ = outcome
        mean_pressures = np.array([state.reservoir.pressure.mean() for state in states])
        assert mean_pressures.max() > 1.2 * mean_pressures[0]
        assert np.argmax(mean_pressures) > 0


@pytest.mark.integration
class TestRunStops:
    def test_an_end_run_action_stops_the_run_early(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        stopping = attrs.evolve(
            case,
            schedule=Schedule(
                items=(*case.schedule.items, at(time=3.0, action=EndRun(reason="test")))
            ),
        )
        _, summary = drain(stopping)
        assert summary.stopped_by_schedule
        assert summary.time == pytest.approx(3.0)
        assert summary.stop_reason == "test"


@pytest.mark.integration
class TestEditsAtTheMomentOfAStop:
    """An item that edits the model at the moment the run is stopped still shows in the last state."""

    def test_a_well_shut_at_the_same_time_as_the_end_of_the_run_is_shut_in_the_last_state(
        self,
    ) -> None:
        from bores.wells.schedule import ShutInWells

        case, _, _ = make_fresh_case(name="three_phase")
        stopping = attrs.evolve(
            case,
            schedule=Schedule(
                items=(
                    *case.schedule.items,
                    at(time=3.0, action=ShutInWells(well_names=("PROD",))),
                    at(time=3.0, action=EndRun(reason="test")),
                )
            ),
        )
        states, summary = drain(stopping)
        assert summary.stopped_by_schedule
        wells = states[-1].wells
        assert wells is not None
        assert not wells["PROD"].is_open


@pytest.mark.integration
class TestFailedRun:
    """A run that breaks says how far it came, and what broke it."""

    def test_the_error_has_the_steps_so_far_and_the_original_error_as_its_cause(self) -> None:
        history = HistoryObserver()
        with pytest.raises(SimulationCaseError, match="failed after") as raised:
            for _ in run_case(build_failing_case(), observers=[history]):
                pass
        error = raised.value
        assert error.summary is history.summary
        assert error.summary is not None and error.summary.steps == len(history.steps) > 0
        assert error.__cause__ is not None and error.__cause__ is history.error
        assert type(error.__cause__).__name__ in str(error)

    def test_an_error_the_caller_throws_into_the_run_is_not_wrapped(self) -> None:
        stepper = run_case(build_case())
        next(stepper)
        with pytest.raises(LookupError):
            stepper.throw(LookupError())

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_is_not_wrapped(self, interrupt: type[BaseException]) -> None:
        def press(model: typing.Any, context: typing.Any) -> typing.Any:
            raise interrupt

        with pytest.raises(interrupt):
            for _ in run_case(with_action(case=build_case(), action=press)):
                pass

    def test_a_case_error_during_the_run_comes_out_as_it_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        error = SimulationCaseError("its own")

        def fail(**_: typing.Any) -> typing.NoReturn:
            raise error

        monkeypatch.setattr(case_run, "solve_timestep", fail)
        with pytest.raises(SimulationCaseError) as raised:
            list(run_case(build_case()))
        assert raised.value is error

    def test_repeated_metric_names_are_a_wrong_argument_and_not_a_failed_run(self) -> None:
        metric = Metric(name="step", compute=compute_step)
        with pytest.raises(ValidationError, match="unique"):
            next(run_case(build_case(), metrics=[metric, metric]))


@pytest.mark.integration
class TestRunEnvironment:
    def test_the_runs_constants_are_in_force_during_the_solve(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.simulation.case.run as run_module
        from bores.constants import get_constants

        case, _, _ = make_fresh_case(name="three_phase")
        seen = []
        original = run_module.solve_timestep

        def spy(**kwargs):
            seen.append(get_constants())
            return original(**kwargs)

        monkeypatch.setattr(run_module, "solve_timestep", spy)
        before = get_constants()
        drain(case)
        assert seen
        assert all(constants is case.runspec.constants for constants in seen)
        assert get_constants() is before

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_the_yielded_states_have_the_precision_of_the_case(self, dtype: type) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        object.__setattr__(case, "output_precision", Precision(dtype))
        states, _ = drain(case)
        assert {state.reservoir.pressure.dtype for state in states} == {np.dtype(dtype)}


@pytest.mark.integration
class TestSinglePrecisionCase:
    """The output precision only sets the dtype of the states a run yields: the solve is the same."""

    @pytest.fixture(scope="class")
    def runs(self) -> dict[str, tuple]:
        from bores.precision import output_precision

        outcome = {}
        for dtype in (np.float32, np.float64):
            with output_precision(dtype):
                case, _, _ = make_fresh_case(name="three_phase")
            assert case.output_precision is Precision(dtype)
            outcome[np.dtype(dtype).name] = (case, *drain(case))
        return outcome

    def test_the_solver_buffers_are_double_precision(self) -> None:
        from bores.precision import output_precision
        from bores.solvers.workspace import build_solver_workspace

        with output_precision(np.float32):
            case, _, _ = make_fresh_case(name="three_phase")
        workspace = build_solver_workspace(case=case)
        assert workspace.state.x.dtype == np.float64
        assert workspace.system.residual.dtype == np.float64
        assert workspace.system.block_values.dtype == np.float64
        assert workspace.static.reference_pore_volumes.dtype == np.float64

    def test_the_yielded_states_are_in_the_precision_of_each_case(self, runs) -> None:
        for name, (_, states, _) in runs.items():
            assert {state.reservoir.pressure.dtype for state in states} == {np.dtype(name)}

    def test_pressures_and_saturations_agree_between_precisions(self, runs) -> None:
        (_, single, _), (_, double, _) = runs["float32"][0:3], runs["float64"][0:3]
        assert len(single) == len(double)
        for low, high in zip(single, double, strict=True):
            np.testing.assert_allclose(low.reservoir.pressure, high.reservoir.pressure, rtol=1e-6)
            np.testing.assert_allclose(
                low.reservoir.water_saturation, high.reservoir.water_saturation, atol=1e-5
            )

    def test_the_newton_work_is_exactly_the_same(self, runs) -> None:
        single, double = runs["float32"][2], runs["float64"][2]
        assert single.steps == double.steps
        assert single.newton_iterations == double.newton_iterations
        assert single.rejections == double.rejections

    def test_the_yielded_float32_states_are_the_float64_ones_rounded(self, runs) -> None:
        (_, single, _), (_, double, _) = runs["float32"][0:3], runs["float64"][0:3]
        for low, high in zip(single, double, strict=True):
            np.testing.assert_array_equal(
                low.reservoir.pressure, high.reservoir.pressure.astype(np.float32)
            )


@pytest.mark.integration
class TestPhaseSystemsRun:
    """Each phase system takes its first steps: finite, bounded and moving forward in time."""

    STEPS = 10

    @pytest.mark.parametrize(
        "name",
        [
            "dead_oil_water",
            "three_phase",
            "gas_water",
            "wet_gas",
            pytest.param(
                "dissolved_gas_in_water",
                marks=pytest.mark.xfail(
                    reason=(
                        "CO2 into brine with BHP-controlled wells needs steps under 0.01 day, "
                        "below the timer's minimum: Newton needs Appleyard chopping first"
                    ),
                    run=False,
                ),
            ),
        ],
    )
    def test_the_first_steps_stay_finite_and_physical(self, name: str) -> None:
        case, _, _ = make_fresh_case(name=name)
        generator = case.run(yield_states=True)
        states = [next(generator).state for _ in range(self.STEPS + 1)]
        generator.close()
        times = [state.time for state in states]
        assert times == sorted(set(times))
        for state in states:
            reservoir = state.reservoir
            assert np.isfinite(reservoir.pressure).all()
            for saturation in (
                reservoir.water_saturation,
                reservoir.oil_saturation,
                reservoir.gas_saturation,
            ):
                assert np.isfinite(saturation).all()
                assert saturation.min() >= -1e-6
                assert saturation.max() <= 1.0 + 1e-6
            total = (
                reservoir.water_saturation + reservoir.oil_saturation + reservoir.gas_saturation
            )
            np.testing.assert_allclose(total, 1.0, atol=1e-6)
        assert not np.array_equal(states[0].reservoir.pressure, states[-1].reservoir.pressure)


@pytest.mark.integration
class TestSolutionGasLimit:
    """SPE1 sets `DRSDT 0`: gas that is out of solution does not go back in."""

    STEPS = 10

    @staticmethod
    def first_states(name: str) -> list[BlackOilModelState]:
        case, _, _ = make_fresh_case(name=name)
        generator = case.run(yield_states=True)
        states = [next(generator).state for _ in range(TestSolutionGasLimit.STEPS + 1)]
        generator.close()
        return states

    def test_no_cell_takes_more_gas_into_solution_than_it_held(self) -> None:
        states = self.first_states("three_phase_drsdt")
        for before, after in itertools.pairwise(states):
            rise = after.reservoir.solution_gor - before.reservoir.solution_gor
            # A ratio may sit a switch margin (a few millionths) past its ceiling
            assert (rise <= 1e-5 * before.reservoir.solution_gor).all()

    def test_the_limit_changes_the_solution(self) -> None:
        limited = self.first_states("three_phase_drsdt")[-1].reservoir
        free = self.first_states("three_phase")[-1].reservoir
        assert not np.allclose(limited.solution_gor, free.solution_gor, rtol=1e-9)


@pytest.mark.integration
class TestMassBalanceOfARun:
    @pytest.mark.parametrize("name", ["three_phase", "three_phase_capillary"])
    def test_a_run_with_wells_closes_its_mass_balance_to_the_newton_tolerance(
        self, name: str
    ) -> None:
        case, _, _ = make_fresh_case(name=name)
        summary = list(case.run())[-1]
        tolerance = case.runspec.newton_options.newton_tolerance
        assert len(summary.cumulative_mass_balance_error) == 3
        assert 0.0 <= summary.maximum_mass_balance_error <= tolerance
        assert max(summary.cumulative_mass_balance_error) <= summary.steps * tolerance


@pytest.mark.integration
class TestYieldedWells:
    def test_a_state_carries_the_wells_as_the_step_left_them(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        generator = case.run(yield_states=True)
        states = [next(generator).state for _ in range(3)]
        generator.close()
        wells = states[-1].wells
        assert wells is not None
        assert set(wells.states) == {"PROD", "INJ"}
        producer = wells.states["PROD"]
        assert producer.is_open
        # SPE1 holds its producer at 20000 STB/day
        assert producer.surface_rates.oil == pytest.approx(20000.0, rel=1e-3)
        assert producer.bhp > 1000.0

    def test_a_case_without_its_source_model_yields_states_without_wells(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        generator = attrs.evolve(case, source_model=None).run(yield_states=True)
        states = [next(generator).state for _ in range(2)]
        generator.close()
        assert states[-1].wells is None


@pytest.mark.integration
class TestYieldedStatesOfARun:
    def test_a_state_does_not_change_when_the_run_goes_on(self) -> None:
        generator = build_case().run(yield_states=True)
        first = next(generator).state
        kept = {
            name: getattr(first.reservoir, name).copy()
            for name in ("pressure", "gas_saturation", "solution_gor", "oil_mass")
        }
        for _ in generator:
            pass
        for name, values in kept.items():
            np.testing.assert_array_equal(getattr(first.reservoir, name), values)

    def test_a_run_can_start_from_a_state_another_run_yielded(self) -> None:
        case = build_case()
        states = [update.state for update in run(case, yield_states=True)]
        assert not states[-1].reservoir.temperature.flags.writeable
        restarted = case.update(initial_state=states[-1].reservoir)
        updates = list(run(restarted, yield_states=True))
        assert updates[-1].summary.steps >= 1
        np.testing.assert_allclose(
            updates[0].state.reservoir.pressure, states[-1].reservoir.pressure, rtol=1e-6
        )


@pytest.mark.integration
class TestStateBuilderIsMadeWhenNeeded:
    @pytest.fixture
    def made(self, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        """Records every `ModelStateBuilder` the run makes."""
        builders: list[object] = []
        original = case_run.ModelStateBuilder

        def record(**arguments: typing.Any) -> object:
            builders.append(original(**arguments))
            return builders[-1]

        monkeypatch.setattr(case_run, "ModelStateBuilder", record)
        return builders

    def test_a_run_that_needs_no_state_makes_no_builder(self, made: list[object]) -> None:
        for _ in run_case(build_case(), yield_states=False):
            pass
        assert made == []

    def test_a_run_that_yields_states_makes_one_builder_for_all_of_them(
        self, made: list[object]
    ) -> None:
        updates = list(run_case(build_case(), yield_states=True))
        assert len(updates) > 2
        assert len(made) == 1

    def test_a_metric_that_reads_the_state_makes_the_builder_once(
        self, made: list[object]
    ) -> None:
        metric = Metric(
            name="mean_pressure",
            compute=lambda context: float(context.state().reservoir.pressure.mean()),
        )
        for _ in run_case(build_case(), yield_states=False, metrics=[metric]):
            pass
        assert len(made) == 1


@pytest.mark.integration
class TestOutputAtReportTimes:
    @staticmethod
    def times(*, at_report_times: bool) -> tuple[list[Number], SimulationCase]:
        case, _, _ = make_fresh_case(name="three_phase")
        output = attrs.evolve(
            case.runspec.output_options,
            output_frequency=10**6,
            output_at_report_times=at_report_times,
        )
        case = attrs.evolve(case, runspec=attrs.evolve(case.runspec, output_options=output))
        return [update.state.time for update in case.run(yield_states=True)], case

    def test_a_state_comes_out_at_every_report_time_whatever_the_frequency(self) -> None:
        times, case = self.times(at_report_times=True)
        timer = case.runspec.timer
        assert timer is not None
        inner = times[1:-1]
        assert len(inner) > 0
        for time in inner:
            assert case.time_targets.snap(time, tolerance=timer.time_tolerance) is not None

    def test_without_it_only_the_first_and_last_states_come_out(self) -> None:
        times, _ = self.times(at_report_times=False)
        assert len(times) == 2


@pytest.mark.integration
class TestYieldStates:
    """`yield_states` picks between states with the summary, and the summary alone."""

    def test_by_default_it_yields_the_live_summary_after_every_accepted_step(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        yielded = list(case.run())
        assert all(item is yielded[0] for item in yielded)
        assert isinstance(yielded[0], RunSummary)
        assert len(yielded) == yielded[0].steps + 1
        assert yielded[0].time == pytest.approx(timer_of(case).simulation_time)
        assert yielded[0].report is case.summary

    def test_the_summary_grows_as_the_run_goes(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        seen = [(item.steps, item.time) for item in case.run()]
        assert [steps for steps, _ in seen] == list(range(len(seen)))
        assert [time for _, time in seen] == sorted(time for _, time in seen)

    def test_both_modes_end_on_the_same_summary(self) -> None:
        with_states = list(make_fresh_case(name="three_phase")[0].run(yield_states=True))[
            -1
        ].summary
        alone = list(make_fresh_case(name="three_phase")[0].run())[-1]
        assert (alone.steps, alone.rejections, alone.newton_iterations) == (
            with_states.steps,
            with_states.rejections,
            with_states.newton_iterations,
        )

    def test_with_states_every_update_carries_the_same_summary(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(case.run(yield_states=True))
        assert all(update.summary is updates[0].summary for update in updates)

    def test_a_numpy_bool_is_a_switch_like_a_python_one(self) -> None:
        with_states, without = (
            next(run_case(build_case(), yield_states=np.bool_(switch))) for switch in (True, False)
        )
        assert isinstance(with_states, RunUpdate)
        assert isinstance(without, RunSummary)


@pytest.mark.integration
class TestYieldSteps:
    """`yield_steps` gives the caller control after every step, also where no state is yielded."""

    def test_the_summary_comes_after_each_step_that_has_no_state(self) -> None:
        steps = {0, 3}
        yielded = list(run_case(build_case(), yield_states=steps, yield_steps=True))
        updates = [item for item in yielded if isinstance(item, RunUpdate)]
        assert [update.state.step for update in updates[:2]] == [0, 3]
        # One item for the start and one for each accepted step
        assert len(yielded) == updates[0].summary.steps + 1
        assert any(isinstance(item, RunSummary) for item in yielded)

    def test_without_it_only_the_states_come(self) -> None:
        yielded = list(run_case(build_case(), yield_states={0, 3}))
        assert all(isinstance(item, RunUpdate) for item in yielded)

    def test_the_last_state_is_yielded_even_if_it_was_not_chosen(self) -> None:
        yielded = list(run_case(build_case(), yield_states={0}, yield_steps=True))
        last = yielded[-1]
        assert isinstance(last, RunUpdate)
        assert last.state.step == last.summary.steps

    def test_a_state_knows_the_step_it_was_made_at(self) -> None:
        updates = list(run_case(build_case(), yield_states=True))
        assert [update.state.step for update in updates] == list(range(len(updates)))


@pytest.mark.integration
class TestStop:
    """`stop` ends the run going in this context cleanly, after the step it is on."""

    def test_it_ends_the_run_after_the_step_and_says_why(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = []
        for update in case.run(yield_states=True):
            updates.append(update)
            if len(updates) == 3:
                bores.stop("enough")
        summary = updates[-1].summary
        assert summary.stop_reason == "enough"
        assert summary.steps == 2  # the first update is the initial state
        assert not summary.stopped_by_schedule
        assert summary.time < timer_of(case).simulation_time

    def test_a_stop_from_an_observer_ends_the_run(self) -> None:
        class Stopper(RunObserver):
            def on_step_accepted(self, report: StepReport) -> None:
                if report.step == 2:
                    bores.stop()

        case, _, _ = make_fresh_case(name="three_phase")
        summary = list(case.run(observers=[Stopper()]))[-1]
        assert summary.steps == 2
        assert summary.stop_reason == "Stopped by user."

    def test_is_running_is_true_only_while_a_run_is_going(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        before = bores.is_running()
        during = [bores.is_running() for _ in case.run()]
        assert (before, all(during), bores.is_running()) == (False, True, False)

    def test_it_does_nothing_when_no_run_is_going(self) -> None:
        bores.stop("nobody listens")
        case, _, _ = make_fresh_case(name="three_phase")
        summary = list(case.run())[-1]
        assert summary.stop_reason is None


@pytest.mark.integration
class TestStopByHandle:
    """A `RunHandle` stops its run from anywhere, and records how the run ended."""

    def test_a_stop_from_another_thread_ends_the_run_after_the_step(self) -> None:
        handle = RunHandle()
        step_reached = threading.Event()
        stop_called = threading.Event()

        class WaitForTheThread(RunObserver):
            def on_step_accepted(self, report: StepReport) -> None:
                if report.step == 2:
                    step_reached.set()
                    stop_called.wait(timeout=30)

        def stop_when_step_two_is_reached() -> None:
            step_reached.wait(timeout=30)
            handle.stop("from a thread")
            stop_called.set()

        thread = threading.Thread(target=stop_when_step_two_is_reached, daemon=True)
        case, _, _ = make_fresh_case(name="three_phase")
        stepper = run(case, handle=handle, observers=[WaitForTheThread()])
        next(stepper)  # the initial summary
        thread.start()
        summary = list(stepper)[-1]
        thread.join()
        assert (summary.steps, summary.stop_reason) == (2, "from a thread")
        assert (handle.status, handle.reason) == (RunStatus.STOPPED, "from a thread")

    def test_a_stop_before_the_run_starts_yields_the_initial_item_and_takes_no_steps(self) -> None:
        handle = RunHandle()
        handle.stop("never started")
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states=True, handle=handle))
        assert len(updates) == 1
        assert updates[0].state.time == 0.0
        assert (updates[0].summary.steps, updates[0].summary.stop_reason) == (0, "never started")
        assert handle.status is RunStatus.STOPPED

    def test_a_stop_by_id_leaves_the_other_run_going(self) -> None:
        first_case, _, _ = make_fresh_case(name="three_phase")
        second_case, _, _ = make_fresh_case(name="three_phase")
        first, second = RunHandle(id="first"), RunHandle(id="second")
        runs = {
            "first": run(first_case, handle=first),
            "second": run(second_case, handle=second),
        }
        summaries = {name: next(stepper) for name, stepper in runs.items()}
        assert bores.stop("by id", target="first") == 1
        for stepper in runs.values():
            for _ in stepper:
                pass
        assert summaries["first"].stop_reason == "by id"
        assert summaries["first"].time < timer_of(first_case).simulation_time
        assert summaries["second"].stop_reason is None
        assert summaries["second"].time == pytest.approx(timer_of(second_case).simulation_time)
        assert (first.status, second.status) == (RunStatus.STOPPED, RunStatus.COMPLETED)

    def test_a_stop_during_the_last_step_completes_the_run_without_a_reason(self) -> None:
        handle = RunHandle()

        class StopAtTheEnd(RunObserver):
            end_time = 0.0

            def on_run_start(self, info: RunInfo) -> None:
                self.end_time = info.simulation_time

            def on_step_accepted(self, report: StepReport) -> None:
                if report.time >= self.end_time * (1 - 1e-9):
                    handle.stop("too late to matter")

        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states=True, handle=handle, observers=[StopAtTheEnd()]))
        summary = updates[-1].summary
        assert summary.stop_reason is None
        assert updates[-1].state.time == pytest.approx(timer_of(case).simulation_time)
        assert handle.status is RunStatus.COMPLETED

    def test_a_stop_between_a_rejected_attempt_and_its_retry_ends_the_run(self) -> None:
        handle = RunHandle()

        class StopOnRejection(RunObserver):
            def on_step_rejected(self, report: RejectionReport) -> None:
                handle.stop("cut once")

        case, _, _ = make_fresh_case(name="three_phase")
        options = NewtonOptions(maximum_newton_iterations=1)
        summary = list(
            run(case, newton_options=options, handle=handle, observers=[StopOnRejection()])
        )[-1]
        assert (summary.steps, summary.rejections, summary.stop_reason) == (0, 1, "cut once")
        assert handle.status is RunStatus.STOPPED

    def test_a_stop_after_a_rejected_attempt_yields_the_state_the_run_started_from(self) -> None:
        stopped_at_the_start = RunHandle()
        stopped_at_the_start.stop("before the first step")
        case, _, _ = make_fresh_case(name="three_phase")
        reference = list(run(case, yield_states={0}, handle=stopped_at_the_start))[-1].state

        handle = RunHandle()

        class StopOnRejection(RunObserver):
            def on_step_rejected(self, report: RejectionReport) -> None:
                handle.stop("cut once")

        case, _, _ = make_fresh_case(name="three_phase")
        options = NewtonOptions(maximum_newton_iterations=1)
        updates = list(
            run(
                case,
                yield_states={5},
                newton_options=options,
                handle=handle,
                observers=[StopOnRejection()],
            )
        )
        assert updates[-1].summary.rejections == 1
        assert reference.wells is not None and updates[-1].state.wells is not None
        for name in reference.wells:
            assert updates[-1].state.wells[name] == reference.wells[name]

    def test_the_final_state_is_yielded_even_when_it_was_not_among_those_chosen(self) -> None:
        handle = RunHandle()

        class StopAtTheStart(RunObserver):
            def on_run_start(self, info: RunInfo) -> None:
                handle.stop("before the first step")

        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states={5}, handle=handle, observers=[StopAtTheStart()]))
        assert len(updates) == 1
        assert updates[0].state.time == 0.0

    def test_the_handle_reaches_the_summary_and_the_status_follows_the_run(self) -> None:
        handle = RunHandle()
        case, _, _ = make_fresh_case(name="three_phase")
        before = handle.status
        stepper = case.run(handle=handle)
        first = next(stepper)
        during = (handle.status, handle.is_running, bores.is_running(target=handle.id))
        for _ in stepper:
            pass
        assert (before, during) == (RunStatus.PENDING, (RunStatus.RUNNING, True, True))
        assert handle.summary is first
        assert (handle.status, handle.is_running, handle.reason) == (
            RunStatus.COMPLETED,
            False,
            None,
        )
        assert bores.active_runs() == ()

    def test_a_failed_run_is_marked_failed_and_keeps_its_partial_summary(self) -> None:
        handle = RunHandle()
        case, _, _ = make_fresh_case(name="three_phase")
        with pytest.raises(SimulationCaseError) as raised:
            for _ in run(
                case, newton_options=NewtonOptions(maximum_newton_iterations=1), handle=handle
            ):
                pass
        assert handle.status is RunStatus.FAILED
        assert handle.summary is not None and handle.summary.rejections > 0
        assert raised.value.summary is handle.summary
        assert isinstance(raised.value.__cause__, TimingError)
        assert bores.active_runs() == ()

    def test_closing_the_generator_before_the_end_marks_the_run_stopped(self) -> None:
        handle = RunHandle()
        case, _, _ = make_fresh_case(name="three_phase")
        stepper = run(case, handle=handle)
        next(stepper)
        stepper.close()
        assert handle.status is RunStatus.STOPPED
        assert bores.active_runs() == ()

    def test_a_handle_cannot_serve_a_second_run(self) -> None:
        handle = RunHandle()
        case, _, _ = make_fresh_case(name="three_phase")
        list(run(case, handle=handle, validate=False))
        again, _, _ = make_fresh_case(name="three_phase")
        with pytest.raises(ValidationError, match="already been used"):
            next(run(again, handle=handle))

    def test_a_run_cannot_start_under_the_id_of_a_run_going(self) -> None:
        first_case, _, _ = make_fresh_case(name="three_phase")
        second_case, _, _ = make_fresh_case(name="three_phase")
        going = run(first_case, handle=RunHandle(id="busy"))
        next(going)
        try:
            with pytest.raises(ValidationError, match="'busy' is already going"):
                next(run(second_case, handle=RunHandle(id="busy")))
        finally:
            going.close()


@pytest.mark.integration
class TestInterleavedRuns:
    """Runs advanced one after the other in a thread do not leak into each other."""

    @staticmethod
    def start_two() -> tuple[
        tuple[SimulationCase, SimulationCase],
        list[bool],
        list[bool],
        collections.abc.Generator,
        collections.abc.Generator,
    ]:
        first, _, _ = make_fresh_case(name="three_phase")
        second, _, _ = make_fresh_case(name="three_phase")
        assert first.runspec.constants is not second.runspec.constants
        seen_first: list[bool] = []
        seen_second: list[bool] = []

        def recorder(case: SimulationCase, seen: list[bool]) -> RunObserver:
            class Record(RunObserver):
                def on_step_accepted(self, report: StepReport) -> None:
                    seen.append(get_constants() is case.runspec.constants)

            return Record()

        return (
            (first, second),
            seen_first,
            seen_second,
            run(first, observers=[recorder(first, seen_first)]),
            run(second, observers=[recorder(second, seen_second)]),
        )

    def test_each_run_solves_with_its_own_constants(self) -> None:
        _, seen_first, seen_second, first, second = self.start_two()
        for _ in itertools.zip_longest(first, second):
            pass
        assert seen_first and seen_second
        assert all(seen_first) and all(seen_second)

    @pytest.mark.parametrize("first_ends_first", [True, False])
    def test_nothing_is_left_in_the_context_whichever_run_ends_first(
        self, first_ends_first: bool
    ) -> None:
        from bores import logs

        before = get_constants()
        _, _, _, first, second = self.start_two()
        next(first)
        next(second)
        # Between items the consumer sees neither run's constants or log fields
        assert get_constants() is before
        assert logs.get_log_context() == {}
        ended, other = (first, second) if first_ends_first else (second, first)
        ended.close()
        assert bores.is_running()  # the other one is still going
        other.close()
        assert get_constants() is before
        assert logs.get_log_context() == {}
        assert not bores.is_running()
        assert bores.active_runs() == ()

    def test_a_stop_without_a_target_stops_the_run_advanced_last(self) -> None:
        first_handle, second_handle = RunHandle(), RunHandle()
        first_case, _, _ = make_fresh_case(name="three_phase")
        second_case, _, _ = make_fresh_case(name="three_phase")
        first = run(first_case, handle=first_handle)
        second = run(second_case, handle=second_handle)
        next(first)
        next(second)
        next(first)
        assert bores.stop() == 1
        assert (first_handle.stop_requested, second_handle.stop_requested) == (True, False)
        first.close()
        second.close()


@pytest.mark.integration
class TestStepSizeControl:
    """On a case whose deck leaves the steps to the timer, the steps grow and failures cut."""

    @pytest.fixture(scope="class")
    def history(self):
        from bores.simulation.monitoring.history import HistoryObserver

        case, _, _ = make_fresh_case(name="wet_gas")
        history = HistoryObserver()
        # Few enough iterations that the larger steps fail and have to be cut
        options = NewtonOptions(maximum_newton_iterations=2)
        list(case.run(observers=[history], newton_options=options))
        return history, case

    def test_the_step_grows_far_beyond_the_initial_step(self, history) -> None:
        observed, case = history
        sizes = observed.steps_table()["step_size"]
        assert sizes.max() >= 10.0 * case.runspec.timer.initial_step_size

    def test_a_step_that_does_not_converge_is_cut_and_retried_instead_of_ending_the_run(
        self, history
    ) -> None:
        observed, case = history
        rejections = observed.rejections_table()
        assert len(rejections) > 0
        assert (rejections["next_step_size"] < rejections["step_size"]).all()
        assert observed.summary is not None
        assert observed.summary.time == pytest.approx(timer_of(case).simulation_time)


@pytest.mark.integration
class TestGroupLimit:
    """A `GCONPROD` oil target on the producers' group holds them under their own targets."""

    def test_the_group_holds_its_producer_to_the_group_oil_rate(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase_group_target")
        history = HistoryObserver()
        list(case.run(observers=[history]))
        wells = history.wells_table()
        producer = wells.loc[wells["name"] == "PROD"]
        assert producer["oil_rate"].iloc[1:].to_numpy() == pytest.approx(5000.0, rel=1e-3)

    def test_without_the_group_target_the_well_keeps_its_own(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        list(case.run(observers=[history]))
        wells = history.wells_table()
        producer = wells.loc[wells["name"] == "PROD"]
        # Until the gas breaks through and the producer reaches its minimum bottom-hole pressure,
        # after which it can no longer deliver its target
        held = producer.loc[producer["bottom_hole_pressure"] > 1000.0 * (1.0 + 1e-6)]
        assert len(held) > 20
        assert held["oil_rate"].iloc[1:].to_numpy() == pytest.approx(20000.0, rel=1e-3)
        assert producer["oil_rate"].iloc[-1] < 20000.0


@pytest.mark.integration
class TestWellStatusSchedule:
    """A schedule that shuts a well and opens it again changes what the run produces."""

    def test_the_producer_is_idle_while_shut_and_flows_again_once_opened(self) -> None:
        from bores.wells.schedule import OpenWells, ShutInWells

        case, _, _ = make_fresh_case(name="three_phase")
        scheduled = attrs.evolve(
            case,
            schedule=Schedule(
                items=(
                    *case.schedule.items,
                    at(time=3.0, action=ShutInWells(well_names=("PROD",))),
                    at(time=6.0, action=OpenWells(well_names=("PROD",))),
                )
            ),
        )
        history = HistoryObserver()
        list(scheduled.run(observers=[history]))
        wells = history.wells_table()
        producer = wells.loc[wells["name"] == "PROD"].set_index("time")["oil_rate"]
        assert (producer.loc[1.0:3.0] > 0.0).all()
        assert (producer.loc[4.0:6.0] == 0.0).all()
        assert (producer.loc[7.0:] > 0.0).all()


@pytest.mark.integration
class TestTubingHeadPressureLimit:
    """A THP limit on a well with tubing performance holds its bottom-hole pressure up."""

    def test_the_limit_holds_the_well_below_its_own_target_at_the_pressure_the_tubing_needs(
        self,
    ) -> None:
        case = make_case_with_tubing_limit(thp=1500.0)
        history = HistoryObserver()
        list(case.run(observers=[history]))
        wells = history.wells_table()
        producer = wells.loc[wells["name"] == "PROD"]
        # While the reservoir cannot yet deliver the target at that pressure: later the produced
        # gas lightens the column and the reservoir has risen, and the well reaches its target
        limited = producer.loc[producer["time"] <= 600.0]
        assert (limited["oil_rate"] < 20000.0).all()
        # The tubing's column of oil needs a bottom-hole pressure well above the 1500 psi at the
        # head, and well above where the same well sits with no THP limit (2600 to 2900 psi)
        assert (limited["bottom_hole_pressure"] > 3500.0).all()

    def test_a_limit_with_no_tubing_performance_is_refused_with_its_reason(self) -> None:
        case = make_case_with_tubing_limit(thp=1500.0, with_tubing=False)
        with pytest.raises(SimulationCaseError, match="THP limit") as raised:
            list(case.run())
        assert isinstance(raised.value.__cause__, ValidationError)


@pytest.mark.integration
class TestRunLogging:
    def test_a_run_logs_each_step_with_its_step_and_time_and_its_end(self) -> None:
        from bores import logs

        sink = logs.MemorySink(capacity=100_000)
        logs.configure_logging(sinks=sink, level="DEBUG")
        try:
            case, _, _ = make_fresh_case(name="three_phase")
            _, summary = drain(case)
        finally:
            logs.shutdown_logging()
        accepted = [line for line in sink.lines if "Step accepted" in line]
        assert len(accepted) == summary.steps
        assert f"step={summary.steps} " in accepted[-1] and "elapsed_time_days=" in accepted[-1]
        ended = [line for line in sink.lines if "Run ended:" in line]
        assert len(ended) == 1 and "wall_time=" in ended[0]
        assert "Run profile" in sink.lines[-1] and "wall_time=" in sink.lines[-1]
        assert logs.get_log_context() == {}

    def test_every_record_of_a_run_carries_its_run_id(self) -> None:
        from bores import logs

        sink = logs.MemorySink()
        logs.configure_logging(sinks=sink, level="DEBUG")
        try:
            case, _, _ = make_fresh_case(name="three_phase")
            list(case.run(handle=RunHandle(id="logged")))
        finally:
            logs.shutdown_logging()
        run_lines = [line for line in sink.lines if "Step accepted" in line or "Run ended" in line]
        assert run_lines and all("run_id=logged" in line for line in run_lines)

    def test_a_run_logs_its_size_once_when_it_starts(self) -> None:
        from bores import logs

        sink = logs.MemorySink()
        logs.configure_logging(sinks=sink, level="INFO")
        try:
            case, _, _ = make_fresh_case(name="three_phase")
            drain(case)
        finally:
            logs.shutdown_logging()
        started = [line for line in sink.lines if "Run started:" in line]
        assert len(started) == 1
        assert f"n_cells={case.model.reservoir.n_cells}" in started[0]
        assert sink.lines.index(started[0]) < min(
            i for i, line in enumerate(sink.lines) if "Step" in line or "Run ended" in line
        )

    def test_a_run_validates_its_case_and_logs_how_long_it_took(self) -> None:
        from bores import logs

        sink = logs.MemorySink()
        logs.configure_logging(sinks=sink, level="INFO")
        try:
            case, _, _ = make_fresh_case(name="three_phase")
            drain(case)
        finally:
            logs.shutdown_logging()
        assert any("Validating the case" in line for line in sink.lines)

    def test_a_run_can_skip_validating_its_case(self) -> None:
        from bores import logs

        sink = logs.MemorySink()
        logs.configure_logging(sinks=sink, level="INFO")
        try:
            case, _, _ = make_fresh_case(name="three_phase")
            list(run(case, validate=False))
        finally:
            logs.shutdown_logging()
        assert not any("Validating the case" in line for line in sink.lines)

    def test_an_invalid_case_is_refused_before_it_runs_unless_validation_is_off(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        state = case.initial_state
        broken = attrs.evolve(
            case, initial_state=attrs.evolve(state, pressure=state.pressure[:-1])
        )
        with pytest.raises(CaseValidationError):
            next(run(broken))

    def test_a_run_logs_each_newton_iteration_as_a_named_event_at_debug_only(self) -> None:
        from bores import logs

        events: list[str | None] = []

        class Collector:
            def write(self, event: logs.LogEvent) -> None:
                events.append(event.event)

            def flush(self) -> None:
                return

            def close(self) -> None:
                return

        try:
            logs.configure_logging(sinks=Collector(), level="INFO")
            drain(make_fresh_case(name="three_phase")[0])
            quiet = list(events)
            events.clear()
            logs.configure_logging(sinks=Collector(), level="DEBUG")
            drain(make_fresh_case(name="three_phase")[0])
        finally:
            logs.shutdown_logging()
        assert "newton_iteration" not in quiet and "run_end" in quiet
        assert events.count("newton_iteration") >= events.count("step_accepted") > 0


@pytest.mark.integration
class TestSelectedStates:
    @pytest.fixture(scope="class")
    def every_step(self) -> list[Number]:
        case, _, _ = make_fresh_case(name="three_phase")
        return [state.time for state in drain(case)[0]]

    def test_step_numbers_choose_the_states_and_the_last_is_kept(self, every_step) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states={0, 2}))
        assert [update.state.time for update in updates] == [
            every_step[0],
            every_step[2],
            every_step[-1],
        ]

    def test_a_predicate_of_the_step_report_chooses_the_states(self, every_step) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states=lambda report: report.step % 2 == 0))
        times = [update.state.time for update in updates]
        assert times[0] == every_step[1] or times[0] == every_step[2]
        assert times[-1] == every_step[-1]
        assert 0 < len(times) < len(every_step)

    def test_an_empty_selection_yields_only_the_last_state(self, every_step) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(run(case, yield_states=[]))
        assert [update.state.time for update in updates] == [every_step[-1]]


class TestStepLimitsInARun:
    """The saturation limit and the timer's balance limits steer a run."""

    @staticmethod
    def accepted_steps(case: SimulationCase) -> list[StepReport]:
        reports: list[StepReport] = []

        class Collect(RunObserver):
            def on_step_accepted(self, report: StepReport) -> None:
                reports.append(report)

        list(case.run(observers=[Collect()]))
        return reports

    def test_every_accepted_step_stays_within_the_saturation_limit(self) -> None:
        free_case, _, _ = make_fresh_case(name="three_phase")
        free = self.accepted_steps(free_case)
        largest = max(report.maximum_saturation_change for report in free)
        limit = largest / 2.0
        case, _, _ = make_fresh_case(name="three_phase")
        case = case.update(
            runspec=lambda runspec: runspec.update(
                step_limit_options=lambda options: options.update(maximum_saturation_change=limit)
            )
        )
        limited = self.accepted_steps(case)
        assert max(report.maximum_saturation_change for report in limited) <= limit
        assert len(limited) > len(free)

    def test_a_balance_limit_of_the_timer_tightens_newton(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        tolerance = case.runspec.newton_options.newton_tolerance
        limit = tolerance / 100.0
        case = case.update(
            runspec=lambda runspec: runspec.update(
                timer=lambda timer: timer and timer.update(maximum_total_relative_mbe=limit)
            )
        )
        summary = list(case.run())[-1]
        assert summary.maximum_mass_balance_error <= limit


class TestVaporizedWaterRun:
    """CO2 that carries water vapor runs, and the vapor is counted in the balances."""

    def test_the_first_steps_close_the_mass_balance(self) -> None:
        deck = DeckFile(CO2STORE_GAS_WATER_DECK, encoding="latin-1")
        wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)
        case = SimulationCase.from_deck(deck, tubing_performance=wellbore, temperature=200.0)
        pvt = case.model.fluid.pvt.region(1).tables.gas
        assert pvt is not None and pvt.has_vaporized_water
        summary = list(case.run(yield_states=False))[-1]
        tolerance = case.runspec.newton_options.newton_tolerance
        assert summary.steps > 0
        assert 0.0 <= summary.maximum_mass_balance_error <= tolerance

    @pytest.mark.slow
    def test_the_direct_solver_gives_the_steps_the_sparse_lu_path_always_did(self) -> None:
        """
        The iterative solvers take other iterates than the sparse LU, so the timer picks other
        steps (119 steps and 297 Newton iterations). With `linear_solver="direct"` the run is the
        one recorded before the compiled linear solver was wired in: 109 steps, 267 iterations.
        """
        deck = DeckFile(CO2STORE_GAS_WATER_DECK, encoding="latin-1")
        wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)
        case = SimulationCase.from_deck(deck, tubing_performance=wellbore, temperature=200.0)
        options = attrs.evolve(case.runspec.newton_options, linear_solver="direct")
        summary = list(case.run(yield_states=False, newton_options=options))[-1]
        assert (summary.steps, summary.newton_iterations) == (109, 267)

    @staticmethod
    def run_with_gas_rate(*, rate: float) -> typing.Any:
        """The summary of the CO2 deck run with its producer held to a rate of gas."""
        text = CO2STORE_GAS_WATER_DECK.read_text(encoding="latin-1")
        text, held = re.subn(
            r"'PROD'\s+'OPEN'\s+'BHP'[^/]*/", f"'PROD' 'OPEN' 'GRAT' 2* {rate} 2* 190 /", text
        )
        assert held == 1
        deck = DeckFile.from_text(text)
        wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)
        case = SimulationCase.from_deck(deck, tubing_performance=wellbore, temperature=200.0)
        return list(case.run(yield_states=False))[-1]

    @pytest.mark.slow
    def test_the_water_ledger_closes_with_the_producer_held_to_its_pressure_limit(self) -> None:
        deck = DeckFile(CO2STORE_GAS_WATER_DECK, encoding="latin-1")
        wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)
        case = SimulationCase.from_deck(deck, tubing_performance=wellbore, temperature=200.0)
        summary = list(case.run(yield_states=False))[-1]
        water = summary.ledger.components.index("water")
        assert abs(summary.ledger.relative_error[water]) < 1e-6
        assert max(abs(error) for error in summary.ledger.relative_error_after_residual) < 1e-6

    @pytest.mark.slow
    @pytest.mark.parametrize("rate", [40000.0, 70000.0, 85000.0])
    def test_the_water_ledger_closes_with_the_producer_held_to_a_rate_of_gas(
        self, rate: float
    ) -> None:
        summary = self.run_with_gas_rate(rate=rate)
        ledger = summary.ledger
        water = ledger.components.index("water")
        # The gas dries cells out as it is produced, and the water that its vapor carries away
        # from them is part of what the grid loses
        assert abs(ledger.relative_error[water]) < 1e-6
        # The gas too: what the Newton loop leaves at the end of each step adds up, and is carried
        assert max(abs(error) for error in ledger.relative_error_after_residual) < 1e-6


class TestWaterVaporBesideOilRun:
    """The gas of a model with oil carries water, and the ledgers close through the dry tags."""

    @pytest.mark.parametrize("name", ["wet_gas_water_vapor", "live_oil_water_vapor"])
    def test_what_the_newton_loop_leaves_at_the_end_of_each_step_is_carried(
        self, name: str
    ) -> None:
        case, _, _ = make_fresh_case(name=name)
        summary = list(case.run(yield_states=False))[-1]
        assert summary.steps > 0
        assert max(abs(error) for error in summary.ledger.relative_error_after_residual) < 1e-6


class TestPVTGWDeckRun:
    """A gas and water deck with `PVTGW` carries water in its gas and dries the cells by a gas injector."""

    def test_the_water_the_gas_carries_off_dries_cells_and_closes_the_ledger(self) -> None:
        case = SimulationCase.from_deck(
            DeckFile(GAS_WATER_VAPWAT_DECK, encoding="utf-8"), temperature=180.0
        )
        gas = case.model.fluid.pvt.region(1).tables.gas
        assert gas is not None and gas.has_vaporized_water

        *_, last = case.run(yield_states=True)
        state = last.state.reservoir
        dried = state.water_saturation == 0.0
        assert dried.any()
        # A dried cell holds the vapor its gas has left, short of what saturated gas holds
        saturated = gas.vaporized_water_gas_ratio(
            pressure=state.pressure, temperature=state.temperature
        )
        assert np.all(state.vaporized_water_gas_ratio[dried] < saturated[dried])  # type: ignore[index]

        water = last.summary.ledger.components.index("water")
        assert abs(last.summary.ledger.relative_error[water]) < 1e-6


class TestOilGasWaterVapwatDeckRun:
    """Oil, gas and water with `PVTGW`: dry gas takes the water and the oil of the cells by the injector."""

    def test_the_gas_dries_cells_of_their_water_and_oil_and_the_ledgers_close(self) -> None:
        case = SimulationCase.from_deck(
            DeckFile(OIL_GAS_WATER_VAPWAT_DECK, encoding="utf-8"), temperature=180.0
        )
        gas = case.model.fluid.pvt.region(1).tables.gas
        assert gas is not None and gas.water_vapor is not None

        *_, last = case.run(yield_states=True)
        state = last.state.reservoir
        dried = state.water_saturation == 0.0
        assert dried.any()
        # A dried cell holds the vapor its gas has left, short of what saturated gas holds
        saturated = gas.vaporized_water_gas_ratio(
            pressure=state.pressure, temperature=state.temperature
        )
        assert np.all(state.vaporized_water_gas_ratio[dried] < saturated[dried])  # type: ignore[index]
        assert np.any(state.oil_saturation[dried] == 0.0)

        ledger = last.summary.ledger
        water = ledger.components.index("water")
        assert abs(ledger.relative_error[water]) < 1e-6
        assert max(abs(error) for error in ledger.relative_error_after_residual) < 1e-6

    def test_a_vapor_that_is_negligible_leaves_the_run_of_the_deck_without_it(self) -> None:
        plain, _, _ = make_fresh_case(name="wet_gas")
        faint, _, _ = make_fresh_case(name="wet_gas_faint_water_vapor")
        *_, left = plain.run(yield_states=True)
        *_, right = faint.run(yield_states=True)
        for name in ("pressure", "oil_saturation", "water_saturation", "gas_saturation"):
            np.testing.assert_allclose(
                getattr(right.state.reservoir, name),
                getattr(left.state.reservoir, name),
                rtol=1e-4,
                atol=1e-4,
            )


def well_arrays(wells: typing.Any) -> dict[str, np.ndarray]:
    """Every array of a compiled well system by its path, found through the named tuples."""
    found: dict[str, np.ndarray] = {}

    def visit(value: typing.Any, path: str) -> None:
        if isinstance(value, np.ndarray):
            found[path] = value
        elif isinstance(value, tuple) and hasattr(value, "_fields"):
            for name in typing.cast(typing.Any, value)._fields:
                visit(getattr(value, name), f"{path}.{name}")

    visit(wells, "wells")
    return found


def edit_wells_case() -> SimulationCase:
    """
    A fresh SPE1 case whose schedule shuts the producer, opens it and changes its target rate,
    so a run writes the statuses and the control arrays.
    """
    from bores.wells.controls import ProducerControlMode
    from bores.wells.schedule import OpenWells, SetWellControls, ShutInWells

    case, _, _ = make_fresh_case(name="three_phase")
    return attrs.evolve(
        case,
        schedule=Schedule(
            items=(
                *case.schedule.items,
                at(time=2.0, action=ShutInWells(well_names=("PROD",))),
                at(time=3.0, action=OpenWells(well_names=("PROD",))),
                at(
                    time=4.0,
                    action=SetWellControls(
                        well_names=("PROD",),
                        mode=ProducerControlMode.OIL_RATE,
                        target_rate=1000.0,
                    ),
                ),
            )
        ),
    )


def oil_rates(case: SimulationCase) -> list[float]:
    """The case's producer oil rate at every accepted step, from a run."""
    history = HistoryObserver()
    list(case.run(observers=[history]))
    wells = history.wells_table()
    return wells[wells["name"] == "PROD"]["oil_rate"].tolist()


@pytest.mark.integration
class TestTimeStepEventInARun:
    """An item that fires at a time step fires once, the step the run reaches it."""

    def test_an_action_at_a_time_step_runs_once(self) -> None:
        from bores.schedule.base import ScheduleContext, ScheduleItem
        from bores.schedule.events import TimeStepEvent

        steps: list[Integer | None] = []

        def record_step(model: typing.Any, context: ScheduleContext) -> typing.Any:
            steps.append(context.time_step)
            return model

        case, _, _ = make_fresh_case(name="three_phase")
        item = ScheduleItem(event=TimeStepEvent(at=2), action=record_step)
        case = attrs.evolve(case, schedule=Schedule(items=(*case.schedule.items, item)))
        list(case.run())
        assert steps == [2]


@pytest.mark.integration
class TestRunLeavesTheWellsAlone:
    def test_a_run_changes_no_array_of_the_cases_compiled_wells(self) -> None:
        case = edit_wells_case()
        before = {key: value.copy() for key, value in well_arrays(case.model.wells).items()}
        list(case.run())
        after = well_arrays(case.model.wells)
        assert [
            key
            for key, value in before.items()
            if not np.array_equal(value, after[key], equal_nan=True)
        ] == []

    def test_the_schedule_does_change_the_wells_the_run_works_on(self) -> None:
        # Guards the tests here: the run does write what they check is left alone
        case = edit_wells_case()
        rates = oil_rates(case)
        assert rates != oil_rates(make_fresh_case(name="three_phase")[0])
        assert 0.0 in rates


@pytest.mark.integration
class TestACaseIsRunOnce:
    """A case records its run, so a second run is refused and `update` gives a copy for it."""

    @pytest.mark.parametrize("steps", [3, None], ids=["stopped halfway", "run to its end"])
    def test_a_used_case_is_refused_and_its_copy_gives_a_whole_run(
        self, steps: int | None
    ) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        assert case.runspec.timer is not None
        stepper = case.run()
        for _ in itertools.islice(stepper, steps):
            pass
        stepper.close()
        handle = RunHandle()
        with pytest.raises(CaseValidationError, match=r"case\.update"):
            next(case.run(handle=handle))
        assert handle.status is RunStatus.PENDING
        *_, summary = case.update(summary=SummaryReport()).run()
        assert summary.time == pytest.approx(timer_of(case).simulation_time)

    def test_a_case_refused_by_its_validation_can_be_run_once_it_is_put_right(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        with pytest.MonkeyPatch.context() as patch:

            def refuse(self: SimulationCase, report: ValidationReport | None = None) -> None:
                raise CaseValidationError("not yet")

            patch.setattr(SimulationCase, "validate", refuse)
            with pytest.raises(CaseValidationError, match="not yet"):
                next(case.run())
        assert next(case.run()).steps == 0

    def test_a_case_without_a_timer_is_refused_with_the_reason(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        case = case.update(runspec=lambda runspec: runspec.update(timer=None))
        with pytest.raises(CaseValidationError, match="timer"):
            next(case.run())


@pytest.mark.integration
class TestScheduleInARun:
    """What the actions of a schedule may change, and what stays as the case was given."""

    def test_settings_changed_on_the_way_hold_for_the_run_and_not_for_the_case(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        settings = {"maximum_step_size": 1.5}
        item = at(time=2.0, action=RetuneTimer(settings=settings))
        case = attrs.evolve(case, schedule=Schedule(items=(*case.schedule.items, item)))
        assert case.runspec.timer is not None
        before = case.runspec.timer.maximum_step_size
        assert before > settings["maximum_step_size"]
        history = HistoryObserver()
        for _ in itertools.islice(case.run(observers=[history]), 12):
            pass
        sizes = [report.step_size for report in history.steps if report.time > 2.0]
        assert max(sizes) == pytest.approx(settings["maximum_step_size"])
        copy = case.update(title="copy")
        for kept in (case, copy):
            assert kept.runspec.timer is not None
            assert kept.runspec.timer.maximum_step_size == before

    @pytest.mark.parametrize("replace", [lambda model: model._replace(), lambda model: None])
    def test_an_action_that_gives_another_model_fails_the_run(
        self, replace: typing.Callable[[typing.Any], typing.Any]
    ) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        item = at(time=2.0, action=lambda model, context: replace(model))
        case = attrs.evolve(case, schedule=Schedule(items=(*case.schedule.items, item)))
        with pytest.raises(SimulationCaseError, match="in place"):
            list(case.run())


@pytest.mark.integration
class TestCopiesAreIndependentOfARun:
    def test_a_copy_made_before_the_run_keeps_its_wells(self) -> None:
        case = edit_wells_case()
        copy = case.update(title="copy")
        before = {key: value.copy() for key, value in well_arrays(copy.model.wells).items()}
        list(case.run())
        after = well_arrays(copy.model.wells)
        assert [
            key
            for key, value in before.items()
            if not np.array_equal(value, after[key], equal_nan=True)
        ] == []

    def test_a_copy_made_after_the_run_gives_the_result_of_a_fresh_case(self) -> None:
        case = edit_wells_case()
        expected = oil_rates(edit_wells_case())
        list(case.run())
        assert oil_rates(case.update(title="copy")) == expected

    def test_two_copies_run_one_after_the_other_give_the_same_result(self) -> None:
        case = edit_wells_case()
        first, second = case.update(title="first"), case.update(title="second")
        assert oil_rates(first) == oil_rates(second)

    def test_a_copy_has_its_own_timer_and_summary(self) -> None:
        case = edit_wells_case()
        list(case.run())
        copy = case.update(title="copy")
        assert copy.runspec.timer is not case.runspec.timer
        assert timer_of(copy).elapsed_time == 0.0
        assert copy.summary is not case.summary
        assert copy.summary.records == []


@pytest.mark.integration
class TestMemoryIsNotDuplicated:
    def test_the_read_only_arrays_stay_shared_with_a_copy_and_the_written_ones_do_not(
        self,
    ) -> None:
        case = edit_wells_case()
        copy = case.update(title="copy")
        mine, theirs = well_arrays(case.model.wells), well_arrays(copy.model.wells)
        shared = {key for key in mine if np.shares_memory(mine[key], theirs[key])}
        assert "wells.perforations.cell_indices" in shared
        assert "wells.perforations.well_offsets" in shared
        assert "wells.reference_depths" in shared
        for key in (
            "wells.controls.target_rates",
            "wells.open_statuses",
            "wells.schedule_statuses",
            "wells.perforations.well_indices",
            "wells.perforations.completion_statuses",
        ):
            assert key not in shared


class TestWallTime:
    """The wall time of a run is the time it works, not the time the caller holds it."""

    def test_the_time_the_caller_keeps_between_two_updates_is_not_counted(self) -> None:
        pause = 0.15
        waiter = threading.Event()
        updates = 0
        started = clock.perf_counter()
        summary = None
        for update in run_case(build_case(), yield_states=False):
            summary = update
            updates += 1
            waiter.wait(timeout=pause)
        total = clock.perf_counter() - started
        assert summary is not None and updates >= 3
        assert summary.wall_time <= total - 0.8 * pause * updates


class TestTimerBalanceLimits:
    """The timer's balance limits tighten what Newton accepts, an absolute one as a fraction of the pore volume."""

    @staticmethod
    def make_timer(**limits: float):
        from bores.timestep.control import Timer

        return Timer(
            initial_step_size=1.0,
            maximum_step_size=10.0,
            minimum_step_size=0.1,
            simulation_time=100.0,
            **limits,
        )

    def test_an_absolute_limit_is_a_fraction_of_the_pore_volume(self) -> None:
        from bores.simulation.case.run import with_timer_balance_limits

        options = NewtonOptions()
        tightened = with_timer_balance_limits(
            options=options,
            timer=self.make_timer(maximum_absolute_oil_mbe=1e-9 * 1e6),
            pore_volume=1e6,
        )
        assert tightened.mass_balance_tolerance == pytest.approx(1e-9)

    def test_a_limit_looser_than_newtons_own_changes_nothing(self) -> None:
        from bores.simulation.case.run import with_timer_balance_limits

        options = NewtonOptions()
        same = with_timer_balance_limits(
            options=options,
            timer=self.make_timer(maximum_absolute_oil_mbe=1e9),
            pore_volume=1e6,
        )
        assert same is options


class TestWellChangesLog:
    def make_limited_case(self) -> SimulationCase:
        case, _, _ = make_tiny_case(name="three_phase_economic_limit")
        return case.update(
            runspec=lambda runspec: runspec.update(
                timer=lambda timer: timer and timer.update(simulation_time=10.0)
            )
        )

    def test_a_well_shut_by_an_economic_limit_is_logged_with_the_limit_it_breached(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="bores.schedule.changes"):
            list(run_case(self.make_limited_case()))
        messages = [record.getMessage() for record in caplog.records]
        shut = [message for message in messages if "shut by an economic limit" in message]
        assert len(shut) == 1
        assert re.fullmatch(
            r"Well PROD shut by an economic limit \(oil rate .* < .*\) at t=.* d\.", shut[0]
        )

    def test_connections_a_solve_closed_and_reopened_are_logged_by_well(self, caplog):
        perforations = types.SimpleNamespace(
            well_offsets=np.array([0, 2, 6]),
            cell_indices=np.arange(6),
            completion_statuses=np.ones(6, dtype=np.int64),
            connection_limit_actions=np.full(6, -1, dtype=np.int64),
        )
        compiled = types.SimpleNamespace(
            names=["PROD", "INJ"],
            perforations=perforations,
            controls=types.SimpleNamespace(limits=types.SimpleNamespace()),
        )
        terms = types.SimpleNamespace(
            compiled=compiled,
            workspace=types.SimpleNamespace(active_limit_rows=np.full(2, -1)),
        )
        grid = types.SimpleNamespace(ijk_index=lambda cell: (cell, 0, 0))
        before = np.array([1, 1, 1, 1, 0, 1])
        after = np.array([0, 1, 0, 0, 1, 1])
        with caplog.at_level(logging.DEBUG, logger="bores.schedule.changes"):
            case_changes.log_connection_changes(
                workspace=types.SimpleNamespace(wells=terms),  # type: ignore[arg-type]
                before=before,
                after=after,
                grid=grid,  # type: ignore[arg-type]
                time=3.0,
                time_unit="d",
            )
        assert [record.getMessage() for record in caplog.records] == [
            "Well PROD connection (1,1,1) closed by a workover at t=3 d.",
            "Well INJ connection (5,1,1) reopened by a workover at t=3 d.",
            "Well INJ 2 connections closed ((3,1,1), (4,1,1)) by a workover at t=3 d.",
        ]

    def test_nothing_is_logged_when_debug_is_off(self, caplog):
        with caplog.at_level(logging.INFO, logger="bores.schedule.changes"):
            list(run_case(self.make_limited_case()))
        assert not [r for r in caplog.records if r.name == "bores.schedule.changes"]


class TestRunWithoutWells:
    def test_a_deck_with_no_wells_loads_and_runs_with_zero_field_vectors(self, tmp_path):
        text = DECKS["three_phase"]()
        path = tmp_path / "NO_WELLS.DATA"
        path.write_text(text[: text.index("WELSPECS")] + "TSTEP\n31 28 31 30 /\n\nEND\n")

        with pytest.warns(UserWarning, match="does not define with `WELSPECS`"):
            case = SimulationCase.from_deck(
                DeckFile(str(path), encoding="utf-8"), temperature=200.0
            )
        assert case.model.wells is None

        summary = list(run_case(case))[-1]
        assert summary.steps > 0
        assert summary.report is not None
        assert {record.value for record in summary.report.get("FOPR")} == {0.0}
