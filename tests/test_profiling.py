"""Tests for `bores.profiling` and the run's and the solver's use of it."""

import logging
import sys
import tracemalloc

import pytest

from bores.profiling import (
    ASSEMBLY,
    ATTEMPTS,
    LINEAR_SOLVE,
    LINEARIZATIONS,
    NEWTON_ITERATIONS,
    NUMBER_OF_ENTRIES,
    NUMBER_OF_PHASES,
    NUMBER_OF_SOLVER_PHASES,
    PHASE_LABELS,
    WELLS,
    RunProfile,
    new_profile,
)
from bores.simulation.control import RunHandle
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, StepReport
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.newton.newton import assemble_iterate, run_newton
from tests.solvers.factories import make_case_with_wells, make_fresh_case


def make_attempt(*, assembly: int, newton_iterations: int) -> list[int]:
    profile = new_profile()
    profile[ASSEMBLY] = assembly
    profile[NEWTON_ITERATIONS] = newton_iterations
    return profile


class TestRunProfile:
    def test_an_accepted_attempt_adds_to_the_accepted_totals_only(self) -> None:
        profile = RunProfile()
        profile.add_attempt(profile=make_attempt(assembly=5, newton_iterations=2), accepted=True)
        assert profile.accepted[ASSEMBLY] == 5
        assert profile.wasted[ASSEMBLY] == 0
        assert (profile.accepted[ATTEMPTS], profile.wasted[ATTEMPTS]) == (1, 0)

    def test_a_cut_attempt_adds_to_the_wasted_totals_only(self) -> None:
        profile = RunProfile()
        profile.add_attempt(profile=make_attempt(assembly=7, newton_iterations=3), accepted=False)
        assert profile.accepted[ASSEMBLY] == 0
        assert profile.wasted[ASSEMBLY] == 7
        assert profile.wasted[NEWTON_ITERATIONS] == 3
        assert (profile.accepted[ATTEMPTS], profile.wasted[ATTEMPTS]) == (0, 1)

    def test_the_whole_run_counts_both_kinds_of_attempt(self) -> None:
        profile = RunProfile()
        profile.add_attempt(
            profile=make_attempt(assembly=1_000_000_000, newton_iterations=2), accepted=True
        )
        profile.add_attempt(
            profile=make_attempt(assembly=500_000_000, newton_iterations=4), accepted=False
        )
        assert profile.seconds(ASSEMBLY) == pytest.approx(1.5)
        assert profile.wasted_seconds(ASSEMBLY) == pytest.approx(0.5)
        assert profile.count(NEWTON_ITERATIONS) == 6
        assert profile.count(ATTEMPTS) == 2

    def test_the_loops_own_time_goes_to_the_accepted_totals(self) -> None:
        profile = RunProfile()
        profile.add_time(phase=NUMBER_OF_SOLVER_PHASES, nanoseconds=9)
        assert profile.accepted[NUMBER_OF_SOLVER_PHASES] == 9

    def test_the_block_lists_every_phase_and_the_shares_sum_to_the_whole_run(self) -> None:
        profile = RunProfile()
        for index in range(NUMBER_OF_PHASES):
            profile.accepted[index] = (index + 1) * 10_000_000
        profile.wasted[ASSEMBLY] = 20_000_000
        wall_time = profile.timed_seconds() + 0.3
        block = profile.describe(wall_time=wall_time)
        for label in PHASE_LABELS:
            assert label in block
        shares = [
            float(line.split("%")[0].split()[-1])
            for line in block.splitlines()
            if line.split() and any(line.startswith(label) for label in (*PHASE_LABELS, "Other"))
        ]
        assert sum(shares) == pytest.approx(100.0, abs=0.6)

    def test_the_table_holds_the_labels_and_figures_of_the_text(self) -> None:
        profile = RunProfile()
        for index in range(NUMBER_OF_PHASES):
            profile.accepted[index] = (index + 1) * 10_000_000
        wall_time = profile.timed_seconds() + 0.3
        text = profile.describe(wall_time=wall_time)
        table = profile.describe(wall_time=wall_time, table=True)
        for line in text.splitlines()[1:]:
            label = line[:24].strip()
            figures = line[24:].split()
            assert label in table
            assert all(figure in table for figure in figures)
        narrow = profile.describe(wall_time=wall_time, table=True, table_width=30)
        assert (
            max(len(line) for line in narrow.splitlines())
            <= 30
            < max(len(line) for line in table.splitlines())
        )

    def test_the_totals_as_numbers_carry_every_phase_and_counter(self) -> None:
        values = RunProfile().as_dict(wall_time=2.0)
        assert values["assembly_seconds"] == 0.0
        assert values["linearizations_wasted"] == 0
        assert values["wall_time"] == 2.0
        assert values["untimed_seconds"] == 2.0


@pytest.mark.integration
class TestRunProfileOfARun:
    @pytest.fixture(scope="class")
    def outcome(self):
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        updates = list(case.run(yield_states=True, observers=[history]))
        return history, updates[-1].summary

    def test_the_counters_of_the_accepted_steps_are_the_runs(self, outcome) -> None:
        history, summary = outcome
        profile = summary.profile
        assert profile.accepted[NEWTON_ITERATIONS] == summary.newton_iterations
        assert profile.accepted[ATTEMPTS] == summary.steps
        assert profile.wasted[ATTEMPTS] == summary.rejections
        assert (
            sum(step.profile.linearizations for step in history.steps)
            == (profile.accepted[LINEARIZATIONS])
        )

    def test_the_phases_take_no_more_than_the_wall_time(self, outcome) -> None:
        _, summary = outcome
        assert 0.0 < summary.profile.timed_seconds() <= summary.wall_time
        assert summary.profile.setup_seconds > 0.0

    def test_the_summary_describes_the_profile(self, outcome) -> None:
        _, summary = outcome
        block = summary.describe_profile()
        assert "Linear solve" in block and "Newton iterations" in block
        assert summary.profile_totals()["newton_iterations"] == summary.newton_iterations

    def test_a_step_report_keeps_a_few_numbers_of_its_profile(self, outcome) -> None:
        history, _ = outcome
        profile = history.steps[0].profile
        assert profile is not None
        assert len(profile.seconds) == NUMBER_OF_SOLVER_PHASES
        size = sys.getsizeof(profile) + sys.getsizeof(profile.seconds)
        size += sum(sys.getsizeof(value) for value in profile.seconds)
        assert size < 600

    def test_the_end_of_the_run_logs_the_profile(self, caplog: pytest.LogCaptureFixture) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        with caplog.at_level(logging.INFO):
            for _ in case.run():
                pass
        assert "Run profile" in caplog.text and "Well resolution" in caplog.text


@pytest.mark.integration
class TestCutAttempts:
    def test_a_cut_attempt_is_wasted_work(self) -> None:
        handle = RunHandle()

        class StopOnRejection(RunObserver):
            def on_step_rejected(self, report: RejectionReport) -> None:
                handle.stop("cut once")

        case, _, _ = make_fresh_case(name="three_phase")
        options = NewtonOptions(maximum_newton_iterations=1)
        summary = list(
            case.run(newton_options=options, handle=handle, observers=[StopOnRejection()])
        )[-1]
        profile = summary.profile
        assert profile.wasted[ATTEMPTS] == 1
        assert profile.accepted[ATTEMPTS] == 0
        assert profile.wasted[LINEARIZATIONS] > 0
        assert profile.accepted[LINEARIZATIONS] == 0
        assert profile.wasted_seconds(ASSEMBLY) > 0.0


@pytest.mark.integration
class TestProfileMemory:
    def test_what_the_profile_keeps_does_not_grow_with_the_steps(self) -> None:
        def retained(stop_after: int) -> int:
            handle = RunHandle()

            class Stop(RunObserver):
                def on_step_accepted(self, report: StepReport) -> None:
                    if report.step >= stop_after:
                        handle.stop("enough")

            case, _, _ = make_fresh_case(name="three_phase")
            tracemalloc.start()
            try:
                for _ in case.run(handle=handle, observers=[Stop()]):
                    pass
                snapshot = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()
            traces = snapshot.filter_traces([tracemalloc.Filter(True, "*profiling.py")])
            return sum(statistic.size for statistic in traces.statistics("filename"))

        assert abs(retained(30) - retained(5)) < 1024


class TestProfileSwitch:
    """Whether a run is profiled: the run's argument, then its spec, then `BORES_PROFILE`, then on."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("1", True),
            ("true", True),
            ("ON", True),
            (" Yes ", True),
            ("0", False),
            ("False", False),
            ("off", False),
            ("NO", False),
        ],
    )
    def test_the_environment_variable_reads_a_switch_in_any_case(
        self, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
    ) -> None:
        from bores.simulation.runspec.options.output import OutputOptions

        monkeypatch.setenv("BORES_PROFILE", value)
        assert OutputOptions().profile is expected

    def test_a_run_is_profiled_when_the_variable_is_not_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.simulation.runspec.options.output import OutputOptions

        monkeypatch.delenv("BORES_PROFILE", raising=False)
        assert OutputOptions().profile is True

    def test_a_value_that_is_not_a_switch_is_refused_naming_the_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.errors import ValidationError
        from bores.simulation.runspec.options.output import OutputOptions

        monkeypatch.setenv("BORES_PROFILE", "maybe")
        with pytest.raises(ValidationError, match="BORES_PROFILE"):
            OutputOptions()

    @pytest.mark.integration
    @pytest.mark.parametrize(
        ("argument", "spec", "expected"),
        [
            (None, True, True),
            (None, False, False),
            (True, False, True),
            (False, True, False),
            (True, True, True),
            (False, False, False),
        ],
    )
    def test_the_argument_of_the_run_takes_the_place_of_the_spec(
        self, argument: bool | None, spec: bool, expected: bool
    ) -> None:
        handle = RunHandle()
        handle.stop("not needed")
        case, _, _ = make_fresh_case(name="three_phase")
        case = case.update(
            runspec=lambda runspec: runspec.update(
                output_options=lambda options: options.update(profile=spec)
            )
        )
        summary = list(case.run(profile=argument, handle=handle))[-1]
        assert (summary.profile is not None) is expected

    @pytest.mark.integration
    def test_a_run_that_is_not_profiled_reads_no_clock_and_gives_the_same_states(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import time

        import numpy as np

        readings = []
        real = time.perf_counter_ns

        def counted() -> int:
            readings.append(1)
            return real()

        def run_three_steps(profile: bool):
            handle = RunHandle()

            class StopAfterThree(RunObserver):
                def on_step_accepted(self, report: StepReport) -> None:
                    if report.step >= 3:
                        handle.stop("enough")

            case, _, _ = make_fresh_case(name="three_phase")
            return list(
                case.run(
                    yield_states=True,
                    profile=profile,
                    handle=handle,
                    observers=[StopAfterThree()],
                )
            )[-1]

        monkeypatch.setattr(time, "perf_counter_ns", counted)
        off = run_three_steps(False)
        assert readings == []
        assert off.summary.profile is None and off.summary.profile_totals() == {}
        on = run_three_steps(True)
        assert readings
        assert on.summary.profile is not None
        assert np.array_equal(
            np.asarray(off.state.reservoir.pressure), np.asarray(on.state.reservoir.pressure)
        )
        assert off.summary.newton_iterations == on.summary.newton_iterations

    @pytest.mark.integration
    def test_a_step_report_of_a_run_that_is_not_profiled_has_no_profile(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        handle = RunHandle()

        class StopAfterOne(RunObserver):
            def on_step_accepted(self, report: StepReport) -> None:
                handle.stop("enough")

        list(case.run(profile=False, handle=handle, observers=[history, StopAfterOne()]))
        assert history.steps and history.steps[0].profile is None


class TestAssembleIterate:
    def test_it_assembles_what_assemble_system_does_and_times_both_parts(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=0.5, time=0.5)
        expected = workspace.system.residual.copy()
        workspace.system.residual[:] = 0.0
        profile = new_profile()
        import time

        finished = assemble_iterate(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5,
            relax_wells=False,
            profile=profile,
            started=time.perf_counter_ns(),
        )
        assert (workspace.system.residual == expected).all()
        assert finished > 0
        assert profile[ASSEMBLY] > 0 and profile[WELLS] > 0
        assert profile[LINEARIZATIONS] == 1


class TestNewtonProfile:
    def test_the_counters_are_those_of_the_result(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        profile = new_profile()
        result = run_newton(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5,
            newton_options=NewtonOptions(),
            profile=profile,
        )
        assert result.converged
        assert profile[NEWTON_ITERATIONS] == result.iterations
        assert profile[LINEARIZATIONS] == result.iterations + 1
        assert profile[LINEAR_SOLVE] > 0


def test_a_profile_has_an_entry_for_every_phase_and_counter() -> None:
    assert len(new_profile()) == NUMBER_OF_ENTRIES
