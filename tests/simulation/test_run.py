"""Tests for `bores.simulation.run`."""

import pytest

from bores.blackoil.state import BlackOilModelState
from bores.errors import SimulationCaseError
from bores.simulation.run import run, states_of
from bores.simulation.runspec.options.newton import NewtonOptions
from tests.solvers.factories import make_fresh_case


@pytest.mark.integration
class TestCaseRunMethod:
    def test_it_runs_the_case_like_the_run_function(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = list(case.run(yield_states=True))
        states, summary = [update.state for update in updates], updates[-1].summary
        assert states[-1].time == pytest.approx(case.runspec.timer.simulation_time)
        assert summary.steps == len(states) - 1

    def test_the_newton_options_reach_the_solve(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        options = NewtonOptions(maximum_newton_iterations=1)
        with pytest.raises(SimulationCaseError):
            for _ in case.run(newton_options=options):
                pass


@pytest.mark.integration
class TestStatesOnly:
    """`states_of` turns the run's updates into the model states a `DataStream` takes."""

    def test_it_yields_the_state_of_every_update_in_order(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        expected = [update.state.time for update in run(case, yield_states=True)]
        case, _, _ = make_fresh_case(name="three_phase")
        states = list(states_of(run(case, yield_states=True)))
        assert all(isinstance(state, BlackOilModelState) for state in states)
        assert [state.time for state in states] == expected

    def test_a_summary_is_not_a_state(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        assert list(states_of(run(case))) == []

    def test_stopping_early_closes_the_run(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        updates = run(case, yield_states=True)
        states = states_of(updates)
        next(states)
        states.close()
        with pytest.raises(StopIteration):
            next(updates)
