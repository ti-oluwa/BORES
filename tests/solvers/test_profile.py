"""Tests for `bores.solvers.profile` and the solver's use of it."""

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly import assemble_system, begin_step
from bores.solvers.newton import assemble_iterate, run_newton
from bores.solvers.profile import (
    ASSEMBLY,
    LINEAR_SOLVE,
    LINEARIZATIONS,
    NEWTON_ITERATIONS,
    NUMBER_OF_ENTRIES,
    WELLS,
    new_profile,
)
from tests.solvers.factories import make_case_with_wells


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
