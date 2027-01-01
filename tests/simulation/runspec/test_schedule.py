"""Tests for `bores.simulation.runspec.schedule`."""

import pytest

from bores.deck import DeckFile
from bores.errors import SimulationCaseError, ValidationError
from bores.schedule.base import Schedule
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from bores.simulation.runspec.options.newton import NewtonOptions, StepLimitOptions
from bores.simulation.runspec.options.wells import WellSolveOptions
from bores.simulation.runspec.schedule import (
    RetuneSolver,
    apply_solver_changes,
    load_solver_schedule,
)
from tests.simulation.factories import build_case, with_action

HEAD = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def deck(*, start: str = "", later: str) -> DeckFile:
    """A deck whose `TUNING` records are `start` at time zero and `later` after 10 days."""
    return DeckFile(f"{HEAD}{start}TSTEP\n 10 /\n{later}TSTEP\n 5 /\n", encoding="utf-8")


class TestLoadSolverSchedule:
    """A `TUNING` after the start becomes a change of the solver at its date."""

    def test_a_later_tuning_gives_one_item_at_its_date_with_the_items_that_changed(self) -> None:
        (item,) = load_solver_schedule(
            deck(start="TUNING\n /\n /\n 12 2 15 /\n", later="TUNING\n /\n /\n 80 2 15 /\n")
        )
        assert item.event.at == 10.0
        assert item.action.newton_options == {"maximum_newton_iterations": 80}

    def test_an_item_set_back_to_its_default_goes_back_to_the_options_default(self) -> None:
        (item,) = load_solver_schedule(
            deck(start="TUNING\n /\n /\n 12 2 15 /\n", later="TUNING\n /\n /\n /\n")
        )
        defaults = NewtonOptions()
        assert item.action.newton_options == {
            "minimum_newton_iterations": defaults.minimum_newton_iterations,
            "maximum_linear_iterations": defaults.maximum_linear_iterations,
        }

    def test_a_later_tuning_that_changes_nothing_gives_no_item(self) -> None:
        assert (
            load_solver_schedule(
                deck(start="TUNING\n /\n /\n 20 /\n", later="TUNING\n /\n /\n 20 /\n")
            )
            == ()
        )

    @pytest.mark.parametrize(
        ("iteration", "item_name"),
        [("0", "NEWTMX"), ("12 -1", "NEWTMN"), ("12 20", "NEWTMN"), ("12 1 0", "LITMAX")],
    )
    def test_an_invalid_item_raises_naming_it(self, iteration: str, item_name: str) -> None:
        with pytest.raises(ValidationError, match=item_name):
            load_solver_schedule(deck(later=f"TUNING\n /\n /\n {iteration} /\n"))

    def test_a_limit_above_fifty_is_taken(self) -> None:
        (item,) = load_solver_schedule(deck(later="TUNING\n /\n /\n 100 /\n"))
        assert item.action.newton_options["maximum_newton_iterations"] == 100


class TestLaterWellIterationLimits:
    """A later `TUNING` changes the well solve's iteration limits as the first one sets them."""

    def test_a_raised_limit_is_a_change_and_one_set_back_returns_to_the_default(self) -> None:
        (raised, lowered) = load_solver_schedule(
            DeckFile(
                f"{HEAD}TSTEP\n 10 /\nTUNING\n /\n /\n 2* 100 1* 500 /\nTSTEP\n 5 /\n"
                "TUNING\n /\n /\n 2* 100 /\nTSTEP\n 5 /\n",
                encoding="utf-8",
            )
        )
        assert raised.action.well_solve_options == {"maximum_well_iterations": 500}
        default = WellSolveOptions().maximum_well_iterations
        assert lowered.action.well_solve_options == {"maximum_well_iterations": default}


class TestApplySolverChanges:
    """The queued settings are swapped in once, then the queue is empty."""

    def test_the_settings_replace_the_options_and_the_queue_empties(self) -> None:
        pending = {
            "newton_options": {"maximum_newton_iterations": 80},
            "step_limit_options": {"maximum_saturation_change": 0.3},
        }
        options, limits = apply_solver_changes(
            pending=pending, options=NewtonOptions(), step_limits=StepLimitOptions()
        )
        assert options.maximum_newton_iterations == 80
        assert limits.maximum_saturation_change == 0.3
        assert pending == {}

    def test_an_empty_queue_gives_the_same_objects(self) -> None:
        options, limits = NewtonOptions(), StepLimitOptions()
        assert apply_solver_changes(pending={}, options=options, step_limits=limits) == (
            options,
            limits,
        )


@pytest.mark.integration
class TestARunWithARetune:
    """The run applies the change from its date, and a restart keeps it in force."""

    ONE_ITERATION = RetuneSolver(newton_options={"maximum_newton_iterations": 1})

    def test_the_change_holds_from_its_date_and_not_before(self) -> None:
        case = with_action(case=build_case(), action=self.ONE_ITERATION)
        reached = 0.0
        with pytest.raises(SimulationCaseError):
            for item in run_case(case):
                reached = item.time
        assert reached >= 5.0

    def test_a_restart_after_the_change_has_it_in_force(self) -> None:
        checkpoint: RunCheckpoint | None = None
        for item in run_case(build_case()):
            if item.time > 6.0:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                break
        assert checkpoint is not None
        case = with_action(case=build_case(), action=self.ONE_ITERATION)
        assert isinstance(case.schedule, Schedule)
        with pytest.raises(SimulationCaseError):
            for _ in run_case(case, restart=checkpoint):
                pass
