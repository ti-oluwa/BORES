"""Tests for `bores.timestep.deck`."""

import typing
import warnings

import attrs
import pytest

from bores.deck import DeckFile
from bores.deck.keywords.schedule import TUNING
from bores.errors import ValidationError
from bores.schedule.base import Schedule, ScheduleContext
from bores.timestep.control import Timer
from bores.timestep.deck import (
    TUNING_DEFAULTS,
    get_tuning_at_start,
    get_tuning_occurrences,
    load_summary_quantities,
    load_timer,
    load_timer_schedule,
    tuning_to_timer_settings,
)
from bores.timestep.schedule import TIMER_CONTEXT_KEY, RetuneTimer
from bores.timestep.summary import NewtonIterations, TimeStepSize
from bores.types import Number, UnitSystem

HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 2 2 1 1 F /\n"


def load(summary: str) -> list[object]:
    deck = DeckFile(HEADER + f"SUMMARY\n{summary}SCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8")
    return load_summary_quantities(deck)


class TestLoadSummaryQuantities:
    """`TIMESTEP` and `NEWTON` in the `SUMMARY` section become the time stepping vectors."""

    def test_timestep_requests_the_step_size(self) -> None:
        (quantity,) = load("TIMESTEP\n")
        assert isinstance(quantity, TimeStepSize)

    def test_newton_requests_the_iteration_count(self) -> None:
        (quantity,) = load("NEWTON\n")
        assert isinstance(quantity, NewtonIterations)

    def test_both_come_in_a_fixed_order_whatever_the_deck_order(self) -> None:
        quantities = load("NEWTON\nTIMESTEP\n")
        assert [type(quantity) for quantity in quantities] == [TimeStepSize, NewtonIterations]

    @pytest.mark.parametrize("summary", ["", "FOPR\n", "MLINEARS\n"])
    def test_a_deck_that_requests_neither_gives_none(self, summary: str) -> None:
        assert load(summary) == []


def deck(body: str, *, unit: str = "FIELD") -> DeckFile:
    return DeckFile(f"{unit}\nSPECGRID\n 2 2 1 1 F /\n{body}", encoding="utf-8")


def tuning(time_step: str = "", convergence: str = "", iteration: str = "") -> str:
    """A `TUNING` record, one line for each of its three groups."""
    return f"TUNING\n {time_step} /\n {convergence} /\n {iteration} /\n"


TUNING_ITEMS: dict[str, set[str]] = {
    group: {field.name for field in fields} for group, fields in TUNING.records
}
"""The item names of each `TUNING` group."""


class TestTuningDefaults:
    """What each `TUNING` item is when the deck leaves it out."""

    def test_every_item_of_the_keyword_has_its_default(self) -> None:
        for _, fields in TUNING.records:
            for field in fields:
                assert TUNING_DEFAULTS[field.name] == field.default

    def test_the_step_size_defaults_are_the_ones_a_timer_falls_back_on(self) -> None:
        assert TUNING_DEFAULTS["initial_time_step"] == 1.0
        assert TUNING_DEFAULTS["maximum_time_step"] == 365.0
        assert TUNING_DEFAULTS["minimum_time_step"] == 0.01


class TestGetTuning:
    """`TUNING` can appear many times, and only the one at the start applies from the start."""

    def test_a_deck_without_tuning_has_none(self) -> None:
        assert get_tuning_occurrences(deck("TSTEP\n 10 /\n")) == []
        assert get_tuning_at_start(deck("TSTEP\n 10 /\n")) is None

    def test_the_groups_are_read_by_name(self) -> None:
        found = get_tuning_at_start(deck(tuning("0.5 20", iteration="15") + "TSTEP\n 10 /\n"))
        assert found is not None
        assert found["time_step"]["initial_time_step"] == 0.5
        assert found["time_step"]["maximum_time_step"] == 20.0
        assert found["iteration"]["maximum_newton_iterations"] == 15

    def test_every_occurrence_is_listed_with_the_time_it_takes_effect(self) -> None:
        body = tuning("1") + "TSTEP\n 10 /\n" + tuning("2") + "TSTEP\n 5 /\n"
        times = [occurrence["schedule_time"] for occurrence in get_tuning_occurrences(deck(body))]
        assert times == [0.0, 10.0]

    def test_a_tuning_after_the_start_is_not_the_one_at_the_start(self) -> None:
        body = "TSTEP\n 10 /\n" + tuning("2") + "TSTEP\n 5 /\n"
        assert get_tuning_at_start(deck(body)) is None

    def test_when_several_are_at_the_start_the_last_written_wins(self) -> None:
        body = tuning("1") + tuning("3") + "TSTEP\n 10 /\n"
        found = get_tuning_at_start(deck(body))
        assert found is not None
        assert found["time_step"]["initial_time_step"] == 3.0


class TestTuningToTimerSettings:
    """Only the `TUNING` items a timer can use, and only when they depart from their default."""

    def groups(self, **items: Number) -> dict[str, dict[str, typing.Any]]:
        time_step = {k: v for k, v in items.items() if k in TUNING_ITEMS["time_step"]}
        convergence = {k: v for k, v in items.items() if k in TUNING_ITEMS["convergence"]}
        return {"time_step": time_step, "convergence": convergence}

    def test_nothing_set_gives_nothing(self) -> None:
        assert tuning_to_timer_settings(None, include_step_sizes=False) == {}
        assert tuning_to_timer_settings(self.groups(), include_step_sizes=False) == {}

    def test_the_step_sizes_are_always_given_when_asked_for(self) -> None:
        assert tuning_to_timer_settings(None, include_step_sizes=True) == {
            "initial_step_size": 1.0,
            "maximum_step_size": 365.0,
            "minimum_step_size": 0.01,
        }

    def test_a_step_size_that_departs_from_its_default_is_taken_even_when_not_asked_for(
        self,
    ) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_time_step=20.0), include_step_sizes=False
        )
        assert settings == {"maximum_step_size": 20.0}

    def test_given_step_sizes_replace_the_defaults(self) -> None:
        settings = tuning_to_timer_settings(
            self.groups(initial_time_step=2.0, maximum_time_step=30.0, minimum_time_step=0.5),
            include_step_sizes=True,
        )
        assert settings == {
            "initial_step_size": 2.0,
            "maximum_step_size": 30.0,
            "minimum_step_size": 0.5,
        }

    def test_the_increase_factor_becomes_the_growth_limit(self) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_time_step_increase_factor=2.0), include_step_sizes=False
        )
        assert settings == {"maximum_growth_per_step": 2.0, "fast_growth_limit": 2.0}

    def test_the_factor_after_a_convergence_failure_limits_the_regrowth(self) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_increase_factor_after_convergence_failure=1.2),
            include_step_sizes=False,
        )
        assert settings == {"post_failure_growth_limit": 1.2}

    @pytest.mark.parametrize("factor", [1.25, 0.5])
    def test_a_regrowth_factor_that_is_the_default_or_shrinks_is_ignored(
        self, factor: Number
    ) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_increase_factor_after_convergence_failure=factor),
            include_step_sizes=False,
        )
        assert settings == {}

    @pytest.mark.parametrize("factor", [3.0, 1.0, 0.5])
    def test_an_increase_factor_that_is_the_default_or_does_not_increase_is_ignored(
        self, factor: Number
    ) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_time_step_increase_factor=factor), include_step_sizes=False
        )
        assert settings == {}

    def test_the_cut_factor_becomes_the_backoff_and_the_harder_cut_never_exceeds_it(self) -> None:
        mild = tuning_to_timer_settings(
            self.groups(convergence_failure_cut_factor=0.4), include_step_sizes=False
        )
        assert mild == {"backoff_factor": 0.4, "aggressive_backoff_factor": 0.25}
        strong = tuning_to_timer_settings(
            self.groups(convergence_failure_cut_factor=0.2), include_step_sizes=False
        )
        assert strong == {"backoff_factor": 0.2, "aggressive_backoff_factor": 0.2}

    @pytest.mark.parametrize("factor", [0.1, 0.0, 1.0, 1.5])
    def test_a_cut_factor_that_is_the_default_or_not_a_cut_is_ignored(
        self, factor: Number
    ) -> None:
        settings = tuning_to_timer_settings(
            self.groups(convergence_failure_cut_factor=factor), include_step_sizes=False
        )
        assert settings == {}

    def test_the_material_balance_limit_becomes_the_relative_mbe_limit(self) -> None:
        settings = tuning_to_timer_settings(
            self.groups(maximum_material_balance_error=5e-6), include_step_sizes=False
        )
        assert settings == {"maximum_total_relative_mbe": pytest.approx(5e-6)}

    def test_items_with_no_timer_setting_are_not_carried_over(self) -> None:
        settings = tuning_to_timer_settings(
            {
                "time_step": {"minimum_time_step_cut_factor": 0.9},
                "convergence": {"target_time_truncation_error": 5.0},
                "iteration": {"maximum_newton_iterations": 40},
            },
            include_step_sizes=False,
        )
        assert settings == {}

    def test_every_setting_it_gives_is_one_a_timer_accepts(self) -> None:
        settings = tuning_to_timer_settings(
            self.groups(
                initial_time_step=2.0,
                maximum_time_step_increase_factor=2.0,
                convergence_failure_cut_factor=0.3,
                maximum_material_balance_error=1e-5,
            ),
            include_step_sizes=True,
        )
        timer = Timer(simulation_time=100.0, **settings)
        assert timer.maximum_growth_per_step == 2.0
        assert timer.fast_growth_limit == 2.0
        assert timer.backoff_factor == 0.3


class TestLoadTimer:
    """A timer for the run the deck describes."""

    def test_the_run_lasts_to_the_end_of_the_last_tstep(self) -> None:
        timer = load_timer(deck("TSTEP\n 10 20 /\n"))
        assert timer is not None
        assert timer.simulation_time == 30.0

    def test_the_run_lasts_to_the_last_date(self) -> None:
        timer = load_timer(
            deck("START\n 1 JAN 2020 /\nDATES\n 11 JAN 2020 /\n 31 JAN 2020 /\n/\n")
        )
        assert timer is not None
        assert timer.simulation_time == pytest.approx(30.0)

    def test_a_deck_with_no_schedule_length_has_no_timer(self) -> None:
        assert load_timer(deck("")) is None
        assert load_timer(deck("TUNING\n /\n /\n /\n")) is None

    def test_the_step_sizes_default_to_the_ones_eclipse_does(self) -> None:
        timer = load_timer(deck("TSTEP\n 400 /\n"))
        assert timer is not None
        assert (timer.initial_step_size, timer.maximum_step_size, timer.minimum_step_size) == (
            1.0,
            365.0,
            0.01,
        )

    def test_the_other_settings_stay_at_the_timers_own_defaults(self) -> None:
        timer = load_timer(deck(tuning() + "TSTEP\n 10 /\n"))
        assert timer is not None
        assert timer.maximum_growth_per_step == attrs.fields(Timer).maximum_growth_per_step.default
        assert timer.backoff_factor == 0.5
        assert timer.maximum_total_relative_mbe is None

    @pytest.mark.parametrize(
        ("unit", "expected"),
        [("FIELD", UnitSystem.FIELD), ("METRIC", UnitSystem.METRIC), ("LAB", UnitSystem.LAB)],
    )
    def test_the_timer_uses_the_decks_unit_system(self, unit: str, expected: UnitSystem) -> None:
        timer = load_timer(deck("TSTEP\n 10 /\n", unit=unit))
        assert timer is not None
        assert timer.unit_system is expected
        assert timer.simulation_time == 10.0

    def test_tuning_step_sizes_are_used(self) -> None:
        timer = load_timer(deck(tuning("0.5 20 0.2") + "TSTEP\n 100 /\n"))
        assert timer is not None
        assert (timer.initial_step_size, timer.maximum_step_size, timer.minimum_step_size) == (
            0.5,
            20.0,
            0.2,
        )

    def test_an_initial_step_outside_the_limits_is_brought_inside(self) -> None:
        above = load_timer(deck(tuning("50 20 2") + "TSTEP\n 100 /\n"))
        below = load_timer(deck(tuning("0.1 20 2") + "TSTEP\n 100 /\n"))
        assert above is not None and below is not None
        assert above.initial_step_size == 20.0
        assert below.initial_step_size == 2.0

    def test_optional_settings_are_taken_only_when_they_depart_from_the_default(self) -> None:
        plain = load_timer(deck(tuning() + "TSTEP\n 10 /\n"))
        tuned = load_timer(
            deck(
                tuning(
                    time_step="1* 1* 1* 1* 2.0 1* 0.2",
                    convergence="1* 1* 1* 1* 1* 1* 5e-6",
                )
                + "TSTEP\n 10 /\n"
            )
        )
        assert plain is not None and tuned is not None
        assert plain.maximum_growth_per_step == 1.3
        assert plain.fast_growth_limit == attrs.fields(Timer).fast_growth_limit.default
        assert plain.maximum_total_relative_mbe is None
        assert tuned.maximum_growth_per_step == 2.0
        assert tuned.fast_growth_limit == 2.0
        assert (tuned.backoff_factor, tuned.aggressive_backoff_factor) == (0.2, 0.2)
        assert tuned.maximum_total_relative_mbe == pytest.approx(5e-6)

    @pytest.mark.parametrize("tuning_items", ["1 5 9", "1 5 0", "1 5 -1"])
    def test_inconsistent_step_sizes_are_rejected(self, tuning_items: str) -> None:
        with pytest.raises(ValidationError, match="inconsistent"):
            load_timer(deck(tuning(tuning_items) + "TSTEP\n 10 /\n"))

    def test_the_tuning_at_the_start_is_the_one_used(self) -> None:
        timer = load_timer(deck(tuning("1 10") + tuning("2 20") + "TSTEP\n 100 /\n"))
        assert timer is not None
        assert (timer.initial_step_size, timer.maximum_step_size) == (2.0, 20.0)

    def test_a_later_tuning_does_not_change_the_timer_and_is_not_warned_about(self) -> None:
        body = tuning("1") + "TSTEP\n 10 /\n" + tuning("2") + "TSTEP\n 5 /\n"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            timer = load_timer(deck(body))
        assert timer is not None
        assert timer.initial_step_size == 1.0

    def test_the_loaded_timer_runs_to_the_end_of_the_deck(self) -> None:
        timer = load_timer(deck(tuning("1 10 0.5") + "TSTEP\n 10 20 /\n"))
        assert timer is not None
        while not timer.done():
            timer.accept_step(timer.propose_step_size(), maximum_cfl_encountered=0.3)
        assert timer.elapsed_time == 30.0

    def test_the_loaded_timer_lands_on_every_report_time_of_the_deck(self) -> None:
        source = deck(tuning("5 5 0.1") + "TSTEP\n 3 7 10 /\n")
        timer = load_timer(source)
        assert timer is not None
        timer.add_time_targets(source)
        landed = []
        while not timer.done():
            timer.accept_step(timer.propose_step_size(), maximum_cfl_encountered=0.3)
            landed.append(timer.elapsed_time)
        assert {3.0, 10.0, 20.0} <= set(landed)


class TestLoadTimerSchedule:
    """Each later `TUNING` that sets something becomes a scheduled change of the timer."""

    BODY = (
        tuning("1")
        + "TSTEP\n 10 /\n"
        + tuning("2 7")
        + "TSTEP\n 5 /\n"
        + tuning()
        + "TSTEP\n 5 /\n"
    )

    def test_each_later_tuning_that_sets_something_is_one_item_at_its_time(self) -> None:
        items = load_timer_schedule(deck(self.BODY))
        assert [item.name for item in items] == ["tuning at 10"]
        assert items[0].event.at == 10.0
        assert isinstance(items[0].action, RetuneTimer)
        assert dict(items[0].action.settings) == {
            "initial_step_size": 2.0,
            "maximum_step_size": 7.0,
        }

    def test_the_tuning_at_the_start_is_not_scheduled(self) -> None:
        assert load_timer_schedule(deck(tuning("1") + "TSTEP\n 10 /\n")) == ()

    def test_a_deck_without_tuning_schedules_nothing(self) -> None:
        assert load_timer_schedule(deck("TSTEP\n 10 /\n")) == ()

    def test_a_later_tuning_that_sets_nothing_schedules_nothing(self) -> None:
        body = "TSTEP\n 10 /\n" + tuning() + "TSTEP\n 5 /\n"
        assert load_timer_schedule(deck(body)) == ()

    def test_every_later_tuning_is_scheduled_in_order(self) -> None:
        body = (
            tuning("1")
            + "TSTEP\n 10 /\n"
            + tuning("2 7")
            + "TSTEP\n 5 /\n"
            + tuning("3 9")
            + "TSTEP\n 5 /\n"
        )
        items = load_timer_schedule(deck(body))
        assert [item.event.at for item in items] == [10.0, 15.0]
        assert [dict(item.action.settings)["maximum_step_size"] for item in items] == [7.0, 9.0]

    def test_a_scheduled_change_reaches_a_timer_loaded_from_the_same_deck(self) -> None:
        source = deck(self.BODY)
        timer = load_timer(source)
        items = load_timer_schedule(source)
        context = ScheduleContext(time=10.0, previous_time=0.0, extra={TIMER_CONTEXT_KEY: timer})
        assert items[0].event(object(), context)
        items[0].action(object(), context)
        assert timer is not None
        assert timer.maximum_step_size == 7.0

    def test_the_change_does_not_fire_before_its_time(self) -> None:
        (item,) = load_timer_schedule(deck(self.BODY))
        before = ScheduleContext(time=9.0, previous_time=0.0)
        assert not item.event(object(), before)

    def test_the_timer_is_made_to_land_on_the_change(self) -> None:
        source = deck(self.BODY)
        timer = load_timer(source)
        assert timer is not None
        timer.add_time_targets(Schedule(items=load_timer_schedule(source)))
        assert 10.0 in timer.time_targets.times
