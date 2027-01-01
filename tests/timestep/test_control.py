"""Tests for `bores.timestep.control`."""

import datetime
import itertools
import logging
import typing

import pytest

from bores.constants import c
from bores.errors import TimingError, ValidationError
from bores.timestep import control
from bores.timestep.control import (
    RETUNABLE_SETTINGS,
    StepMetrics,
    Time,
    Timer,
    TimerState,
    check_same_source,
    compute_newton_growth,
    compute_utilization,
)
from bores.timestep.targets import PeriodicTarget, TimeTargets
from bores.types import Number, UnitSystem


def make_timer(**overrides: typing.Any) -> Timer:
    """A FIELD timer taking 1 to 10 days a step for 100 days, unless told otherwise."""
    settings: dict[str, typing.Any] = {
        "initial_step_size": 1.0,
        "maximum_step_size": 10.0,
        "minimum_step_size": 0.1,
        "simulation_time": 100.0,
    }
    settings.update(overrides)
    return Timer(**settings)


def fail_recently(timer: Timer) -> None:
    """Makes a timer remember a rejection that just happened, so fast growth is off."""
    timer.has_failed = True
    timer.steps_since_last_failure = 0


def accept_steps(timer: Timer, sizes: typing.Iterable[Number], **diagnostics: typing.Any) -> None:
    for size in sizes:
        timer.accept_step(size, **diagnostics)


class TestTime:
    """`Time` totals components in a unit system's own time unit."""

    @pytest.mark.parametrize(
        ("components", "expected"),
        [
            ({"days": 5}, 5.0),
            ({"hours": 36}, 1.5),
            ({"weeks": 2}, 14.0),
            ({"minutes": 1440}, 1.0),
            ({"seconds": 86400}, 1.0),
            ({"milliseconds": 86_400_000}, 1.0),
            ({"days": 1, "hours": 12}, 1.5),
        ],
    )
    def test_field_time_is_in_days(self, components: dict[str, Number], expected: Number) -> None:
        assert Time(**components) == pytest.approx(expected)

    def test_a_year_is_the_constant_number_of_days(self) -> None:
        assert Time(years=1) == pytest.approx(c.DAYS_PER_YEAR)

    def test_a_month_is_a_twelfth_of_a_year(self) -> None:
        assert Time(months=12) == pytest.approx(Time(years=1))

    @pytest.mark.parametrize(
        ("unit_system", "expected"),
        [(UnitSystem.METRIC, 1.0), (UnitSystem.LAB, 24.0), (UnitSystem.SI, 86400.0)],
    )
    def test_each_unit_system_uses_its_own_native_unit(
        self, unit_system: UnitSystem, expected: Number
    ) -> None:
        assert Time(days=1, unit_system=unit_system) == pytest.approx(expected)

    def test_no_unit_system_gives_seconds(self) -> None:
        assert Time(days=1, minutes=1, unit_system=None) == pytest.approx(86400.0 + 60.0)

    def test_nothing_gives_zero(self) -> None:
        assert Time() == 0.0


class TestHelpers:
    """The small functions the timer is built from."""

    @pytest.mark.parametrize(
        ("actual", "limit", "expected"),
        [
            (5.0, 10.0, 0.5),
            (None, 10.0, None),
            (5.0, None, None),
            (5.0, 0.0, None),
            (5.0, -1.0, None),
        ],
    )
    def test_utilization_is_actual_over_limit_when_both_exist(
        self, actual: Number | None, limit: Number | None, expected: Number | None
    ) -> None:
        assert compute_utilization(actual, limit) == expected

    def test_the_same_object_is_the_same_source(self) -> None:
        marker = object()
        assert check_same_source(marker, marker)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("old", "new", "same"),
        [
            (5.0, 5.0, True),
            (5.0, 6.0, False),
            (5, 5.0, False),
            ("a", "a", True),
            ([1.0, 2.0], [1.0, 2.0], True),
            ([1.0, 2.0], (1.0, 2.0), True),
            ([1.0, 2.0], [1.0], False),
            ([1.0, [2.0]], [1.0, [2.0]], True),
            (datetime.datetime(2020, 1, 1), datetime.datetime(2020, 1, 1), True),
            (TimeTargets(times=[1.0]), TimeTargets(times=[1.0]), True),
            (PeriodicTarget(every=1.0), PeriodicTarget(every=2.0), False),
        ],
    )
    def test_equal_plain_values_and_nested_collections_of_them_are_the_same_source(
        self, old: typing.Any, new: typing.Any, same: bool
    ) -> None:
        assert check_same_source(old, new) is same

    def test_two_distinct_objects_are_not_the_same_source_even_if_equal(self) -> None:
        class Equal:
            def __eq__(self, other: object) -> bool:
                return True

        assert not check_same_source(Equal(), Equal())  # type: ignore[arg-type]


class TestValidation:
    """A timer refuses settings that cannot work together."""

    def test_the_defaults_are_valid(self) -> None:
        timer = make_timer()
        assert timer.next_step_size == timer.initial_step_size == timer.step_size == 1.0
        assert timer.step == 0
        assert timer.elapsed_time == 0.0

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"simulation_time": 0.0}, "simulation_time"),
            ({"simulation_time": -1.0}, "simulation_time"),
            ({"minimum_step_size": 0.0}, "step sizes"),
            ({"minimum_step_size": 2.0}, "step sizes"),
            ({"initial_step_size": 20.0}, "step sizes"),
            ({"backoff_factor": 0.0}, "backoff_factor"),
            ({"backoff_factor": 1.0}, "backoff_factor"),
            ({"aggressive_backoff_factor": 0.6}, "aggressive_backoff_factor"),
            ({"aggressive_backoff_factor": 0.0}, "aggressive_backoff_factor"),
            ({"step_size_smoothing": 0.0}, "step_size_smoothing"),
            ({"step_size_smoothing": 1.5}, "step_size_smoothing"),
            ({"maximum_growth_per_step": 1.0}, "maximum_growth_per_step"),
            ({"ramp_up_factor": 1.0}, "ramp_up_factor"),
            ({"maximum_cfl": 0.0}, "maximum_cfl"),
            ({"cfl_safety_margin": 0.0}, "cfl_safety_margin"),
            ({"cfl_safety_margin": 1.1}, "cfl_safety_margin"),
            ({"target_utilization": 0.0}, "target_utilization"),
            ({"target_utilization": 0.9}, "target_utilization"),
            ({"target_stretch": -0.1}, "target_stretch"),
            ({"maximum_rejections": 0}, "maximum_rejections"),
            ({"growth_cooldown_steps": -1}, "growth_cooldown_steps"),
            ({"newton_iteration_target": 0}, "newton_iteration_target"),
            ({"newton_growth_damping": -0.1}, "newton_growth_damping"),
            ({"fast_growth_limit": 1.0}, "fast_growth_limit"),
            ({"post_failure_growth_limit": 0.9}, "post_failure_growth_limit"),
            ({"fast_growth_stretch": -0.1}, "fast_growth_stretch"),
            ({"fast_growth_recovery_steps": -1}, "fast_growth_recovery_steps"),
            ({"metrics_history_size": 0}, "metrics_history_size"),
            ({"failure_memory_window": 0}, "failure_memory_window"),
        ],
    )
    def test_an_unusable_setting_is_rejected(
        self, overrides: dict[str, Number], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            make_timer(**overrides)

    @pytest.mark.parametrize(
        ("setting", "constant"),
        [
            ("maximum_cfl", "MAXIMUM_CFL"),
            ("cfl_safety_margin", "CFL_SAFETY_MARGIN"),
            ("backoff_factor", "BACKOFF_FACTOR"),
            ("aggressive_backoff_factor", "AGGRESSIVE_BACKOFF_FACTOR"),
            ("maximum_rejections", "MAXIMUM_REJECTIONS"),
            ("growth_cooldown_steps", "GROWTH_COOLDOWN_STEPS"),
            ("maximum_growth_per_step", "MAXIMUM_GROWTH_PER_STEP"),
            ("step_size_smoothing", "STEP_SIZE_SMOOTHING"),
            ("target_utilization", "TARGET_UTILIZATION"),
            ("target_stretch", "TARGET_STRETCH"),
            ("metrics_history_size", "METRICS_HISTORY_SIZE"),
            ("failure_memory_window", "FAILURE_MEMORY_WINDOW"),
            ("newton_iteration_target", "NEWTON_ITERATION_TARGET"),
            ("newton_growth_damping", "NEWTON_GROWTH_DAMPING"),
            ("fast_growth_limit", "FAST_GROWTH_LIMIT"),
            ("fast_growth_stretch", "FAST_GROWTH_STRETCH"),
            ("fast_growth_recovery_steps", "FAST_GROWTH_RECOVERY_STEPS"),
        ],
    )
    def test_a_setting_defaults_to_its_module_constant(self, setting: str, constant: str) -> None:
        assert getattr(make_timer(), setting) == getattr(control, constant)

    def test_the_constants_hold_the_documented_values(self) -> None:
        timer = make_timer()
        assert (timer.maximum_cfl, timer.maximum_rejections, timer.maximum_growth_per_step) == (
            0.9,
            10,
            1.3,
        )
        assert (timer.step_size_smoothing, timer.target_stretch) == (0.5, 0.1)

    def test_equal_step_sizes_make_the_step_constant(self) -> None:
        assert make_timer(
            initial_step_size=2.0, maximum_step_size=2.0, minimum_step_size=2.0
        ).use_constant_step_size
        assert not make_timer().use_constant_step_size


class TestClock:
    """Where the clock stands and how much of the run is left."""

    def test_next_step_counts_from_one(self) -> None:
        timer = make_timer()
        assert timer.next_step == 1
        timer.accept_step(1.0)
        assert timer.next_step == 2

    def test_time_tolerance_scales_with_the_length_of_the_run(self) -> None:
        assert make_timer(simulation_time=1000.0).time_tolerance == pytest.approx(1e-6)
        assert make_timer(simulation_time=0.5).time_tolerance == pytest.approx(1e-9)

    def test_time_remaining_shrinks_as_steps_are_accepted(self) -> None:
        timer = make_timer()
        timer.accept_step(1.0)
        assert timer.time_remaining == pytest.approx(99.0)

    def test_the_run_is_done_at_the_simulation_time(self) -> None:
        timer = make_timer(simulation_time=3.0, maximum_step_size=3.0)
        assert not timer.done()
        timer.accept_step(3.0)
        assert timer.done()
        assert timer.is_last_step
        assert timer.time_remaining == 0.0

    def test_a_time_a_hair_short_of_the_end_counts_as_the_end(self) -> None:
        timer = make_timer(simulation_time=100.0, maximum_step_size=100.0)
        timer.accept_step(100.0 - 1e-12)
        assert timer.done()

    def test_the_run_is_done_at_the_step_limit(self) -> None:
        timer = make_timer(maximum_steps=2)
        timer.accept_step(1.0)
        assert not timer.done()
        timer.accept_step(1.0)
        assert timer.done()

    def test_a_step_longer_than_the_time_left_is_a_bug_in_the_caller(self) -> None:
        timer = make_timer(simulation_time=5.0)
        with pytest.raises(TimingError, match="exceeds remaining time"):
            timer.accept_step(6.0)

    def test_accepting_a_step_advances_the_clock_and_the_counters(self) -> None:
        timer = make_timer()
        timer.accept_step(2.0, maximum_cfl_encountered=0.5, newton_iterations=4)
        assert (timer.elapsed_time, timer.step, timer.step_size) == (2.0, 1, 2.0)
        assert timer.last_successful_step_size == 2.0
        assert not timer.last_step_failed
        assert timer.recent_metrics[-1] == StepMetrics(
            step=1, step_size=2.0, cfl=0.5, newton_iterations=4, success=True
        )

    def test_the_recent_metrics_keep_only_the_last_few_steps(self) -> None:
        timer = make_timer(metrics_history_size=3)
        accept_steps(timer, [1.0] * 5)
        assert [metrics.step for metrics in timer.recent_metrics] == [3, 4, 5]

    def test_next_target_time_is_the_nearest_target_or_the_end(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[7.0, 30.0]))
        assert timer.next_target_time == 7.0
        timer.elapsed_time = 7.0
        assert timer.next_target_time == 30.0
        timer.elapsed_time = 30.0
        assert timer.next_target_time == 100.0

    def test_a_target_beyond_the_end_is_ignored(self) -> None:
        assert make_timer(time_targets=TimeTargets(times=[500.0])).next_target_time == 100.0

    def test_a_constant_step_that_is_enforced_ignores_the_targets(self) -> None:
        timer = make_timer(
            initial_step_size=2.0,
            maximum_step_size=2.0,
            minimum_step_size=2.0,
            enforce_constant_step_size=True,
            time_targets=TimeTargets(times=[7.0]),
        )
        assert timer.next_target_time == 100.0


class TestProposeStepSize:
    """The proposal is the sustainable size, shortened to land exactly on the next target."""

    def test_is_the_sustainable_size_with_nothing_to_land_on(self) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        assert timer.propose_step_size() == 4.0

    def test_proposing_changes_nothing(self) -> None:
        timer = make_timer()
        timer.propose_step_size()
        assert (timer.elapsed_time, timer.step, timer.next_step_size) == (0.0, 0, 1.0)

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            (0.4, 0.4),  # closer than a step
            (1.05, 1.05),  # just out of reach, within the 10% stretch
            (1.5, 0.75),  # between one and two steps away: split it in two
            (1.9, 0.95),
            (2.0, 1.0),  # two steps away: take a whole step
            (5.0, 1.0),
        ],
    )
    def test_lands_on_a_target(self, target: Number, expected: Number) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[target]))
        assert timer.propose_step_size() == pytest.approx(expected)

    def test_the_stretch_is_configurable(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[1.3]), target_stretch=0.5)
        assert timer.propose_step_size() == pytest.approx(1.3)
        assert make_timer(
            time_targets=TimeTargets(times=[1.3]), target_stretch=0.0
        ).propose_step_size() == pytest.approx(0.65)

    def test_a_stretched_step_never_passes_the_maximum(self) -> None:
        timer = make_timer(
            initial_step_size=10.0,
            time_targets=TimeTargets(times=[10.9]),
            target_stretch=0.2,
        )
        assert timer.propose_step_size() == pytest.approx(10.9 / 2)

    def test_a_distance_longer_than_the_maximum_is_split_evenly(self) -> None:
        timer = make_timer(
            initial_step_size=10.0, simulation_time=25.0, time_targets=TimeTargets(times=[25.0])
        )
        timer.next_step_size = 25.0
        assert timer.propose_step_size() == pytest.approx(25.0 / 3)

    def test_the_last_step_lands_on_the_end_of_the_run(self) -> None:
        timer = make_timer(simulation_time=10.0)
        timer.elapsed_time = 9.6
        assert timer.propose_step_size() == pytest.approx(0.4)

    def test_a_step_that_lands_on_a_target_may_be_below_the_minimum(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[0.01]))
        assert timer.propose_step_size() == pytest.approx(0.01)

    def test_a_recurring_target_is_landed_on(self) -> None:
        timer = make_timer(time_targets=TimeTargets(periodic=[PeriodicTarget(every=0.5)]))
        assert timer.propose_step_size() == pytest.approx(0.5)


class TestConstantStep:
    """A timer whose three step sizes are equal never changes its step."""

    @pytest.fixture
    def constant(self) -> Timer:
        return make_timer(initial_step_size=2.0, maximum_step_size=2.0, minimum_step_size=2.0)

    def test_proposes_the_constant_step(self, constant: Timer) -> None:
        assert constant.propose_step_size() == 2.0

    def test_stays_constant_whatever_the_solver_reports(self, constant: Timer) -> None:
        assert constant.accept_step(2.0, maximum_cfl_encountered=0.01, newton_iterations=30) == 2.0

    def test_is_shortened_to_land_on_a_target_and_says_so_once(
        self, constant: Timer, caplog: pytest.LogCaptureFixture
    ) -> None:
        constant.time_targets = TimeTargets(times=[0.5, 100.0])
        with caplog.at_level(logging.WARNING, logger="bores.timestep.control"):
            assert constant.propose_step_size() == pytest.approx(0.5)
            constant.propose_step_size()
        warnings = [record for record in caplog.records if "constant step size" in record.message]
        assert len(warnings) == 1

    def test_keeps_every_step_constant_when_enforced(self, constant: Timer) -> None:
        constant.enforce_constant_step_size = True
        constant.time_targets = TimeTargets(times=[0.5])
        assert constant.propose_step_size() == 2.0

    def test_the_final_step_still_ends_exactly_at_the_end(self) -> None:
        timer = make_timer(
            initial_step_size=3.0,
            maximum_step_size=3.0,
            minimum_step_size=3.0,
            simulation_time=10.0,
            enforce_constant_step_size=True,
        )
        sizes = []
        while not timer.done():
            sizes.append(timer.propose_step_size())
            timer.accept_step(sizes[-1])
        # The last 4 days are split in two rather than leaving a 1 day sliver
        assert sizes == pytest.approx([3.0, 3.0, 2.0, 2.0])
        assert timer.elapsed_time == 10.0

    def test_a_rejection_is_an_error_since_it_cannot_be_reduced(self, constant: Timer) -> None:
        with pytest.raises(TimingError, match="constant"):
            constant.reject_step(2.0)


class TestAcceptStep:
    """After a good step the timer works out how large a step the solver can sustain next."""

    def test_without_diagnostics_the_size_holds(self) -> None:
        timer = make_timer()
        timer.next_step_size = 3.0
        assert timer.accept_step(3.0) == 3.0

    def test_a_comfortable_cfl_lets_the_size_grow_by_the_smoothed_growth_cap(self) -> None:
        # ratio = 0.9 * 0.95 / 0.1 is far above the cap, so growth is 1.3 and half of it is taken
        timer = make_timer()
        assert timer.accept_step(1.0, maximum_cfl_encountered=0.1) == pytest.approx(1.15)

    def test_smoothing_of_one_takes_the_whole_allowed_growth(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        assert timer.accept_step(1.0, maximum_cfl_encountered=0.1) == pytest.approx(1.3)

    def test_the_ramp_up_factor_replaces_the_growth_cap_while_comfortable(self) -> None:
        timer = make_timer(step_size_smoothing=1.0, ramp_up_factor=2.0)
        assert timer.accept_step(1.0, maximum_cfl_encountered=0.1) == pytest.approx(2.0)

    def test_growth_is_slower_right_after_a_failure(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        timer.steps_since_last_failure = 0
        assert timer.accept_step(1.0, maximum_cfl_encountered=0.1) == pytest.approx(1.1)

    def test_a_cfl_near_the_target_holds_the_size(self) -> None:
        # ratio 0.855 / 0.9 = 0.95: inside the 90% to 100% band, so no jitter
        assert make_timer().accept_step(1.0, maximum_cfl_encountered=0.9) == 1.0

    def test_a_cfl_well_over_the_target_cuts_the_size_at_once(self) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        assert timer.accept_step(4.0, maximum_cfl_encountered=1.8) == pytest.approx(
            4.0 * 0.9 * 0.95 / 1.8
        )

    def test_a_cfl_threshold_replaces_the_maximum_cfl(self) -> None:
        default = make_timer(step_size_smoothing=1.0)
        default.next_step_size = 4.0
        default.accept_step(4.0, maximum_cfl_encountered=0.5)
        assert default.next_step_size > 4.0

        strict = make_timer(step_size_smoothing=1.0)
        strict.next_step_size = 4.0
        strict.accept_step(4.0, maximum_cfl_encountered=0.5, cfl_threshold=0.5)
        assert strict.next_step_size == 4.0

    @pytest.mark.parametrize("signal", ["saturation", "pressure"])
    def test_saturation_and_pressure_change_steer_the_size_toward_the_target_utilization(
        self, signal: str
    ) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        # Used 40% of the limit and aims for 80%, so the step could double
        timer.accept_step(
            4.0, **{f"maximum_{signal}_change": 0.2, f"maximum_allowed_{signal}_change": 0.5}
        )
        assert timer.next_step_size == pytest.approx(4.0 + 0.5 * (4.0 * 1.3 - 4.0))

    def test_a_change_beyond_its_limit_cuts_the_size(self) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        timer.accept_step(
            4.0, maximum_saturation_change=0.4, maximum_allowed_saturation_change=0.2
        )
        assert timer.next_step_size == pytest.approx(4.0 * 0.8 / 2.0)

    def test_the_smallest_of_several_signals_wins(self) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        timer.accept_step(
            4.0,
            maximum_cfl_encountered=0.1,
            maximum_saturation_change=0.4,
            maximum_allowed_saturation_change=0.2,
        )
        assert timer.next_step_size == pytest.approx(4.0 * 0.8 / 2.0)

    def test_material_balance_only_steers_the_size_when_asked_to(self) -> None:
        loose = make_timer(maximum_total_relative_mbe=0.01)
        loose.next_step_size = 4.0
        loose.accept_step(4.0, total_relative_mbe=0.02)
        assert loose.next_step_size == 4.0

        steering = make_timer(maximum_total_relative_mbe=0.01, use_mbe_for_step_size=True)
        steering.next_step_size = 4.0
        steering.accept_step(4.0, total_relative_mbe=0.02)
        assert steering.next_step_size == pytest.approx(4.0 * 0.8 / 2.0)

    @pytest.mark.parametrize(
        ("iterations", "expected"), [(20, 2.0), (40, 2.0), (12, 4.0 * 10 / 12)]
    )
    def test_many_newton_iterations_cut_the_size(self, iterations: int, expected: Number) -> None:
        timer = make_timer()
        fail_recently(timer)
        timer.next_step_size = 4.0
        timer.accept_step(4.0, newton_iterations=iterations)
        assert timer.next_step_size == pytest.approx(expected)

    def test_few_newton_iterations_let_the_size_grow_after_clean_steps(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        fail_recently(timer)
        timer.next_step_size = 4.0
        timer.steps_since_last_failure = 8
        timer.accept_step(4.0, newton_iterations=3)
        assert timer.next_step_size == pytest.approx(4.0 * 1.2)

    def test_few_newton_iterations_do_not_grow_the_size_just_after_a_failure(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        fail_recently(timer)
        timer.next_step_size = 4.0
        timer.accept_step(4.0, newton_iterations=3)
        assert timer.next_step_size == 4.0

    def test_a_step_shortened_to_land_on_a_target_does_not_shrink_the_size(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        timer.next_step_size = 4.0
        # A half-day step whose CFL says a 4 day step would sit right at the target
        timer.accept_step(0.5, maximum_cfl_encountered=0.9 * 0.95 * 0.5 / 4.0)
        assert timer.next_step_size == pytest.approx(4.0)

    def test_the_size_stays_within_the_limits(self) -> None:
        timer = make_timer(step_size_smoothing=1.0, maximum_growth_per_step=100.0)
        timer.next_step_size = 5.0
        timer.accept_step(5.0, maximum_cfl_encountered=0.001)
        assert timer.next_step_size == 10.0
        timer.next_step_size = 0.2
        timer.accept_step(0.2, maximum_cfl_encountered=100.0)
        assert timer.next_step_size == 0.1

    def test_a_remembered_failure_limits_growth_and_loosens_with_each_good_step(self) -> None:
        timer = make_timer(step_size_smoothing=1.0, maximum_growth_per_step=2.0)
        timer.next_step_size = 2.0
        timer.failure_ceiling = 3.0
        timer.steps_since_last_failure = 10
        timer.accept_step(2.0, maximum_cfl_encountered=0.01)
        assert timer.next_step_size == pytest.approx(0.95 * 3.0)
        assert timer.failure_ceiling == pytest.approx(3.0 * 1.15)

    def test_a_failure_ceiling_at_the_maximum_is_dropped(self) -> None:
        timer = make_timer()
        timer.failure_ceiling = 10.0
        timer.accept_step(1.0)
        assert timer.failure_ceiling is None

    def test_a_good_step_clears_the_rejection_state(self) -> None:
        timer = make_timer()
        timer.reject_step(1.0)
        assert timer.rejection_count == 1
        assert timer.last_step_failed
        timer.accept_step(0.5)
        assert timer.rejection_count == 0
        assert not timer.last_step_failed

    def test_a_time_just_short_of_a_target_snaps_onto_it(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[10.0]))
        timer.elapsed_time = 9.0
        timer.accept_step(1.0 - 1e-12)
        assert timer.elapsed_time == 10.0

    def test_the_end_of_the_run_is_landed_on_exactly(self) -> None:
        timer = make_timer(simulation_time=1.0, maximum_step_size=1.0)
        timer.accept_step(1.0 - 1e-12)
        assert timer.elapsed_time == 1.0


class TestNewtonGrowth:
    """The growth factor a Newton iteration count asks for."""

    @pytest.mark.parametrize(
        ("iterations", "expected"),
        [(1, 3.0), (3, 3.0), (5, 1.0 + 3.2 * 3 / 8), (8, 1.0), (12, 2 / 3), (16, 0.5)],
    )
    def test_follows_the_count_against_the_target(self, iterations: int, expected: Number) -> None:
        growth = compute_newton_growth(iterations, target=8, damping=3.2, limit=3.0)
        assert growth == pytest.approx(expected)

    def test_never_exceeds_the_limit(self) -> None:
        assert compute_newton_growth(1, target=8, damping=3.2, limit=2.0) == 2.0


class TestFastGrowth:
    """While nothing has been rejected lately, the size follows the Newton iteration count."""

    def run_steps(
        self,
        timer: Timer,
        *,
        iterations: int,
        count: int,
        sizes: list[Number] | None = None,
    ) -> list[Number]:
        taken: list[Number] = sizes if sizes is not None else []
        for _ in range(count):
            size = timer.propose_step_size()
            taken.append(size)
            timer.accept_step(size, newton_iterations=iterations)
        return taken

    def test_a_short_start_reaches_the_maximum_in_a_few_steps(self) -> None:
        timer = make_timer(
            initial_step_size=4.0,
            maximum_step_size=60.0,
            simulation_time=1000.0,
            time_targets=TimeTargets(periodic=[PeriodicTarget(every=10.0)]),
        )
        taken = self.run_steps(timer, iterations=3, count=3)
        assert taken == pytest.approx([4.0, 6.0, 10.0])

    def test_growth_follows_the_iteration_count_without_smoothing(self) -> None:
        timer = make_timer(initial_step_size=1.0, maximum_step_size=100.0)
        timer.accept_step(1.0, newton_iterations=3)
        assert timer.next_step_size == pytest.approx(3.0)
        timer.accept_step(3.0, newton_iterations=8)
        assert timer.next_step_size == pytest.approx(3.0)
        timer.accept_step(3.0, newton_iterations=12)
        assert timer.next_step_size == pytest.approx(2.0)

    def test_the_ramp_up_factor_replaces_the_fast_growth_limit(self) -> None:
        timer = make_timer(maximum_step_size=100.0, ramp_up_factor=2.0)
        timer.accept_step(1.0, newton_iterations=2)
        assert timer.next_step_size == pytest.approx(2.0)

    def test_it_is_on_until_a_step_is_rejected(self) -> None:
        timer = make_timer()
        assert timer.growth_is_fast
        timer.reject_step(1.0)
        assert not timer.growth_is_fast

    def test_it_is_allowed_again_after_enough_good_steps(self) -> None:
        timer = make_timer(fast_growth_recovery_steps=4)
        timer.reject_step(1.0)
        for _ in range(3):
            timer.accept_step(0.5, newton_iterations=3)
            assert not timer.growth_is_fast
        timer.accept_step(0.5, newton_iterations=3)
        assert timer.growth_is_fast

    def test_after_a_rejection_the_next_good_steps_grow_as_before_fast_growth(self) -> None:
        timer = make_timer(maximum_step_size=100.0, simulation_time=1000.0)
        timer.next_step_size = 5.0
        timer.reject_step(5.0, newton_iterations=12)
        sizes = [timer.next_step_size]
        for _ in range(9):
            timer.accept_step(sizes[-1], newton_iterations=3)
            sizes.append(timer.next_step_size)
        # Each good step grows by far less than the 3x the iteration count asks for
        assert all(later / earlier <= 1.3 + 1e-9 for earlier, later in itertools.pairwise(sizes))
        before = sizes[-1]
        timer.accept_step(before, newton_iterations=3)
        assert timer.growth_is_fast
        assert timer.next_step_size > before * 1.5

    def test_a_pressure_change_near_its_limit_holds_the_size_however_few_the_iterations(
        self,
    ) -> None:
        timer = make_timer(maximum_step_size=100.0)
        timer.next_step_size = 4.0
        timer.accept_step(
            4.0,
            newton_iterations=2,
            maximum_pressure_change=0.8,
            maximum_allowed_pressure_change=1.0,
        )
        assert timer.next_step_size == pytest.approx(4.0)

    def test_a_step_shortened_to_land_does_not_shrink_the_size_when_it_was_easy(self) -> None:
        timer = make_timer(maximum_step_size=100.0)
        timer.next_step_size = 8.0
        timer.accept_step(2.0, newton_iterations=8)
        assert timer.next_step_size == pytest.approx(8.0)

    def test_a_shortened_step_still_shrinks_the_size_when_it_was_hard(self) -> None:
        timer = make_timer(maximum_step_size=100.0)
        timer.next_step_size = 8.0
        timer.accept_step(2.0, newton_iterations=16)
        assert timer.next_step_size == pytest.approx(1.0)

    def test_the_size_stays_within_the_limits(self) -> None:
        timer = make_timer()
        timer.accept_step(5.0, newton_iterations=1)
        assert timer.next_step_size == 10.0
        timer.accept_step(0.2, newton_iterations=40)
        assert timer.next_step_size == 0.1

    def test_no_newton_count_means_the_ordinary_growth(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        assert timer.accept_step(1.0, maximum_cfl_encountered=0.1) == pytest.approx(1.3)
        assert timer.accept_step(1.0) == pytest.approx(1.3)

    def test_a_constant_step_is_left_alone(self) -> None:
        timer = make_timer(initial_step_size=2.0, maximum_step_size=2.0, minimum_step_size=2.0)
        assert timer.accept_step(2.0, newton_iterations=1) == 2.0

    @pytest.mark.parametrize(("failed", "expected"), [(False, 12.0), (True, 6.0)])
    def test_the_landing_stretch_is_wider_before_a_failure(
        self, failed: bool, expected: Number
    ) -> None:
        timer = make_timer(
            initial_step_size=10.0,
            maximum_step_size=20.0,
            time_targets=TimeTargets(times=[12.0]),
        )
        if failed:
            fail_recently(timer)
        assert timer.propose_step_size() == pytest.approx(expected)

    def test_the_wider_stretch_is_not_used_while_a_failure_is_held(self) -> None:
        timer = make_timer(
            initial_step_size=10.0,
            maximum_step_size=20.0,
            time_targets=TimeTargets(times=[12.0]),
        )
        assert timer.propose_step_size() == pytest.approx(12.0)
        timer.failure_ceiling = 15.0
        assert timer.propose_step_size() == pytest.approx(6.0)

    def test_a_stretch_set_wider_than_the_fast_one_is_kept(self) -> None:
        timer = make_timer(
            initial_step_size=10.0,
            maximum_step_size=20.0,
            target_stretch=0.5,
            time_targets=TimeTargets(times=[14.0]),
        )
        fail_recently(timer)
        assert timer.propose_step_size() == pytest.approx(14.0)


class TestFullFirstInterval:
    """The first step may try to reach the first time target in one go."""

    def test_the_first_step_is_the_whole_interval_when_asked(self) -> None:
        timer = make_timer(
            full_first_interval=True,
            initial_step_size=1.0,
            time_targets=TimeTargets(times=[8.0]),
        )
        assert timer.propose_step_size() == pytest.approx(8.0)

    def test_it_is_off_by_default(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[8.0]))
        assert timer.propose_step_size() == pytest.approx(1.0)

    def test_it_respects_the_maximum(self) -> None:
        timer = make_timer(full_first_interval=True, time_targets=TimeTargets(times=[50.0]))
        assert timer.propose_step_size() == pytest.approx(10.0)

    def test_only_the_first_step_is_affected(self) -> None:
        timer = make_timer(
            full_first_interval=True,
            time_targets=TimeTargets(periodic=[PeriodicTarget(every=8.0)]),
        )
        timer.accept_step(timer.propose_step_size(), newton_iterations=8)
        assert timer.propose_step_size() == pytest.approx(8.0)
        assert timer.next_step_size == pytest.approx(8.0)

    def test_a_rejection_cuts_it_like_any_step(self) -> None:
        timer = make_timer(full_first_interval=True, time_targets=TimeTargets(times=[8.0]))
        first = timer.propose_step_size()
        timer.reject_step(first, newton_iterations=14)
        # Cut to 0.7 of the 8 that failed, 5.6, and the 8 still ahead is then split in two
        assert timer.next_step_size == pytest.approx(first * 0.7)
        assert timer.propose_step_size() == pytest.approx(4.0)


class TestBackoffFactor:
    """Each failure signal gives a factor, and the smallest wins."""

    @pytest.fixture
    def timer(self) -> Timer:
        return make_timer(
            maximum_absolute_oil_mbe=100.0,
            maximum_total_relative_mbe=0.01,
        )

    def test_without_diagnostics_it_is_the_default_backoff(self, timer: Timer) -> None:
        assert timer.compute_backoff_factor() == 0.5

    def test_without_diagnostics_an_aggressive_backoff_is_the_aggressive_default(
        self, timer: Timer
    ) -> None:
        assert timer.compute_backoff_factor(aggressive=True) == 0.25

    @pytest.mark.parametrize(
        ("cfl", "expected"),
        [
            (0.5, 0.5),  # within the limit: not a failure signal, so the default
            (2.0, 0.30),  # over twice the 0.9 limit
            (1.6, 0.50),  # over 1.5 times
            (1.08, 0.75),  # 0.9 * 0.9 / 1.08
            (0.99, 0.82),  # 0.9 * 0.9 / 0.99 is 0.818, above the 0.6 floor
        ],
    )
    def test_cfl(self, timer: Timer, cfl: Number, expected: Number) -> None:
        assert timer.compute_backoff_factor(maximum_cfl_encountered=cfl) == pytest.approx(
            expected, abs=0.01
        )

    def test_a_cfl_threshold_replaces_the_maximum(self, timer: Timer) -> None:
        assert timer.compute_backoff_factor(
            maximum_cfl_encountered=0.5, cfl_threshold=0.1
        ) == pytest.approx(0.30)

    @pytest.mark.parametrize("signal", ["saturation", "pressure"])
    @pytest.mark.parametrize(
        ("used", "expected"),
        [(0.5, 0.5), (1.5, 1.0 / 1.5), (1.9, 1.0 / 1.9), (2.0, 0.5), (2.5, 0.40), (3.5, 0.25)],
    )
    def test_saturation_and_pressure_change(
        self, timer: Timer, signal: str, used: Number, expected: Number
    ) -> None:
        factor = timer.compute_backoff_factor(**{
            f"maximum_{signal}_change": used,
            f"maximum_allowed_{signal}_change": 1.0,
        })
        assert factor == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("iterations", "expected"),
        [(10, 0.5), (11, 0.70), (16, 0.50), (21, 0.30)],
    )
    def test_newton_iterations(self, timer: Timer, iterations: int, expected: Number) -> None:
        assert timer.compute_backoff_factor(newton_iterations=iterations) == expected

    @pytest.mark.parametrize(
        ("mbe", "expected"),
        [(50.0, 0.5), (120.0, 0.75), (200.0, 0.60), (350.0, 0.40)],
    )
    def test_material_balance_error(self, timer: Timer, mbe: Number, expected: Number) -> None:
        assert timer.compute_backoff_factor(absolute_oil_mbe=mbe) == pytest.approx(
            expected, abs=0.01
        )

    def test_material_balance_without_a_limit_is_not_a_signal(self, timer: Timer) -> None:
        assert timer.compute_backoff_factor(absolute_water_mbe=1e9) == 0.5

    def test_the_most_conservative_signal_wins(self, timer: Timer) -> None:
        assert timer.compute_backoff_factor(
            maximum_cfl_encountered=1.6, newton_iterations=11, absolute_oil_mbe=350.0
        ) == pytest.approx(0.40)

    def test_aggressive_caps_the_factor(self, timer: Timer) -> None:
        assert timer.compute_backoff_factor(newton_iterations=11, aggressive=True) == 0.25
        assert timer.compute_backoff_factor(maximum_cfl_encountered=2.0, aggressive=True) == 0.25


class TestRejectStep:
    """A rejected step shrinks the next one and is remembered."""

    def test_the_next_step_is_the_default_backoff_of_the_rejected_one(self) -> None:
        timer = make_timer()
        timer.next_step_size = 4.0
        assert timer.reject_step(4.0) == 2.0
        assert timer.next_step_size == 2.0

    def test_it_is_applied_to_the_step_that_failed_not_the_proposal_before_it(self) -> None:
        timer = make_timer()
        timer.next_step_size = 8.0
        assert timer.reject_step(2.0, newton_iterations=11) == pytest.approx(1.4)

    def test_the_next_size_never_grows_from_a_rejection(self) -> None:
        timer = make_timer()
        timer.next_step_size = 1.0
        timer.last_successful_step_size = 0.2
        assert timer.reject_step(5.0) == 1.0

    def test_it_is_recorded_as_a_failed_attempt(self) -> None:
        timer = make_timer()
        timer.reject_step(1.0, maximum_cfl_encountered=2.0, newton_iterations=7)
        assert timer.recent_metrics[-1] == StepMetrics(
            step=1, step_size=1.0, cfl=2.0, newton_iterations=7, success=False
        )
        assert list(timer.failed_step_sizes) == [1.0]
        assert timer.failure_ceiling == 1.0
        assert timer.last_step_failed
        assert timer.rejection_count == 1
        assert timer.steps_since_last_failure == 0

    def test_the_clock_does_not_move(self) -> None:
        timer = make_timer()
        timer.reject_step(1.0)
        assert (timer.elapsed_time, timer.step) == (0.0, 0)

    def test_a_mild_failure_does_not_cut_below_ninety_percent_of_the_last_good_size(self) -> None:
        timer = make_timer()
        timer.last_successful_step_size = 4.0
        timer.next_step_size = 8.0
        # 5 * 0.7 = 3.5 is under 90% of 4, so it is held at 3.6
        assert timer.reject_step(5.0, newton_iterations=11) == pytest.approx(3.6)

    def test_a_severe_failure_is_not_held_up_by_the_last_good_size(self) -> None:
        timer = make_timer()
        timer.last_successful_step_size = 4.0
        timer.next_step_size = 8.0
        assert timer.reject_step(5.0, newton_iterations=25) == pytest.approx(1.5)

    def test_it_never_goes_below_the_minimum(self) -> None:
        timer = make_timer(minimum_step_size=0.5, initial_step_size=0.5)
        timer.next_step_size = 0.8
        assert timer.reject_step(0.8, newton_iterations=25) == 0.5

    def test_a_step_already_at_the_minimum_cannot_be_retried(self) -> None:
        timer = make_timer()
        with pytest.raises(TimingError, match="minimum step size"):
            timer.reject_step(0.1)

    def test_too_many_consecutive_rejections_are_an_error(self) -> None:
        timer = make_timer(maximum_rejections=3, minimum_step_size=1e-6)
        timer.next_step_size = 5.0
        for _ in range(3):
            timer.reject_step(timer.next_step_size)
        with pytest.raises(TimingError, match="Maximum number of consecutive"):
            timer.reject_step(timer.next_step_size)

    def test_the_rejection_count_resets_after_a_good_step(self) -> None:
        timer = make_timer(maximum_rejections=2, minimum_step_size=1e-6)
        timer.reject_step(1.0)
        timer.accept_step(0.5)
        timer.reject_step(0.5)
        timer.reject_step(0.25)
        assert timer.rejection_count == 2

    def test_only_the_recent_failures_are_remembered(self) -> None:
        timer = make_timer(failure_memory_window=2, maximum_rejections=10, minimum_step_size=1e-6)
        for size in (5.0, 4.0, 3.0):
            timer.reject_step(size)
        assert list(timer.failed_step_sizes) == [4.0, 3.0]

    def test_it_warns_when_the_rejection_limit_is_near(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        timer = make_timer(maximum_rejections=10, minimum_step_size=1e-9)
        with caplog.at_level(logging.WARNING, logger="bores.timestep.control"):
            for _ in range(8):
                timer.reject_step(timer.next_step_size)
        assert any("approaching maximum" in record.message for record in caplog.records)

    def test_growth_after_a_rejection_is_held_under_the_failed_size(self) -> None:
        timer = make_timer(step_size_smoothing=1.0, maximum_growth_per_step=2.0)
        timer.next_step_size = 4.0
        timer.reject_step(4.0)
        timer.accept_step(2.0, maximum_cfl_encountered=0.001)
        assert timer.next_step_size <= 0.95 * 4.0


class TestIsAcceptable:
    """A finished step is judged against every configured limit."""

    @pytest.fixture
    def timer(self) -> Timer:
        return make_timer(maximum_absolute_oil_mbe=100.0, maximum_total_relative_mbe=0.01)

    def test_a_step_with_no_diagnostics_is_acceptable(self, timer: Timer) -> None:
        assert timer.is_acceptable() == (True, "Step acceptable")

    def test_a_step_within_every_limit_is_acceptable(self, timer: Timer) -> None:
        assert timer.is_acceptable(
            maximum_cfl_encountered=0.5,
            maximum_saturation_change=0.05,
            maximum_allowed_saturation_change=0.1,
            maximum_pressure_change=50.0,
            maximum_allowed_pressure_change=100.0,
            absolute_oil_mbe=10.0,
        )[0]

    def test_a_cfl_over_the_limit_is_not(self, timer: Timer) -> None:
        acceptable, message = timer.is_acceptable(maximum_cfl_encountered=1.0)
        assert not acceptable
        assert "Maximum CFL" in message

    def test_the_cfl_threshold_replaces_the_maximum(self, timer: Timer) -> None:
        assert timer.is_acceptable(maximum_cfl_encountered=1.0, cfl_threshold=2.0)[0]
        assert not timer.is_acceptable(maximum_cfl_encountered=0.5, cfl_threshold=0.4)[0]

    def test_a_saturation_change_over_its_limit_is_not(self, timer: Timer) -> None:
        acceptable, message = timer.is_acceptable(
            maximum_saturation_change=0.3, maximum_allowed_saturation_change=0.1
        )
        assert not acceptable
        assert "saturation change" in message

    def test_a_pressure_change_over_its_limit_is_not(self, timer: Timer) -> None:
        acceptable, message = timer.is_acceptable(
            maximum_pressure_change=300.0, maximum_allowed_pressure_change=100.0
        )
        assert not acceptable
        assert "pressure change" in message

    def test_a_change_with_no_limit_is_not_checked(self, timer: Timer) -> None:
        assert timer.is_acceptable(maximum_saturation_change=10.0)[0]
        assert timer.is_acceptable(maximum_allowed_pressure_change=10.0)[0]

    def test_a_material_balance_error_over_its_limit_is_not(self, timer: Timer) -> None:
        acceptable, message = timer.is_acceptable(absolute_oil_mbe=500.0, total_relative_mbe=0.5)
        assert not acceptable
        assert message.startswith("MBE limits violated")
        assert "abs oil MBE" in message
        assert "total rel MBE" in message

    def test_the_first_violation_decides_the_message(self, timer: Timer) -> None:
        _, message = timer.is_acceptable(maximum_cfl_encountered=5.0, absolute_oil_mbe=500.0)
        assert "Maximum CFL" in message

    def test_extra_diagnostics_are_ignored(self, timer: Timer) -> None:
        assert timer.is_acceptable(something_else=1)[0]


class TestMBEViolations:
    """Errors are compared by magnitude against each configured limit."""

    @pytest.fixture
    def timer(self) -> Timer:
        return make_timer(maximum_absolute_oil_mbe=10.0, maximum_relative_gas_mbe=0.01)

    def test_none_when_everything_is_within_its_limit(self, timer: Timer) -> None:
        assert timer.check_mbe_violations(absolute_oil_mbe=9.0, relative_gas_mbe=0.005) == (
            False,
            [],
        )

    @pytest.mark.parametrize("value", [11.0, -11.0])
    def test_a_negative_error_counts_like_a_positive_one(
        self, timer: Timer, value: Number
    ) -> None:
        violated, messages = timer.check_mbe_violations(absolute_oil_mbe=value)
        assert violated
        assert len(messages) == 1
        assert messages[0].startswith("abs oil MBE")

    def test_every_violation_is_listed(self, timer: Timer) -> None:
        _, messages = timer.check_mbe_violations(absolute_oil_mbe=11.0, relative_gas_mbe=0.5)
        assert [message.split(":")[0] for message in messages] == ["abs oil MBE", "rel gas MBE"]

    def test_a_quantity_without_a_limit_is_not_checked(self, timer: Timer) -> None:
        assert timer.check_mbe_violations(absolute_water_mbe=1e12)[0] is False

    def test_a_limit_without_a_value_is_not_checked(self, timer: Timer) -> None:
        assert timer.check_mbe_violations()[0] is False


class TestPerformanceFactor:
    """Trends in the recent CFL and Newton iterations dampen growth."""

    def test_is_one_without_enough_history(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0, 1.0], maximum_cfl_encountered=0.88, newton_iterations=12)
        assert timer.compute_performance_factor() == 1.0

    def test_a_high_average_cfl_dampens(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0] * 3, maximum_cfl_encountered=0.8)
        assert timer.compute_performance_factor() == pytest.approx(0.95)

    def test_a_low_average_cfl_does_not(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0] * 3, maximum_cfl_encountered=0.3)
        assert timer.compute_performance_factor() == 1.0

    def test_a_rising_cfl_dampens_more(self) -> None:
        timer = make_timer()
        for cfl in (0.2, 0.4, 0.6, 0.8):
            timer.accept_step(1.0, maximum_cfl_encountered=cfl)
        # average 0.5 is not high, but it rose by 0.6 across the window
        assert timer.compute_performance_factor() == pytest.approx(0.90)

    def test_a_high_average_newton_count_dampens(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0] * 3, newton_iterations=9)
        assert timer.compute_performance_factor() == pytest.approx(0.85)

    def test_three_hard_solves_in_a_row_dampen_further(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0] * 3, newton_iterations=11)
        assert timer.compute_performance_factor() == pytest.approx(0.85 * 0.75)

    def test_the_worst_case_is_every_damping_at_once(self) -> None:
        timer = make_timer()
        for cfl in (0.3, 0.6, 0.9, 1.2):
            timer.accept_step(1.0, maximum_cfl_encountered=cfl, newton_iterations=15)
        assert timer.compute_performance_factor() == pytest.approx(0.95 * 0.90 * 0.85 * 0.75)

    def test_the_averages_follow_the_window(self) -> None:
        timer = make_timer(metrics_history_size=2)
        assert timer.average_cfl is None
        assert timer.average_newton_iterations is None
        for cfl, iterations in ((0.2, 2), (0.4, 4), (0.8, 6)):
            timer.accept_step(1.0, maximum_cfl_encountered=cfl, newton_iterations=iterations)
        assert timer.average_cfl == pytest.approx(0.6)
        assert timer.average_newton_iterations == pytest.approx(5.0)

    def test_a_step_that_reports_nothing_adds_nothing_to_the_averages(self) -> None:
        timer = make_timer()
        timer.accept_step(1.0)
        timer.accept_step(1.0, maximum_cfl_encountered=0.0, newton_iterations=0)
        assert timer.average_cfl is None
        assert timer.average_newton_iterations is None

    def test_a_slowing_solver_shrinks_the_sustainable_size(self) -> None:
        timer = make_timer(step_size_smoothing=1.0)
        timer.next_step_size = 4.0
        accept_steps(timer, [4.0] * 3, maximum_cfl_encountered=0.8)
        # Each step's own CFL is under the 0.855 target, but the average is high
        assert timer.next_step_size < 4.0 * 1.3


class TestTimeTargetsOfTheTimer:
    """The timer keeps the times it must land on up to date."""

    def test_add_time_targets_keeps_what_was_there(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[5.0]))
        timer.add_time_targets(10.0, [15.0])
        assert timer.time_targets.times == (5.0, 10.0, 15.0)

    def test_added_dates_become_elapsed_times(self) -> None:
        timer = make_timer()
        timer.add_time_targets(
            datetime.datetime(2020, 1, 11), start_date=datetime.datetime(2020, 1, 1)
        )
        assert timer.time_targets.times == (pytest.approx(10.0),)

    def test_added_times_are_in_the_timers_unit_system(self) -> None:
        timer = make_timer(unit_system=UnitSystem.LAB)
        timer.add_time_targets(
            datetime.datetime(2020, 1, 2), start_date=datetime.datetime(2020, 1, 1)
        )
        assert timer.time_targets.times == (pytest.approx(24.0),)

    def test_update_replaces_the_targets_and_says_it_did(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[99.0]))
        assert timer.update_time_targets([5.0, 10.0]) is True
        assert timer.time_targets.times == (5.0, 10.0)

    def test_update_with_the_same_sources_does_nothing(self) -> None:
        timer = make_timer()
        targets = TimeTargets(times=[5.0])
        assert timer.update_time_targets(targets, 7.0) is True
        timer.time_targets = TimeTargets(times=[1.0])
        assert timer.update_time_targets(targets, 7.0) is False
        assert timer.time_targets.times == (1.0,)

    def test_update_notices_a_source_whose_content_changed(self) -> None:
        timer = make_timer()
        timer.update_time_targets(TimeTargets(times=[5.0]))
        assert timer.update_time_targets(TimeTargets(times=[5.0, 6.0])) is True
        assert timer.time_targets.times == (5.0, 6.0)

    def test_update_treats_an_equal_source_as_unchanged(self) -> None:
        timer = make_timer()
        timer.update_time_targets(TimeTargets(times=[5.0]))
        assert timer.update_time_targets(TimeTargets(times=[5.0])) is False

    def test_update_notices_a_different_number_of_sources(self) -> None:
        timer = make_timer()
        timer.update_time_targets(5.0)
        assert timer.update_time_targets(5.0, 6.0) is True
        assert timer.time_targets.times == (5.0, 6.0)

    def test_update_notices_a_different_start_date(self) -> None:
        timer = make_timer()
        date = datetime.datetime(2020, 1, 11)
        timer.update_time_targets(date, start_date=datetime.datetime(2020, 1, 1))
        assert timer.update_time_targets(date, start_date=datetime.datetime(2020, 1, 6)) is True
        assert timer.time_targets.times == (pytest.approx(5.0),)

    def test_a_time_just_short_of_the_end_is_moved_onto_it(self) -> None:
        timer = make_timer()
        assert timer.snap_time(100.0 - 1e-9) == 100.0

    def test_a_time_is_moved_onto_a_target_it_landed_beside(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[10.0]))
        assert timer.snap_time(10.0 + 1e-10) == 10.0
        assert timer.snap_time(10.5) == 10.5

    def test_snapping_never_moves_past_the_end(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[100.0 + 1e-10]))
        assert timer.snap_time(100.0 + 5e-11) <= 100.0

    def test_an_enforced_constant_step_snaps_only_to_the_end(self) -> None:
        timer = make_timer(
            initial_step_size=2.0,
            maximum_step_size=2.0,
            minimum_step_size=2.0,
            enforce_constant_step_size=True,
            time_targets=TimeTargets(times=[10.0]),
        )
        assert timer.snap_time(10.0 + 1e-10) == 10.0 + 1e-10
        assert timer.snap_time(100.0 - 1e-10) == 100.0


def run_to_the_end(
    timer: Timer, *, reject_every: int | None = None, cfl: Number | None = 0.3
) -> list[Number]:
    """Steps a timer to the end, rejecting every `reject_every`th attempt, and returns the sizes taken."""
    taken: list[Number] = []
    attempts = 0
    while not timer.done():
        size = timer.propose_step_size()
        attempts += 1
        if reject_every is not None and attempts % reject_every == 0:
            timer.reject_step(size, newton_iterations=12)
            continue
        timer.accept_step(size, maximum_cfl_encountered=cfl)
        taken.append(size)
    return taken


class TestRunningTheTimer:
    """A whole run: the steps add up to the run, land on every target and recover from failures."""

    def test_the_steps_add_up_to_the_simulation_time_and_stop_there(self) -> None:
        timer = make_timer()
        taken = run_to_the_end(timer)
        assert sum(taken) == pytest.approx(100.0)
        assert timer.elapsed_time == 100.0
        assert timer.done()
        assert timer.step == len(taken)

    def test_the_step_size_grows_from_the_initial_size_toward_the_maximum(self) -> None:
        taken = run_to_the_end(make_timer())
        assert taken[0] == 1.0
        assert max(taken) == pytest.approx(10.0)
        assert all(a <= b + 1e-9 for a, b in itertools.pairwise(taken[:11]))

    def test_no_step_exceeds_the_maximum_or_goes_below_the_minimum_except_to_land(self) -> None:
        timer = make_timer(time_targets=TimeTargets(times=[0.55, 33.3, 33.35, 70.0]))
        taken = run_to_the_end(timer)
        assert max(taken) <= 10.0 * (1 + 1e-9)

    def test_every_time_target_is_landed_on_exactly(self) -> None:
        targets = [3.5, 12.25, 50.0, 77.7]
        timer = make_timer(time_targets=TimeTargets(times=targets))
        clock = 0.0
        landed = []
        while not timer.done():
            size = timer.propose_step_size()
            timer.accept_step(size, maximum_cfl_encountered=0.3)
            clock = timer.elapsed_time
            landed.append(clock)
        assert all(target in landed for target in targets)
        assert landed[-1] == 100.0

    def test_a_recurring_target_is_landed_on_every_time(self) -> None:
        timer = make_timer(time_targets=TimeTargets(periodic=[PeriodicTarget(every=7.0)]))
        landed = []
        while not timer.done():
            timer.accept_step(timer.propose_step_size(), maximum_cfl_encountered=0.3)
            landed.append(timer.elapsed_time)
        assert all(multiple * 7.0 in landed for multiple in range(1, 15))

    def test_the_run_recovers_from_rejected_steps(self) -> None:
        timer = make_timer()
        taken = run_to_the_end(timer, reject_every=4)
        assert sum(taken) == pytest.approx(100.0)
        assert timer.rejection_count == 0

    def test_the_run_stops_at_the_step_limit(self) -> None:
        timer = make_timer(maximum_steps=7)
        taken = run_to_the_end(timer)
        assert len(taken) == 7
        assert timer.elapsed_time < 100.0

    def test_a_stressed_solver_keeps_the_steps_small(self) -> None:
        easy = run_to_the_end(make_timer(), cfl=0.05)
        stressed = run_to_the_end(make_timer(), cfl=0.85)
        assert len(stressed) > len(easy)

    def test_a_constant_step_run_takes_equal_steps_and_ends_on_time(self) -> None:
        timer = make_timer(
            initial_step_size=4.0,
            maximum_step_size=4.0,
            minimum_step_size=4.0,
            enforce_constant_step_size=True,
        )
        taken = run_to_the_end(timer)
        assert sum(taken) == pytest.approx(100.0)
        assert set(taken) == {4.0}

    def test_the_timer_follows_a_run_in_every_unit_system(self) -> None:
        field = run_to_the_end(make_timer())
        converted = make_timer().convert(UnitSystem.LAB)
        lab = run_to_the_end(converted)
        assert len(lab) == len(field)
        assert converted.elapsed_time == pytest.approx(100.0 * 24.0)


class TestRetune:
    """Changing some settings part-way through a run."""

    def test_settings_change_and_the_planned_step_stays_inside_the_new_limits(self) -> None:
        timer = make_timer(maximum_step_size=30.0)
        timer.next_step_size = 25.0
        timer.retune({"maximum_step_size": 10.0, "maximum_growth_per_step": 2.0})
        assert timer.maximum_step_size == 10.0
        assert timer.maximum_growth_per_step == 2.0
        assert timer.next_step_size == 10.0

    def test_an_initial_step_caps_the_next_step(self) -> None:
        timer = make_timer(maximum_step_size=30.0)
        timer.next_step_size = 20.0
        timer.retune({"initial_step_size": 4.0})
        assert timer.next_step_size == 4.0

    def test_the_initial_step_follows_the_limits_instead_of_blocking_them(self) -> None:
        timer = make_timer(initial_step_size=5.0)
        timer.retune({"maximum_step_size": 3.0})
        assert timer.initial_step_size == 3.0

    def test_a_failure_ceiling_the_new_maximum_has_passed_is_dropped(self) -> None:
        timer = make_timer(maximum_step_size=30.0)
        timer.failure_ceiling = 12.0
        timer.retune({"maximum_step_size": 10.0})
        assert timer.failure_ceiling is None

    def test_a_failure_ceiling_below_the_new_maximum_is_kept(self) -> None:
        timer = make_timer(maximum_step_size=30.0)
        timer.failure_ceiling = 5.0
        timer.retune({"maximum_step_size": 10.0})
        assert timer.failure_ceiling == 5.0

    def test_equal_limits_make_the_step_constant_and_unequal_limits_release_it(self) -> None:
        timer = make_timer()
        timer.retune({
            "initial_step_size": 2.0,
            "minimum_step_size": 2.0,
            "maximum_step_size": 2.0,
        })
        assert timer.use_constant_step_size
        timer.retune({"maximum_step_size": 5.0})
        assert not timer.use_constant_step_size

    def test_the_run_keeps_its_progress(self) -> None:
        timer = make_timer()
        accept_steps(timer, [1.0, 1.0])
        timer.retune({"maximum_step_size": 5.0})
        assert (timer.elapsed_time, timer.step) == (2.0, 2)

    @pytest.mark.parametrize(
        "settings",
        [{"backoff_factor": 2.0}, {"minimum_step_size": 50.0}, {"maximum_growth_per_step": 0.5}],
    )
    def test_settings_that_do_not_hold_together_change_nothing(
        self, settings: dict[str, Number]
    ) -> None:
        timer = make_timer()
        before = timer.dump_state()
        with pytest.raises(ValidationError):
            timer.retune(settings)
        assert timer.dump_state() == before

    @pytest.mark.parametrize("name", ["simulation_time", "maximum_cfl", "step_size_smoothing"])
    def test_a_setting_that_cannot_change_during_a_run_is_refused(self, name: str) -> None:
        with pytest.raises(ValidationError, match=name):
            make_timer().retune({name: 0.5})

    def test_every_retunable_setting_can_be_changed(self) -> None:
        timer = make_timer(maximum_step_size=20.0)
        new = {
            "initial_step_size": 2.0,
            "maximum_step_size": 8.0,
            "minimum_step_size": 0.2,
            "maximum_growth_per_step": 1.5,
            "post_failure_growth_limit": 1.05,
            "fast_growth_limit": 2.5,
            "backoff_factor": 0.6,
            "aggressive_backoff_factor": 0.3,
            "maximum_total_relative_mbe": 0.02,
        }
        assert set(new) == set(RETUNABLE_SETTINGS)
        timer.retune(new)
        assert {name: getattr(timer, name) for name in new} == new


class TestConvert:
    """A timer can be expressed in another unit system, mid-run."""

    @pytest.fixture
    def running(self) -> Timer:
        timer = make_timer(
            maximum_absolute_oil_mbe=1000.0,
            maximum_total_relative_mbe=0.01,
            time_targets=TimeTargets(times=[5.0], periodic=[PeriodicTarget(every=10.0, end=50.0)]),
        )
        timer.accept_step(1.0, maximum_cfl_encountered=0.2, newton_iterations=5)
        timer.reject_step(2.0)
        return timer

    def test_the_same_unit_system_returns_the_same_timer(self, running: Timer) -> None:
        assert running.convert(UnitSystem.FIELD) is running

    def test_times_are_rescaled_to_the_new_native_unit(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.SI)
        assert converted.unit_system is UnitSystem.SI
        assert converted.initial_step_size == pytest.approx(86400.0)
        assert converted.maximum_step_size == pytest.approx(10 * 86400.0)
        assert converted.minimum_step_size == pytest.approx(0.1 * 86400.0)
        assert converted.simulation_time == pytest.approx(100 * 86400.0)
        assert converted.elapsed_time == pytest.approx(86400.0)
        assert converted.next_step_size == pytest.approx(running.next_step_size * 86400.0)

    def test_time_targets_are_rescaled(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.LAB)
        assert converted.time_targets.times == (pytest.approx(5.0 * 24.0),)
        (periodic,) = converted.time_targets.periodic
        assert (periodic.every, periodic.end) == (pytest.approx(240.0), pytest.approx(1200.0))

    def test_the_absolute_material_balance_limits_are_rescaled_by_volume(
        self, running: Timer
    ) -> None:
        from bores.units import get_conversion_factors

        factor = get_conversion_factors(UnitSystem.FIELD, UnitSystem.SI)["volume"]
        converted = running.convert(UnitSystem.SI)
        assert converted.maximum_absolute_oil_mbe == pytest.approx(1000.0 * factor)

    def test_relative_limits_and_other_settings_carry_over(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.SI)
        assert converted.maximum_total_relative_mbe == 0.01
        assert converted.maximum_cfl == running.maximum_cfl
        assert converted.backoff_factor == running.backoff_factor

    def test_the_run_state_carries_over(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.SI)
        assert converted.has_failed
        assert converted.step == running.step
        assert converted.rejection_count == running.rejection_count
        assert converted.last_step_failed is True
        assert converted.steps_since_last_failure == running.steps_since_last_failure
        assert converted.failure_ceiling == pytest.approx(running.failure_ceiling * 86400.0)
        assert converted.average_cfl == running.average_cfl
        assert converted.average_newton_iterations == running.average_newton_iterations

    def test_the_step_history_is_rescaled(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.SI)
        assert [metrics.step_size for metrics in converted.recent_metrics] == pytest.approx([
            86400.0,
            2 * 86400.0,
        ])
        assert [metrics.success for metrics in converted.recent_metrics] == [True, False]
        assert list(converted.failed_step_sizes) == pytest.approx([2 * 86400.0])

    def test_converting_does_not_change_the_original(self, running: Timer) -> None:
        before = running.dump_state()
        running.convert(UnitSystem.SI)
        assert running.dump_state() == before

    def test_there_and_back_gives_the_same_timer(self, running: Timer) -> None:
        back = running.convert(UnitSystem.SI).convert(UnitSystem.FIELD)
        original = running.dump_state()
        restored = back.dump_state()
        for name, value in original.items():
            if isinstance(value, float):
                assert restored[name] == pytest.approx(value), name  # type: ignore[literal-required]

    def test_a_converted_timer_keeps_stepping(self, running: Timer) -> None:
        converted = running.convert(UnitSystem.LAB)
        converted.accept_step(converted.propose_step_size(), maximum_cfl_encountered=0.2)
        assert converted.step == running.step + 1


class TestState:
    """A timer is saved to a plain dictionary and restored to carry on a run."""

    @pytest.fixture
    def running(self) -> Timer:
        timer = make_timer(
            maximum_absolute_gas_mbe=50.0,
            ramp_up_factor=2.0,
            maximum_steps=500,
            growth_cooldown_steps=3,
            target_stretch=0.2,
            time_targets=TimeTargets(times=[40.0]),
        )
        for cfl in (0.3, 0.4, 0.5):
            timer.accept_step(
                timer.propose_step_size(), maximum_cfl_encountered=cfl, newton_iterations=6
            )
        timer.reject_step(timer.propose_step_size(), newton_iterations=14)
        return timer

    def test_the_state_is_plain_data(self, running: Timer) -> None:
        import json

        json.dumps(running.dump_state())

    def test_a_timer_is_restored_exactly(self, running: Timer) -> None:
        restored = Timer.load_state(running.dump_state())
        assert restored.dump_state() == running.dump_state()

    def test_the_progress_is_restored(self, running: Timer) -> None:
        restored = Timer.load_state(running.dump_state())
        assert (restored.elapsed_time, restored.step) == (running.elapsed_time, running.step)
        assert restored.next_step_size == running.next_step_size
        assert restored.last_step_failed is True
        assert restored.rejection_count == running.rejection_count
        assert restored.failure_ceiling == running.failure_ceiling
        assert list(restored.failed_step_sizes) == list(running.failed_step_sizes)
        assert list(restored.recent_metrics) == list(running.recent_metrics)

    def test_the_averages_are_rebuilt_from_the_saved_steps(self, running: Timer) -> None:
        restored = Timer.load_state(running.dump_state())
        assert restored.average_cfl == pytest.approx(running.average_cfl)
        assert restored.average_newton_iterations == pytest.approx(
            running.average_newton_iterations
        )

    def test_the_settings_are_restored(self, running: Timer) -> None:
        restored = Timer.load_state(running.dump_state())
        assert restored.ramp_up_factor == 2.0
        assert restored.maximum_steps == 500
        assert restored.growth_cooldown_steps == 3
        assert restored.target_stretch == 0.2
        assert restored.maximum_absolute_gas_mbe == 50.0

    def test_a_remembered_failure_is_restored(self, running: Timer) -> None:
        assert running.has_failed
        assert Timer.load_state(running.dump_state()).has_failed
        assert not Timer.load_state(make_timer().dump_state()).has_failed

    def test_the_fast_growth_settings_are_restored(self) -> None:
        timer = make_timer(
            newton_iteration_target=6,
            newton_growth_damping=2.0,
            fast_growth_limit=2.5,
            fast_growth_stretch=0.4,
            fast_growth_recovery_steps=3,
            full_first_interval=True,
        )
        restored = Timer.load_state(timer.dump_state())
        assert restored.newton_iteration_target == 6
        assert restored.newton_growth_damping == 2.0
        assert restored.fast_growth_limit == 2.5
        assert restored.fast_growth_stretch == 0.4
        assert restored.fast_growth_recovery_steps == 3
        assert restored.full_first_interval

    @pytest.mark.parametrize(("failed_sizes", "expected"), [([], False), ([2.0], True)])
    def test_a_state_saved_before_failures_were_flagged_reads_them_from_the_history(
        self, failed_sizes: list[Number], expected: bool
    ) -> None:
        state: dict[str, typing.Any] = dict(make_timer().dump_state())
        del state["has_failed"]
        state["failed_step_sizes"] = failed_sizes
        assert Timer.load_state(typing.cast(TimerState, state)).has_failed is expected

    def test_the_unit_system_is_restored(self) -> None:
        timer = make_timer(unit_system=UnitSystem.LAB)
        assert Timer.load_state(timer.dump_state()).unit_system is UnitSystem.LAB

    def test_time_targets_are_not_saved_and_are_given_back_on_load(self, running: Timer) -> None:
        state = running.dump_state()
        assert "time_targets" not in state
        assert not Timer.load_state(state).time_targets
        targets = TimeTargets(times=[40.0, 60.0])
        assert Timer.load_state(state, time_targets=targets).time_targets is targets

    def test_a_restored_timer_carries_on_exactly_like_the_original(self, running: Timer) -> None:
        restored = Timer.load_state(running.dump_state(), time_targets=running.time_targets)
        original_sizes = run_to_the_end(running)
        restored_sizes = run_to_the_end(restored)
        assert restored_sizes == pytest.approx(original_sizes)

    @pytest.mark.parametrize(
        "missing",
        [
            "initial_step_size",
            "maximum_step_size",
            "minimum_step_size",
            "simulation_time",
            "elapsed_time",
            "step",
            "step_size",
        ],
    )
    def test_a_state_missing_a_required_key_is_refused(self, missing: str) -> None:
        state: dict[str, typing.Any] = dict(make_timer().dump_state())
        del state[missing]
        with pytest.raises(ValidationError, match=missing):
            Timer.load_state(typing.cast(TimerState, state))

    def test_optional_settings_take_their_defaults(self) -> None:
        state: dict[str, typing.Any] = {
            "initial_step_size": 1.0,
            "maximum_step_size": 10.0,
            "minimum_step_size": 0.1,
            "simulation_time": 100.0,
            "elapsed_time": 20.0,
            "step": 5,
            "step_size": 2.0,
        }
        restored = Timer.load_state(typing.cast(TimerState, state))
        assert restored.unit_system is UnitSystem.FIELD
        assert restored.maximum_cfl == 0.9
        assert restored.next_step_size == 2.0
        assert restored.last_successful_step_size == 2.0
        assert restored.steps_since_last_failure == restored.growth_cooldown_steps
        assert not restored.recent_metrics
        assert restored.elapsed_time == 20.0

    def test_an_invalid_saved_setting_is_still_validated(self) -> None:
        state: dict[str, typing.Any] = dict(make_timer().dump_state())
        state["backoff_factor"] = 5.0
        with pytest.raises(ValidationError, match="backoff_factor"):
            Timer.load_state(typing.cast(TimerState, state))

    def test_the_history_window_is_respected_on_load(self) -> None:
        timer = make_timer(metrics_history_size=3)
        accept_steps(timer, [1.0] * 6)
        restored = Timer.load_state(timer.dump_state())
        assert [metrics.step for metrics in restored.recent_metrics] == [4, 5, 6]


class TestRefusedStepBelowTheMinimum:
    """A step shortened to land on a target may be below the minimum, and can be cut again."""

    def test_a_step_below_the_minimum_can_be_cut(self) -> None:
        timer = make_timer(minimum_step_size=0.5, initial_step_size=1.0)
        assert timer.reject_step(0.2) < 0.2

    def test_a_retry_is_not_cut_below_the_minimum_from_a_larger_step(self) -> None:
        timer = make_timer(minimum_step_size=0.5, initial_step_size=1.0)
        assert timer.get_retry_size(failed_size=0.6, proposed_size=0.3) == 0.5

    def test_a_retry_of_a_step_below_the_minimum_is_not_made_longer(self) -> None:
        timer = make_timer(minimum_step_size=0.5, initial_step_size=1.0)
        assert timer.get_retry_size(failed_size=0.2, proposed_size=0.1) == 0.1
