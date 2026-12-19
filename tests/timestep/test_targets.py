"""Tests for `bores.timestep.targets`."""

import datetime
import types
import typing

import pytest

from bores.errors import ValidationError
from bores.schedule.base import Schedule
from bores.schedule.utils import at, item
from bores.timestep.targets import PeriodicTarget, TimeTargets, build_time_targets
from bores.types import Number, UnitSystem

START = datetime.datetime(2020, 1, 1)


class TestPeriodicTarget:
    """A target that recurs every `every`, from `start`, until `end`."""

    @pytest.mark.parametrize("every", [0.0, -5.0])
    def test_the_interval_must_be_positive(self, every: Number) -> None:
        with pytest.raises(ValueError):
            PeriodicTarget(every=every)

    @pytest.mark.parametrize(
        ("time", "expected"),
        [(0.0, 10.0), (5.0, 10.0), (10.0, 20.0), (19.9, 20.0), (20.0, 30.0)],
    )
    def test_next_after_is_the_first_occurrence_beyond_the_time(
        self, time: Number, expected: Number
    ) -> None:
        assert PeriodicTarget(every=10.0).next_after(time, tolerance=1e-9) == pytest.approx(
            expected
        )

    def test_an_occurrence_just_ahead_within_tolerance_counts_as_now(self) -> None:
        target = PeriodicTarget(every=10.0)
        assert target.next_after(9.999999, tolerance=1e-3) == pytest.approx(20.0)
        assert target.next_after(9.999999, tolerance=1e-9) == pytest.approx(10.0)

    def test_nothing_occurs_before_the_start(self) -> None:
        target = PeriodicTarget(every=10.0, start=25.0)
        assert target.next_after(0.0, tolerance=1e-9) == 25.0
        assert target.next_after(25.0, tolerance=1e-9) == 35.0

    def test_nothing_occurs_after_the_end(self) -> None:
        target = PeriodicTarget(every=10.0, end=30.0)
        assert target.next_after(25.0, tolerance=1e-9) == 30.0
        assert target.next_after(30.0, tolerance=1e-9) is None

    @pytest.mark.parametrize(
        ("time", "expected"),
        [
            (10.0000001, 10.0),
            (9.9999999, 10.0),
            (0.0, 0.0),
            (30.0, 30.0),
            (10.1, None),
            (14.0, None),
        ],
    )
    def test_snap_returns_the_occurrence_within_tolerance(
        self, time: Number, expected: Number | None
    ) -> None:
        found = PeriodicTarget(every=10.0).snap(time, tolerance=1e-6)
        if expected is None:
            assert found is None
        else:
            assert found == pytest.approx(expected)

    def test_snap_ignores_times_before_the_start_and_after_the_end(self) -> None:
        target = PeriodicTarget(every=10.0, start=20.0, end=40.0)
        assert target.snap(10.0, tolerance=1e-6) is None
        assert target.snap(50.0, tolerance=1e-6) is None
        assert target.snap(30.0, tolerance=1e-6) == 30.0


class TestTimeTargets:
    """A sorted set of times, plus recurring targets, that a stepper must land on."""

    def test_times_are_sorted_and_deduplicated(self) -> None:
        assert TimeTargets(times=[30.0, 10.0, 30.0, 20.0]).times == (10.0, 20.0, 30.0)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_times_must_be_finite(self, bad: Number) -> None:
        with pytest.raises(ValidationError, match="finite"):
            TimeTargets(times=[1.0, bad])

    def test_truthiness_follows_having_any_target(self) -> None:
        assert not TimeTargets()
        assert TimeTargets(times=[1.0])
        assert TimeTargets(periodic=[PeriodicTarget(every=5.0)])

    def test_or_merges_times_and_recurrences(self) -> None:
        merged = TimeTargets(times=[1.0, 3.0], periodic=[PeriodicTarget(every=5.0)]) | TimeTargets(
            times=[2.0, 3.0], periodic=[PeriodicTarget(every=7.0)]
        )
        assert merged.times == (1.0, 2.0, 3.0)
        assert [target.every for target in merged.periodic] == [5.0, 7.0]

    def test_or_with_something_else_is_not_supported(self) -> None:
        with pytest.raises(TypeError):
            TimeTargets() | 5  # type: ignore[operator]

    def test_scaled_scales_every_time_and_recurrence(self) -> None:
        scaled = TimeTargets(
            times=[1.0, 2.0], periodic=[PeriodicTarget(every=5.0, start=1.0, end=50.0)]
        ).scaled(24.0)
        assert scaled.times == (24.0, 48.0)
        (periodic,) = scaled.periodic
        assert (periodic.every, periodic.start, periodic.end) == (120.0, 24.0, 1200.0)

    def test_scaling_keeps_an_open_ended_recurrence_open(self) -> None:
        (periodic,) = TimeTargets(periodic=[PeriodicTarget(every=5.0)]).scaled(2.0).periodic
        assert periodic.end is None

    @pytest.mark.parametrize(
        ("time", "expected"), [(0.0, 5.0), (5.0, 10.0), (7.0, 10.0), (10.0, None), (11.0, None)]
    )
    def test_next_after_finds_the_earliest_later_time(
        self, time: Number, expected: Number | None
    ) -> None:
        assert TimeTargets(times=[5.0, 10.0]).next_after(time) == expected

    def test_next_after_takes_the_earlier_of_times_and_recurrences(self) -> None:
        targets = TimeTargets(times=[12.0], periodic=[PeriodicTarget(every=10.0)])
        assert targets.next_after(5.0, tolerance=1e-9) == pytest.approx(10.0)
        assert targets.next_after(10.0, tolerance=1e-9) == pytest.approx(12.0)
        assert targets.next_after(12.0, tolerance=1e-9) == pytest.approx(20.0)

    def test_next_after_with_nothing_to_find_is_none(self) -> None:
        assert TimeTargets().next_after(0.0) is None

    def test_next_after_skips_a_target_the_clock_landed_a_hair_short_of(self) -> None:
        targets = TimeTargets(times=[10.0, 20.0])
        assert targets.next_after(10.0 - 1e-12, tolerance=1e-9) == 20.0
        assert targets.next_after(10.0 - 1e-12) == 10.0

    @pytest.mark.parametrize(
        ("time", "expected"),
        [(10.0 + 1e-10, 10.0), (10.0 - 1e-10, 10.0), (15.0, None), (20.0, 20.0)],
    )
    def test_snap_moves_a_time_onto_a_target_within_tolerance(
        self, time: Number, expected: Number | None
    ) -> None:
        assert TimeTargets(times=[10.0, 20.0]).snap(time, tolerance=1e-9) == expected

    def test_snap_prefers_the_latest_of_several_close_targets(self) -> None:
        assert (
            TimeTargets(times=[10.0, 10.0000001]).snap(10.00000005, tolerance=1e-6) == 10.0000001
        )

    def test_snap_considers_recurrences(self) -> None:
        targets = TimeTargets(periodic=[PeriodicTarget(every=10.0)])
        assert targets.snap(30.0 + 1e-10, tolerance=1e-9) == pytest.approx(30.0)
        assert targets.snap(35.0, tolerance=1e-9) is None


class TestBuildTimeTargets:
    """Every kind of source collapses into one `TimeTargets`."""

    def test_numbers_are_elapsed_times(self) -> None:
        assert build_time_targets(10.0, 5, 10.0).times == (5.0, 10.0)

    def test_a_bool_is_not_a_time(self) -> None:
        with pytest.raises(ValidationError, match="Cannot get time targets"):
            build_time_targets(True)

    def test_a_date_becomes_an_elapsed_time_from_the_start_date(self) -> None:
        targets = build_time_targets(datetime.datetime(2020, 1, 11), start_date=START)
        assert targets.times == (pytest.approx(10.0),)

    def test_a_date_is_expressed_in_the_requested_unit_system(self) -> None:
        targets = build_time_targets(
            datetime.datetime(2020, 1, 11), start_date=START, unit_system=UnitSystem.LAB
        )
        assert targets.times == (pytest.approx(240.0),)

    def test_a_date_without_a_start_date_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="start_date"):
            build_time_targets(datetime.datetime(2020, 1, 11))

    def test_a_periodic_target_is_kept_as_it_is(self) -> None:
        periodic = PeriodicTarget(every=30.0)
        assert build_time_targets(periodic).periodic == (periodic,)

    def test_time_targets_are_merged(self) -> None:
        merged = build_time_targets(TimeTargets(times=[1.0]), TimeTargets(times=[2.0]))
        assert merged.times == (1.0, 2.0)

    def test_a_schedule_contributes_the_times_its_events_fire_at(self) -> None:
        schedule: Schedule[typing.Any] = Schedule(
            items=[at(time=5.0, action=lambda model, context: model)]
        )
        assert build_time_targets(schedule).times == (5.0,)

    def test_a_schedule_with_no_time_based_events_contributes_nothing(self) -> None:
        schedule: Schedule[typing.Any] = Schedule(
            items=[item(event=lambda model, context: True, action=lambda model, context: model)]
        )
        assert not build_time_targets(schedule)

    def test_a_deck_contributes_its_report_times_in_its_own_unit(self) -> None:
        deck = types.SimpleNamespace(report_times=[10.0, 20.0], unit_system=UnitSystem.FIELD)
        assert build_time_targets(deck).times == (10.0, 20.0)

    def test_deck_report_times_are_converted_to_the_requested_unit_system(self) -> None:
        deck = types.SimpleNamespace(report_times=[1.0, 2.0], unit_system=UnitSystem.FIELD)
        assert build_time_targets(deck, unit_system=UnitSystem.LAB).times == (24.0, 48.0)

    def test_collections_are_flattened_however_nested(self) -> None:
        targets = build_time_targets(
            [1.0, (2.0, [3.0])],
            {4.0},
            (value for value in (5.0, 6.0)),
            [PeriodicTarget(every=1.0)],
        )
        assert targets.times == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        assert len(targets.periodic) == 1

    @pytest.mark.parametrize("bad", ["10", b"10", None, object()])
    def test_anything_else_is_rejected(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="Cannot get time targets"):
            build_time_targets(bad)  # type: ignore[arg-type]

    def test_no_sources_give_no_targets(self) -> None:
        assert not build_time_targets()


class TestPeriodicTargetRejectsImpossibleRecurrences:
    @pytest.mark.parametrize("every", [0.0, -1.0, float("nan"), float("inf")])
    def test_the_interval_must_be_positive_and_finite(self, every: float) -> None:
        with pytest.raises((ValidationError, ValueError)):
            PeriodicTarget(every=every)

    def test_the_end_cannot_come_before_the_start(self) -> None:
        with pytest.raises(ValidationError, match="not be before"):
            PeriodicTarget(every=1.0, start=10.0, end=5.0)
