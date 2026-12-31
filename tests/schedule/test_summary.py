"""Tests for `bores.schedule.summary`."""

import datetime
import pickle
import types
import typing

import numpy as np
import pytest

from bores.errors import DeserializationError, SummaryError, ValidationError
from bores.schedule.base import Firings, Schedule, ScheduleContext
from bores.schedule.summary import (
    RecordSummary,
    SummaryRecord,
    SummaryReport,
    as_dataframe,
    build_summary_items,
    build_summary_schedule,
    get_shared_value,
    get_workspace,
    record_at,
    record_every,
    select_summary_keys,
)
from bores.types import Number, UnitSystem
from tests.factories import START_DATE, as_columns, is_categorical, make_summary_report


class TestSummaryReportAsDataframe:
    """`SummaryReport.as_dataframe` in wide and long layouts."""

    def test_wide_layout_has_a_row_for_each_time_and_a_column_for_each_vector(
        self, backend: str
    ) -> None:
        frame = as_dataframe(make_summary_report(), backend=backend)
        columns = as_columns(frame)
        assert list(columns) == [
            "time",
            "date",
            "time_step",
            "FOPR",
            "WBHP:PROD1",
            "WBHP:INJ1",
            "FOPT",
        ]
        assert columns["time"] == [1.0, 2.0, 3.0]
        assert columns["FOPR"] == [99.0, 98.0, 97.0]
        assert columns["WBHP:INJ1"] == [4001.0, None, 4003.0]
        assert columns["FOPT"] == [None, None, 5.0]
        assert columns["time_step"] == [0, 1, 2]

    def test_every_wide_column_matches_the_report_series(self, backend: str) -> None:
        report = make_summary_report()
        columns = as_columns(as_dataframe(report, backend=backend, include_dates=False))
        for key in report.keys():
            times, values = report.series(key)
            present = [
                (t, v) for t, v in zip(columns["time"], columns[key], strict=True) if v is not None
            ]
            assert [t for t, _ in present] == times.tolist()
            assert [v for _, v in present] == values.tolist()

    def test_wide_layout_gaps_are_nulls_in_polars_and_nan_in_pandas(self, backend: str) -> None:
        frame = as_dataframe(make_summary_report(), backend=backend)
        if backend == "polars":
            assert frame["WBHP:INJ1"].null_count() == 1
        else:
            assert np.isnan(frame["WBHP:INJ1"].iloc[1])

    def test_long_layout_has_a_row_for_each_record_in_recording_order(self, backend: str) -> None:
        report = make_summary_report()
        columns = as_columns(as_dataframe(report, backend=backend, layout="long"))
        assert list(columns) == ["key", "time", "value", "time_step", "date"]
        assert columns["key"] == [record.key for record in report.records]
        assert columns["value"] == [record.value for record in report.records]
        assert columns["time_step"][-1] is None
        assert columns["date"][-1] is None
        assert columns["date"][0].day == (START_DATE.day + 1)

    def test_split_keys_separates_the_vector_from_its_qualifier(self, backend: str) -> None:
        columns = as_columns(
            as_dataframe(make_summary_report(), backend=backend, layout="long", split_keys=True)
        )
        pairs = set(zip(columns["vector"], columns["qualifier"], strict=True))
        assert pairs == {("FOPR", None), ("WBHP", "PROD1"), ("WBHP", "INJ1"), ("FOPT", None)}

    def test_categorical_keys(self, backend: str) -> None:
        frame = as_dataframe(
            make_summary_report(),
            backend=backend,
            layout="long",
            split_keys=True,
            categorical=True,
        )
        for name in ("key", "vector", "qualifier"):
            assert is_categorical(frame[name])

    def test_keys_can_be_exact_or_patterns_and_keep_the_order_asked(self, backend: str) -> None:
        report = make_summary_report()
        columns = as_columns(
            as_dataframe(
                report,
                backend=backend,
                keys=["FOPT", "WBHP:*"],
                include_dates=False,
                include_time_steps=False,
            )
        )
        assert list(columns) == ["time", "FOPT", "WBHP:PROD1", "WBHP:INJ1"]
        single = as_columns(
            as_dataframe(report, backend=backend, keys="FOPR", include_dates=False)
        )
        assert "FOPR" in single and "FOPT" not in single

    def test_window_keeps_records_between_start_and_end_inclusive(self, backend: str) -> None:
        columns = as_columns(
            as_dataframe(make_summary_report(), backend=backend, start=2.0, end=3.0)
        )
        assert columns["time"] == [2.0, 3.0]
        assert columns["FOPR"] == [98.0, 97.0]
        long = as_columns(
            as_dataframe(
                make_summary_report(), backend=backend, layout="long", keys="WBHP:*", start=3.0
            )
        )
        assert long["key"] == ["WBHP:PROD1", "WBHP:INJ1"]

    def test_date_and_step_columns_follow_the_records_unless_told_otherwise(
        self, backend: str
    ) -> None:
        report = SummaryReport()
        report.record(key="A", time=1.0, value=1.0)
        assert list(as_columns(as_dataframe(report, backend=backend))) == ["time", "A"]
        forced = as_columns(
            as_dataframe(report, backend=backend, include_dates=True, include_time_steps=True)
        )
        assert list(forced) == ["time", "date", "time_step", "A"]
        assert forced["date"] == [None] and forced["time_step"] == [None]

    def test_empty_report_gives_empty_frames(self, backend: str) -> None:
        assert as_dataframe(SummaryReport(), backend=backend).shape == (0, 1)
        assert as_dataframe(SummaryReport(), backend=backend, layout="long").shape == (0, 3)

    def test_window_with_no_records_is_empty_but_keeps_the_vectors(self, backend: str) -> None:
        frame = as_dataframe(make_summary_report(), backend=backend, start=100.0)
        assert frame.shape[0] == 0 and "FOPR" in frame.columns

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"keys": "NOPE"}, "matches"),
            ({"keys": "Q*"}, "matches"),
            ({"keys": ["FOPR", "NOPE"]}, "matches"),
            ({"layout": "tall"}, "layout"),
            ({"split_keys": True}, "long"),
            ({"categorical": True}, "long"),
            ({"start": 5.0, "end": 1.0}, "start"),
            ({"backend": "arrow"}, "backend"),
        ],
    )
    def test_invalid_requests_are_rejected(
        self,
        kwargs: dict[str, bool] | dict[str, Number] | dict[str, list[str]] | dict[str, str],
        message: str,
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            as_dataframe(make_summary_report(), **kwargs)

    def test_the_method_gives_the_same_frame_as_the_function(self, backend: str) -> None:
        report = make_summary_report()
        assert as_columns(report.as_dataframe(backend=backend, layout="long")) == as_columns(
            as_dataframe(report, backend=backend, layout="long")
        )


class Constant:
    """A summary vector that always reads `value`."""

    def __init__(self, key: str, value: Number) -> None:
        self.key = key
        self.value = value

    def __call__(self, model: object, context: ScheduleContext) -> Number:
        return self.value


class Elapsed:
    """A summary vector that reads twice the elapsed time."""

    key = "TWICE"

    def __call__(self, model: object, context: ScheduleContext) -> Number:
        return 2.0 * context.time


def recorded(*entries: tuple[str, Number, Number]) -> SummaryReport:
    report = SummaryReport()
    for key, time, value in entries:
        report.record(key=key, time=time, value=value)
    return report


class TestSummaryReportRecording:
    """Records go in at strictly increasing times for each vector, and can be discarded."""

    def test_record_returns_what_it_stored(self) -> None:
        stamp = datetime.datetime(2020, 1, 2)
        record = SummaryReport().record(key="FOPR", time=1.0, value=5.0, time_step=3, date=stamp)
        assert record == SummaryRecord(key="FOPR", time=1.0, value=5.0, time_step=3, date=stamp)

    @pytest.mark.parametrize("time", [2.0, 1.0])
    def test_a_vector_cannot_be_recorded_at_or_before_its_latest_time(self, time: Number) -> None:
        report = recorded(("FOPR", 2.0, 1.0))
        with pytest.raises(SummaryError, match="strictly increasing"):
            report.record(key="FOPR", time=time, value=9.0)
        assert len(report) == 1

    def test_different_vectors_may_share_a_time(self) -> None:
        report = recorded(("FOPR", 1.0, 1.0), ("FWPR", 1.0, 2.0))
        assert len(report) == 2

    def test_discard_after_removes_later_records_of_every_vector(self) -> None:
        report = recorded(
            ("FOPR", 1.0, 1.0), ("FOPR", 2.0, 2.0), ("FOPR", 3.0, 3.0), ("FWPR", 3.0, 9.0)
        )
        assert report.discard_after(time=2.0) == 2
        assert [record.time for record in report] == [1.0, 2.0]
        assert "FWPR" not in report

    def test_a_record_at_exactly_the_cutoff_is_kept(self) -> None:
        report = recorded(("FOPR", 1.0, 1.0), ("FOPR", 2.0, 2.0))
        assert report.discard_after(time=2.0) == 0
        assert len(report) == 2

    def test_a_discarded_time_can_be_recorded_again(self) -> None:
        report = recorded(("FOPR", 1.0, 1.0), ("FOPR", 2.0, 2.0))
        report.discard_after(time=1.0)
        report.record(key="FOPR", time=2.0, value=8.0)
        assert report.series("FOPR")[1].tolist() == [1.0, 8.0]

    def test_discarding_refreshes_a_series_that_was_already_read(self) -> None:
        report = recorded(("FOPR", 1.0, 1.0), ("FOPR", 2.0, 2.0))
        report.series("FOPR")
        report.discard_after(time=1.0)
        assert report.series("FOPR")[0].tolist() == [1.0]


class TestSummaryReportQueries:
    """A report answers questions about each vector from its own records."""

    @pytest.fixture
    def report(self) -> SummaryReport:
        return recorded(
            ("FOPR", 1.0, 10.0),
            ("WBHP:P1", 1.0, 3000.0),
            ("FOPR", 2.0, 20.0),
            ("FOPR", 4.0, 40.0),
        )

    def test_keys_are_the_distinct_vectors(self, report: SummaryReport) -> None:
        assert report.keys() == frozenset({"FOPR", "WBHP:P1"})

    def test_count_is_per_vector(self, report: SummaryReport) -> None:
        assert (report.count("FOPR"), report.count("WBHP:P1"), report.count("NONE")) == (3, 1, 0)

    def test_get_returns_a_vectors_records_in_order(self, report: SummaryReport) -> None:
        assert [record.value for record in report.get("FOPR")] == [10.0, 20.0, 40.0]
        assert report.get("NONE") == []

    def test_series_gives_double_precision_times_and_values(self, report: SummaryReport) -> None:
        times, values = report.series("FOPR")
        assert times.tolist() == [1.0, 2.0, 4.0]
        assert values.tolist() == [10.0, 20.0, 40.0]
        assert times.dtype == values.dtype == np.float64

    def test_series_of_an_unrecorded_vector_is_empty(self, report: SummaryReport) -> None:
        times, values = report.series("NONE")
        assert times.size == values.size == 0

    def test_series_is_reused_until_the_vector_gains_a_record(self, report: SummaryReport) -> None:
        first = report.series("FOPR")
        assert report.series("FOPR")[0] is first[0]
        report.record(key="FOPR", time=5.0, value=50.0)
        assert report.series("FOPR")[1].tolist() == [10.0, 20.0, 40.0, 50.0]

    def test_last_is_the_latest_record(self, report: SummaryReport) -> None:
        last = report.last("FOPR")
        assert last is not None
        assert (last.time, last.value) == (4.0, 40.0)
        assert report.last("NONE") is None

    @pytest.mark.parametrize(
        ("time", "expected"),
        [
            (0.5, None),
            (1.0, 10.0),
            (1.9, 10.0),
            (2.0, 20.0),
            (3.0, 20.0),
            (4.0, 40.0),
            (99.0, 40.0),
        ],
    )
    def test_at_is_the_latest_record_at_or_before_the_time(
        self, report: SummaryReport, time: Number, expected: Number | None
    ) -> None:
        found = report.at("FOPR", time=time)
        assert (found.value if found else None) == expected

    def test_at_for_an_unrecorded_vector_is_none(self, report: SummaryReport) -> None:
        assert report.at("NONE", time=1.0) is None

    def test_between_is_inclusive_at_both_ends(self, report: SummaryReport) -> None:
        times, values = report.between("FOPR", start=2.0, end=4.0)
        assert times.tolist() == [2.0, 4.0]
        assert values.tolist() == [20.0, 40.0]

    def test_between_an_empty_window_is_empty(self, report: SummaryReport) -> None:
        assert report.between("FOPR", start=2.5, end=3.5)[0].size == 0

    def test_membership_is_by_vector_key(self, report: SummaryReport) -> None:
        assert "FOPR" in report
        assert "NONE" not in report
        assert 3 not in report

    def test_the_records_view_cannot_be_added_to(self, report: SummaryReport) -> None:
        with pytest.raises(AttributeError):
            report.records.append(SummaryRecord(key="NEW", time=1.0, value=1.0))  # type: ignore[attr-defined]

    def test_it_survives_a_dump_and_load(self, report: SummaryReport) -> None:
        restored = SummaryReport.load(report.dump())
        assert restored.records == report.records
        assert restored.series("FOPR")[1].tolist() == [10.0, 20.0, 40.0]


class TestRecordSummary:
    """The action reads each vector and records it under the vector's own key."""

    def context(self, report: object, **fields: object) -> ScheduleContext:
        return ScheduleContext(time=10.0, time_step=4, extra={"summary_report": report}, **fields)

    def test_records_every_quantity_at_the_context_time(self) -> None:
        report = SummaryReport()
        action = RecordSummary(quantities=[Constant("FOPR", 5.0), Elapsed()])
        action(None, self.context(report))
        assert [(r.key, r.time, r.value, r.time_step) for r in report] == [
            ("FOPR", 10.0, 5.0, 4),
            ("TWICE", 10.0, 20.0, 4),
        ]

    def test_returns_the_model_it_was_given(self) -> None:
        model = types.SimpleNamespace()
        action = RecordSummary(quantities=[Constant("FOPR", 5.0)])
        assert action(model, self.context(SummaryReport())) is model

    def test_dates_are_recorded_only_when_the_run_has_a_start_date(self) -> None:
        report = SummaryReport()
        action = RecordSummary(quantities=[Constant("FOPR", 5.0)])
        action(None, self.context(report))
        action(
            None,
            ScheduleContext(
                time=11.0,
                extra={"summary_report": report},
                start_date=datetime.datetime(2020, 1, 1),
                unit_system=UnitSystem.FIELD,
            ),
        )
        assert [record.date for record in report] == [None, datetime.datetime(2020, 1, 12)]

    @pytest.mark.parametrize("report", [None, {}, "report"], ids=["none", "dict", "str"])
    def test_a_missing_or_wrong_report_is_an_error(self, report: object) -> None:
        action = RecordSummary(quantities=[Constant("FOPR", 5.0)])
        with pytest.raises(SummaryError, match="summary_report"):
            action(None, self.context(report))

    def test_a_context_without_the_report_is_an_error(self) -> None:
        action = RecordSummary(quantities=[Constant("FOPR", 5.0)])
        with pytest.raises(SummaryError, match="summary_report"):
            action(None, ScheduleContext(time=1.0))


class TestGetWorkspace:
    """The workspace comes out of the context, and anything else is an error."""

    @pytest.mark.parametrize("extra", [{}, {"workspace": "no"}], ids=["missing", "wrong-type"])
    def test_a_missing_or_wrong_workspace_is_an_error(self, extra: dict[str, object]) -> None:
        with pytest.raises(SummaryError, match="workspace"):
            get_workspace(context=ScheduleContext(time=1.0, extra=extra))


class TestRecordSummaryIsAllOrNothing:
    def context(self, report: object) -> ScheduleContext:
        return ScheduleContext(time=10.0, time_step=4, extra={"summary_report": report})

    def test_a_vector_listed_twice_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="more than once"):
            RecordSummary(quantities=[Constant("FOPR", 1.0), Constant("FOPR", 2.0)])

    def test_a_vector_that_fails_leaves_nothing_recorded(self) -> None:
        class Failing:
            key = "BAD"

            def __call__(self, model: object, context: ScheduleContext) -> Number:
                raise RuntimeError("cannot read")

        report = SummaryReport()
        action = RecordSummary(quantities=[Constant("FOPR", 1.0), Failing()])
        with pytest.raises(RuntimeError):
            action(None, self.context(report))
        assert len(report) == 0


class TestSelectSummaryKeys:
    def test_a_key_with_pattern_characters_is_found_by_its_own_name(self) -> None:
        report = SummaryReport()
        report.record(key="WBHP:PROD[1]", time=1.0, value=1.0)
        assert select_summary_keys(report, "WBHP:PROD[1]") == ["WBHP:PROD[1]"]

    def test_a_pattern_still_matches_several_keys(self) -> None:
        report = SummaryReport()
        for key in ("WBHP:A", "WBHP:B", "FOPR"):
            report.record(key=key, time=1.0, value=1.0)
        assert select_summary_keys(report, "WBHP:*") == ["WBHP:A", "WBHP:B"]


class TestBuildSummaryItems:
    """One item per report time, all recording the same vectors."""

    def test_builds_one_time_item_per_report_time(self) -> None:
        items = build_summary_items([Constant("FOPR", 1.0)], report_times=[10.0, 20.0])
        assert [item.name for item in items] == ["summary@10.0", "summary@20.0"]
        assert [item.event.at for item in items] == [10.0, 20.0]
        assert items[0].action is items[1].action

    def test_report_times_at_or_before_the_compile_point_are_dropped(self) -> None:
        items = build_summary_items(
            [Constant("FOPR", 1.0)], report_times=[0.0, 10.0, 20.0], compiled_at=10.0
        )
        assert [item.event.at for item in items] == [20.0]

    def test_the_time_factor_converts_the_event_time_but_not_the_name(self) -> None:
        items = build_summary_items([Constant("FOPR", 1.0)], report_times=[2.0], time_factor=365.0)
        assert (items[0].event.at, items[0].name) == (730.0, "summary@2.0")

    def test_no_vectors_means_no_items(self) -> None:
        assert build_summary_items([], report_times=[10.0]) == []


class TestBuildSummarySchedule:
    """A deck's report times become the schedule's recording times, in the schedule's units."""

    def deck(self, unit_system: UnitSystem) -> types.SimpleNamespace:
        return types.SimpleNamespace(unit_system=unit_system, report_times=[30.0, 60.0])

    def test_records_at_each_report_time(self) -> None:
        schedule = build_summary_schedule(
            [Constant("FOPR", 1.0)], deck_file=self.deck(UnitSystem.FIELD)
        )
        assert [item.event.at for item in schedule] == [30.0, 60.0]

    def test_the_schedule_unit_system_converts_the_times(self) -> None:
        field = build_summary_schedule(
            [Constant("FOPR", 1.0)],
            deck_file=self.deck(UnitSystem.FIELD),
            unit_system=UnitSystem.METRIC,
        )
        assert [item.event.at for item in field] == pytest.approx([30.0, 60.0])

    def test_only_times_after_the_compile_point_are_recorded(self) -> None:
        schedule = build_summary_schedule(
            [Constant("FOPR", 1.0)], deck_file=self.deck(UnitSystem.FIELD), compiled_at=30.0
        )
        assert [item.event.at for item in schedule] == [60.0]

    def test_running_the_schedule_records_the_vectors(self) -> None:
        schedule = build_summary_schedule(
            [Constant("FOPR", 5.0)], deck_file=self.deck(UnitSystem.FIELD)
        )
        report = SummaryReport()
        schedule.advance(None, time=45.0, previous_time=0.0, extra={"summary_report": report})
        assert [(r.key, r.value) for r in report] == [("FOPR", 5.0)]


class TestRecordEvery:
    """Records at a fixed cadence."""

    def test_records_at_each_interval(self) -> None:
        plan = Schedule(items=[record_every(every=10.0, quantities=[Elapsed()])])
        report = SummaryReport()
        previous: Number | None = 0.0
        for time in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
            plan.advance(
                None,
                time=time,
                previous_time=previous,
                extra={"summary_report": report},
                firings=Firings(),
            )
            previous = time
        assert report.series("TWICE")[0].tolist() == [10.0, 20.0, 30.0]

    def test_the_default_name_lists_the_vectors(self) -> None:
        item = record_every(every=10.0, quantities=[Constant("FOPR", 1.0), Constant("FWPR", 1.0)])
        assert "FOPR,FWPR" in item.name

    def test_max_firings_caps_the_number_of_records(self) -> None:
        item = record_every(every=1.0, quantities=[Elapsed()], max_firings=2)
        assert item.max_firings == 2


class TestRecordAt:
    """Records once, at a time or a time step."""

    def test_at_a_time(self) -> None:
        item = record_at(quantities=[Constant("FOPR", 1.0)], time=50.0)
        assert item.event.at == 50.0

    def test_at_a_time_step(self) -> None:
        item = record_at(quantities=[Constant("FOPR", 1.0)], time_step=7)
        assert item.event.at == 7

    def test_a_time_step_event_fires_on_that_step(self) -> None:
        item = record_at(quantities=[Elapsed()], time_step=7)
        report = SummaryReport()
        context = ScheduleContext(
            time=3.0,
            time_step=7,
            previous_time_step=6,
            extra={"summary_report": report},
        )
        assert item.event(None, context)
        item.action(None, context)
        assert report.count("TWICE") == 1

    @pytest.mark.parametrize("given", [{}, {"time": 1.0, "time_step": 2}], ids=["neither", "both"])
    def test_exactly_one_of_time_or_time_step_is_required(self, given: dict[str, Number]) -> None:
        with pytest.raises(ValidationError, match="exactly one"):
            record_at(quantities=[Constant("FOPR", 1.0)], **given)

    def test_a_custom_name_is_kept(self) -> None:
        assert record_at(quantities=[Elapsed()], time=1.0, name="mine").name == "mine"


class TestSharedValues:
    """Vectors recorded together compute a shared value once, and no longer than the call."""

    class Reader:
        def __init__(self, key: str, calls: list[int]) -> None:
            self.key = key
            self.calls = calls

        def __call__(self, model: object, context: ScheduleContext) -> Number:
            def compute() -> int:
                self.calls.append(1)
                return len(self.calls)

            return get_shared_value(context=context, key="volume", compute=compute)

    def test_vectors_of_one_call_compute_it_once(self) -> None:
        calls: list[int] = []
        report = SummaryReport()
        action = RecordSummary(quantities=[self.Reader("A", calls), self.Reader("B", calls)])
        action(None, ScheduleContext(time=1.0, extra={"summary_report": report}))
        assert len(calls) == 1
        assert [record.value for record in report] == [1, 1]

    def test_the_next_call_computes_it_again(self) -> None:
        calls: list[int] = []
        report = SummaryReport()
        action = RecordSummary(quantities=[self.Reader("A", calls)])
        for time in (1.0, 2.0):
            action(None, ScheduleContext(time=time, extra={"summary_report": report}))
        assert [record.value for record in report] == [1, 2]

    def test_outside_a_recording_call_nothing_is_shared(self) -> None:
        calls: list[int] = []
        reader = self.Reader("A", calls)
        context = ScheduleContext(time=1.0)
        assert [reader(None, context), reader(None, context)] == [1, 2]


def stamp(day: int) -> datetime.datetime:
    return datetime.datetime(2020, 1, 1) + datetime.timedelta(days=day)


class TestSummaryReportRecordAll:
    """Recording a set of vectors together gives what recording them one by one gives."""

    KEYS: typing.ClassVar[list[str]] = ["FOPR", "WBHP:P1", "WWCT:P1"]

    def test_a_set_matches_the_same_values_recorded_one_by_one(self) -> None:
        together, apart = SummaryReport(), SummaryReport()
        for step, time in enumerate([1.0, 2.5, 4.0]):
            values = [10.0 * step, 3000.0 - step, 0.1 * step]
            together.record_all(
                keys=self.KEYS, values=values, time=time, time_step=step, date=stamp(step)
            )
            for key, value in zip(self.KEYS, values, strict=True):
                apart.record(key=key, time=time, value=value, time_step=step, date=stamp(step))
        assert together.records == apart.records
        assert together == apart
        for key in self.KEYS:
            assert together.series(key)[1].tolist() == apart.series(key)[1].tolist()

    def test_a_rejected_set_records_nothing(self) -> None:
        report = recorded(("WBHP:P1", 2.0, 1.0))
        with pytest.raises(SummaryError, match="strictly increasing"):
            report.record_all(keys=self.KEYS, values=[1.0, 2.0, 3.0], time=2.0)
        assert len(report) == 1
        assert report.keys() == frozenset({"WBHP:P1"})

    @pytest.mark.parametrize(
        ("keys", "values"),
        [(["A", "A"], [1.0, 2.0]), (["A", "B"], [1.0]), (["A", "B"], [1.0, None])],
        ids=["repeated-key", "too-few-values", "non-numeric-value"],
    )
    def test_a_set_that_is_not_valid_records_nothing(
        self, keys: list[str], values: list[typing.Any]
    ) -> None:
        report = SummaryReport()
        with pytest.raises((SummaryError, TypeError)):
            report.record_all(keys=keys, values=values, time=1.0)
        assert len(report) == 0

    def test_sets_and_single_records_interleave_in_recording_order(self) -> None:
        report = SummaryReport()
        report.record_all(keys=["A", "B"], values=[1.0, 2.0], time=1.0)
        report.record(key="C", time=1.0, value=3.0)
        report.record_all(keys=["B", "A"], values=[4.0, 5.0], time=2.0)
        assert [(r.key, r.time, r.value) for r in report] == [
            ("A", 1.0, 1.0),
            ("B", 1.0, 2.0),
            ("C", 1.0, 3.0),
            ("B", 2.0, 4.0),
            ("A", 2.0, 5.0),
        ]
        assert report.records[3].key == "B"
        assert report.records[-1].value == 5.0
        assert [r.value for r in report.records[1:4]] == [2.0, 3.0, 4.0]


class TestSummaryReportDiscardThenRecord:
    """Records can be redone after `discard_after`."""

    def test_discarding_then_recording_again_keeps_every_query_right(self) -> None:
        report = SummaryReport()
        for step in range(4):
            report.record_all(
                keys=["A", "B"],
                values=[float(step), 10.0 * step],
                time=float(step + 1),
                time_step=step,
                date=stamp(step),
            )
        report.record(key="C", time=2.0, value=7.0)
        assert report.discard_after(time=2.0) == 4
        report.record_all(keys=["B", "A"], values=[-1.0, -2.0], time=2.5, time_step=9)
        assert [(r.key, r.time, r.value, r.time_step) for r in report] == [
            ("A", 1.0, 0.0, 0),
            ("B", 1.0, 0.0, 0),
            ("A", 2.0, 1.0, 1),
            ("B", 2.0, 10.0, 1),
            ("C", 2.0, 7.0, None),
            ("B", 2.5, -1.0, 9),
            ("A", 2.5, -2.0, 9),
        ]
        assert report.series("B")[1].tolist() == [0.0, 10.0, -1.0]
        assert report.at("A", time=3.0).value == -2.0  # type: ignore[union-attr]

    def test_a_vector_with_no_records_left_is_forgotten(self) -> None:
        report = recorded(("A", 1.0, 1.0), ("B", 3.0, 2.0))
        report.discard_after(time=2.0)
        assert report.keys() == frozenset({"A"})
        assert "B" not in report


class TestSummaryReportStorage:
    """A report keeps what it was given and gives it back, whole or in pieces."""

    def make(self) -> SummaryReport:
        report = make_summary_report()
        report.record(key="NAN", time=1.0, value=float("nan"))
        return report

    def test_a_dump_and_load_restores_every_record(self) -> None:
        report = self.make()
        restored = SummaryReport.load(report.dump())
        assert restored == report
        assert [(r.key, r.time_step, r.date) for r in restored] == [
            (r.key, r.time_step, r.date) for r in report
        ]
        assert np.isnan(restored.series("NAN")[1][0])

    def test_a_pickle_restores_every_record_and_keeps_recording(self) -> None:
        report = self.make()
        report.series("FOPR")
        restored = pickle.loads(pickle.dumps(report))
        assert restored == report
        restored.record(key="FOPR", time=9.0, value=1.0)
        assert restored.series("FOPR")[0].tolist() == [1.0, 2.0, 3.0, 9.0]

    def test_a_series_stays_valid_while_the_report_grows(self) -> None:
        report = recorded(("A", 1.0, 1.0))
        times, values = report.series("A")
        report.record(key="A", time=2.0, value=2.0)
        assert times.tolist() == [1.0] and values.tolist() == [1.0]
        assert report.series("A")[0].tolist() == [1.0, 2.0]

    def test_values_read_back_as_doubles(self) -> None:
        report = recorded(("NEWTON", 1.0, 3))
        record = report.records[0]
        assert record.value == 3.0 and type(record.value) is float

    def test_the_records_view_compares_with_a_list(self) -> None:
        assert SummaryReport().records == []
        report = recorded(("A", 1.0, 1.0))
        assert report.records == [SummaryRecord(key="A", time=1.0, value=1.0)]
        assert report.records != []

    def test_a_dump_in_another_format_is_refused(self) -> None:
        dumped = self.make().dump()
        dumped["format"] = 1
        with pytest.raises(DeserializationError):
            SummaryReport.load(dumped)

    def test_a_record_costs_a_few_bytes_not_an_object(self) -> None:
        report = SummaryReport()
        for step in range(200):
            report.record_all(
                keys=[f"V{n}" for n in range(50)],
                values=[1.0] * 50,
                time=float(step + 1),
                time_step=step,
            )
        stored = sum(
            column.buffer_info()[1] * column.itemsize
            for column in [*report.key_values, *report.key_moments, report.sequence]
        )
        assert stored / len(report) <= 16.0


class TestTimeStepColumn:
    """The `time_step` column is an integer column, with a missing value only where a row has no step."""

    def test_rows_that_all_have_a_step_keep_the_plain_integer_type(self, backend: str) -> None:
        report = SummaryReport()
        for step in range(3):
            report.record(key="A", time=float(step), value=1.0, time_step=step)
        for layout in ("wide", "long"):
            frame = as_dataframe(report, backend=backend, layout=layout)
            assert str(frame["time_step"].dtype).lower() == "int64"
            assert as_columns(frame)["time_step"] == [0, 1, 2]

    def test_a_row_without_a_step_is_missing_and_the_others_keep_theirs(
        self, backend: str
    ) -> None:
        report = SummaryReport()
        report.record(key="A", time=0.0, value=1.0, time_step=4)
        report.record(key="A", time=1.0, value=2.0)
        frame = as_dataframe(report, backend=backend, layout="long")
        assert as_columns(frame)["time_step"] == [4, None]


class TestEmptyReport:
    """A report with nothing in it gives the columns of a full one, with the types they would have."""

    @pytest.mark.parametrize(
        "layout, columns", [("wide", ["time"]), ("long", ["key", "time", "value"])]
    )
    def test_it_has_no_rows_and_its_columns(
        self, backend: str, layout: str, columns: list[str]
    ) -> None:
        frame = as_dataframe(SummaryReport(), backend=backend, layout=layout)
        assert (frame.shape[0], list(frame.columns)) == (0, columns)

    def test_the_key_column_is_text_not_floats(self, backend: str) -> None:
        frame = as_dataframe(SummaryReport(), backend=backend, layout="long")
        assert str(frame["key"].dtype) in {"object", "String"}


class TestFromColumns:
    """A report built from whole columns holds the same as one built by recording."""

    def test_a_report_from_columns_equals_the_report_recorded_value_by_value(self) -> None:
        recorded = SummaryReport()
        for time, row in ((1.0, (10.0, 1.0)), (2.0, (20.0, np.nan))):
            recorded.record_all(keys=["FOPR", "FWCT"], values=list(row), time=time)
        built = SummaryReport.from_columns(
            keys=["FOPR", "FWCT"],
            times=np.array([1.0, 2.0]),
            values=np.array([[10.0, 1.0], [20.0, np.nan]]),
        )
        for key in ("FOPR", "FWCT"):
            assert built.series(key)[0].tolist() == recorded.series(key)[0].tolist()
            assert np.array_equal(built.series(key)[1], recorded.series(key)[1], equal_nan=True)
        assert len(built) == len(recorded)

    def test_times_that_do_not_rise_are_refused(self) -> None:
        with pytest.raises(SummaryError, match="strictly increase"):
            SummaryReport.from_columns(
                keys=["FOPR"], times=np.array([2.0, 1.0]), values=np.zeros((2, 1))
            )
