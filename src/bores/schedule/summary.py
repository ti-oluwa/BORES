"""
Summary-vector recording API.

A summary vector (its deck mnemonic: `FOPR`, `WBHP`, `WWCT`, and so on) is
just another thing a schedule can read at a point in time. It fires on the
same `Event`s as any other scheduled item, and the values it reads are recorded in
a `SummaryReport` rather than mutating the model.

`Summary` is the read-only counterpart to `Action`. An `Action` changes the model
an `Event` fires against; a `Summary` reports on it instead, via `RecordSummary`,
an `Action` that evaluates one or more `Summary` quantities and records what they
return in a `SummaryReport`.
"""

import array
import collections
import collections.abc
import datetime
import fnmatch
import math
import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.dataframes import (
    AnyDataFrame,
    Backend,
    Column,
    build_dataframe,
    resolve_backend,
    resolve_backend_name,
)
from bores.errors import SummaryError, ValidationError
from bores.schedule.base import (
    Action,
    ModelT,
    ModelTcon,
    Schedule,
    ScheduleContext,
    ScheduleItem,
)
from bores.schedule.changes import is_logging_changes, list_names, log_change, time_label
from bores.schedule.events import IntervalEvent, TimeEvent, TimeStepEvent
from bores.serde.base import Serializable
from bores.serde.stores.base import StoreSerializable
from bores.serde.utils import deserialize_ndarray, dump_ndarray
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
    UnitSystem,
)
from bores.units import get_conversion_factors, get_current_date

if typing.TYPE_CHECKING:
    import pandas as pd  # type: ignore[import]
    import polars as pl  # type: ignore[import]

    from bores.deck.file import DeckFile
    from bores.simulation.case.workspace import SimulationWorkspace

__all__ = [
    "EveryStep",
    "RecordSummary",
    "Summary",
    "SummaryRecord",
    "SummaryReport",
    "TrackSummary",
    "as_dataframe",
    "build_summary_items",
    "build_summary_schedule",
    "get_shared_value",
    "get_workspace",
    "record_at",
    "record_every",
]

SummaryLayout = typing.Literal["wide", "long"]
"""How `as_dataframe` lays a `SummaryReport` out: one column for each vector, or one row for each record."""


@typing.runtime_checkable
class Summary(typing.Protocol[ModelTcon]):
    """
    A summary vector.

    Any callable matching this signature, with a `key` attribute, satisfies it.
    """

    @property
    def key(self) -> str:
        """
        This vector's identifier in a `SummaryReport`, in its deck
        `MNEMONIC` or `MNEMONIC:QUALIFIER` form (`"FOPR"`, `"WBHP:PROD1"`).
        """
        ...

    def __call__(self, model: ModelTcon, context: ScheduleContext) -> Number:
        """
        Reads this vector's current value.

        :param model: The model being scheduled against.
        :param context: The current moment's context.
        :returns: This vector's value at `context.time`.
        """
        ...


@attrs.frozen(kw_only=True, slots=True)
class SummaryRecord(Serializable):
    """One recorded value of one summary vector, at one point in time."""

    key: str
    """The vector this value belongs to, e.g. `"FOPR"` or `"WBHP:PROD1"`."""

    time: Number
    """Elapsed time this value was recorded at, in the run's unit system."""

    value: Number
    """The vector's value at `time`."""

    time_step: Integer | None = None
    """The time-step index this value was recorded at, if tracked."""

    date: datetime.datetime | None = None
    """The calendar date this value was recorded at, if tracked."""


NO_TIME_STEP = int(np.iinfo(np.int64).min)
"""Stands in for a missing time-step index in the report's integer columns."""

REPORT_FORMAT = 2
"""Version of the flat-array layout `SummaryReport.dump` writes."""

PICKLED_FIELDS = (
    "key_names",
    "key_ids",
    "key_values",
    "key_moments",
    "sequence",
    "moment_times",
    "moment_steps",
    "moment_dates",
    "run_memory",
)
"""The fields a pickle keeps. The caches are rebuilt on demand."""


def to_array(typecode: str, values: typing.Any) -> array.array:
    """
    Builds an `array.array` from the bytes of a NumPy array.

    :param typecode: The `array` type code, matching the NumPy dtype of `values`.
    :param values: A NumPy array of the matching dtype.
    :returns: A new array holding the same values.
    """
    column = array.array(typecode)
    column.frombytes(np.ascontiguousarray(values).tobytes())
    return column


class SummaryRecords(collections.abc.Sequence):
    """
    A read-only view of a report's records, in recording order.

    Each `SummaryRecord` is built when asked for, since the report keeps its values in columns.
    Add to a report with `SummaryReport.record`, not through this view.
    """

    __slots__ = ("report",)

    def __init__(self, report: "SummaryReport") -> None:
        self.report = report

    def __len__(self) -> int:
        return len(self.report.sequence)

    @typing.overload
    def __getitem__(self, index: int, /) -> SummaryRecord: ...
    @typing.overload
    def __getitem__(self, index: slice, /) -> list[SummaryRecord]: ...
    def __getitem__(self, index: int | slice, /) -> SummaryRecord | list[SummaryRecord]:  # type: ignore[override]
        report = self.report
        size = len(report.sequence)
        if isinstance(index, slice):
            return [report.record_at_position(i) for i in range(*index.indices(size))]

        position = index + size if index < 0 else index
        if not 0 <= position < size:
            raise IndexError("SummaryRecords index out of range")
        return report.record_at_position(position)

    def __iter__(self) -> typing.Iterator[SummaryRecord]:
        return self.report.iter_records()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (SummaryRecords, list, tuple)):
            return NotImplemented
        if len(self) != len(other):
            return False
        return all(mine == theirs for mine, theirs in zip(self, other, strict=True))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"SummaryRecords(n={len(self)})"


@attrs.define(kw_only=True, slots=True, eq=False)
class SummaryReport(StoreSerializable):
    """
    A run's recorded summary vectors, in the order they were recorded.

    Mutable and append-only. Built empty and handed to a run through
    `ScheduleContext.extra["summary_report"]`.

    Each vector's values must be recorded at strictly increasing times, since `at` and
    `between` search them by time. Recording a vector at or before the time of its latest
    record is an error, which also catches a report time recorded twice, for example by two
    items that record the same vector at the same time. To redo part of a run, such as after
    a restart or a rejected step, first remove the records that no longer apply with
    `discard_after`.

    The values are kept in columns, not as one object for each record. Each vector has an array
    of values and an array that says which moment each was recorded at. A moment (a time, a
    time-step index and a date) is stored once and shared by the vectors recorded together,
    which makes a record about 16 bytes where an object would take a few hundred. `records`
    builds `SummaryRecord` objects on demand and is read-only: add with `record` or
    `record_all`.

    NOTE: Values are kept in double precision, so an integer value reads back as a
    float.
    """

    key_names: list[str] = attrs.field(init=False, factory=list, repr=False)
    """Every recorded vector's key, in the order each was first recorded. The position is the vector's id."""

    key_ids: dict[str, int] = attrs.field(init=False, factory=dict, repr=False)
    """The id of each vector key."""

    key_values: list[array.array] = attrs.field(init=False, factory=list, repr=False)
    """For each vector id, its values in recording order, as doubles."""

    key_moments: list[array.array] = attrs.field(init=False, factory=list, repr=False)
    """For each vector id, the moment each of its values was recorded at, as 32-bit integers."""

    sequence: array.array = attrs.field(init=False, factory=lambda: array.array("i"), repr=False)
    """The vector id of every record, in recording order."""

    moment_times: array.array = attrs.field(
        init=False, factory=lambda: array.array("d"), repr=False
    )
    """The elapsed time of each moment."""

    moment_steps: array.array = attrs.field(
        init=False, factory=lambda: array.array("q"), repr=False
    )
    """The time-step index of each moment, `NO_TIME_STEP` where none was tracked."""

    moment_dates: list[datetime.datetime | None] = attrs.field(
        init=False, factory=list, repr=False
    )
    """The calendar date of each moment, `None` where none was tracked."""

    run_memory: dict[typing.Hashable, dict[str, Number]] = attrs.field(
        init=False, factory=dict, repr=False
    )
    """What summary vectors keep from one call to the next in this run, by their key."""

    run_cache: dict[typing.Hashable, typing.Any] = attrs.field(
        init=False, factory=dict, repr=False
    )
    """Values that summary vectors work out once for the run and reuse. Not pickled or dumped."""

    series_cache: dict[str, tuple[int, NumberArray[OneDimension], NumberArray[OneDimension]]] = (
        attrs.field(init=False, factory=dict, repr=False)
    )
    """Each vector's last built `(record_count, times, values)`, reused while no new record arrives."""

    moment_cache: tuple[int, NumberArray[OneDimension], IntArray[OneDimension]] | None = (
        attrs.field(init=False, default=None, repr=False)
    )
    """The moments' times and steps as arrays, with the number of moments they cover."""

    grouping_cache: tuple[int, IntArray[OneDimension], IntArray[OneDimension]] | None = (
        attrs.field(init=False, default=None, repr=False)
    )
    """For the number of records counted, their positions grouped by vector and where each group starts."""

    def __getstate__(self) -> dict[str, typing.Any]:
        return {name: getattr(self, name) for name in PICKLED_FIELDS}

    def __setstate__(self, state: dict[str, typing.Any]) -> None:
        for name in PICKLED_FIELDS:
            setattr(self, name, state[name])
        self.series_cache = {}
        self.run_cache = {}
        self.moment_cache = None
        self.grouping_cache = None

    @property
    def records(self) -> SummaryRecords:
        """Every value recorded so far, across every vector, in recording order. Read-only."""
        return SummaryRecords(self)

    def record_all(
        self,
        *,
        keys: typing.Sequence[str],
        values: typing.Sequence[Number],
        time: Number,
        time_step: Integer | None = None,
        date: datetime.datetime | None = None,
    ) -> None:
        """
        Appends one value for each of several vectors, all at the same moment.

        Every key is checked before anything is written, so a set that fails records nothing.

        :param keys: The vectors, each at most once.
        :param values: The value of each vector at `time`, in the order of `keys`.
        :param time: Elapsed time the values were recorded at.
        :param time_step: The time-step index the values were recorded at, if tracked.
        :param date: The calendar date the values were recorded at, if tracked.
        :raises SummaryError: If a key is repeated, a key already has a record at `time` or
            later, or `keys` and `values` differ in length.
        """
        if len(keys) != len(values):
            raise SummaryError(
                f"Got {len(keys)} keys and {len(values)} values to record. Give one value for "
                "each key."
            )
        floats = [float(value) for value in values]
        if len(set(keys)) != len(keys):
            repeated = sorted(key for key, count in collections.Counter(keys).items() if count > 1)
            raise SummaryError(
                f"Cannot record {repeated} more than once at time {time}. Give each key once."
            )
        for key in keys:
            self.check_increasing(key=key, time=time)

        moment = self.moment_for(time=time, time_step=time_step, date=date)
        for key, value in zip(keys, floats, strict=True):
            self.append_value(key=key, value=value, moment=moment)

    def record(
        self,
        *,
        key: str,
        time: Number,
        value: Number,
        time_step: Integer | None = None,
        date: datetime.datetime | None = None,
    ) -> SummaryRecord:
        """
        Appends one value to the ledger.

        :param key: The vector this value belongs to.
        :param time: Elapsed time this value was recorded at.
        :param value: The vector's value at `time`.
        :param time_step: The time-step index this value was recorded at, if tracked.
        :param date: The calendar date this value was recorded at, if tracked.
        :returns: The `SummaryRecord` that was appended.
        :raises SummaryError: If `key` already has a record at `time` or later.
        """
        floated = float(value)
        self.check_increasing(key=key, time=time)
        moment = self.moment_for(time=time, time_step=time_step, date=date)
        self.append_value(key=key, value=floated, moment=moment)
        return self.record_at_position(len(self.sequence) - 1)

    def check_increasing(self, *, key: str, time: Number) -> None:
        """
        Checks that a vector has no record at `time` or later.

        :param key: The vector.
        :param time: The time about to be recorded.
        :raises SummaryError: If the vector already has a record at `time` or later.
        """
        kid = self.key_ids.get(key)
        if kid is None:
            return
        moments = self.key_moments[kid]
        if not moments:
            return
        previous = self.moment_times[moments[-1]]
        if time <= previous:
            raise SummaryError(
                f"Cannot record {key!r} at time {time}: it already has a record at time "
                f"{previous}. A vector's records must be at strictly increasing times. "
                "Use `discard_after` to remove records before recording them again."
            )

    def moment_for(
        self, *, time: Number, time_step: Integer | None, date: datetime.datetime | None
    ) -> int:
        """
        Finds the moment to record at: the latest one if it is the same, a new one if not.

        :param time: Elapsed time.
        :param time_step: The time-step index, if tracked.
        :param date: The calendar date, if tracked.
        :returns: The moment's index.
        """
        step = NO_TIME_STEP if time_step is None else int(time_step)
        times = self.moment_times
        last = len(times) - 1
        if (
            last >= 0
            and times[last] == time
            and self.moment_steps[last] == step
            and self.moment_dates[last] == date
        ):
            return last
        times.append(time)
        self.moment_steps.append(step)
        self.moment_dates.append(date)
        return last + 1

    def append_value(self, *, key: str, value: float, moment: int) -> None:
        """
        Appends one value of a vector at a moment, without checking the time.

        :param key: The vector.
        :param value: The value.
        :param moment: The moment's index.
        """
        kid = self.key_ids.get(key)
        if kid is None:
            kid = len(self.key_names)
            self.key_ids[key] = kid
            self.key_names.append(key)
            self.key_values.append(array.array("d"))
            self.key_moments.append(array.array("i"))
        self.key_values[kid].append(value)
        self.key_moments[kid].append(moment)
        self.sequence.append(kid)

    def moment_arrays(self) -> tuple[NumberArray[OneDimension], IntArray[OneDimension]]:
        """
        Returns the times and time-step indices of every moment as arrays.

        :returns: `(times, steps)`, copies of the report's columns, so the report can keep
            growing. Do not change them.
        """
        count = len(self.moment_times)
        cached = self.moment_cache
        if cached is None or cached[0] != count:
            cached = (
                count,
                typing.cast(
                    "NumberArray[OneDimension]",
                    np.frombuffer(self.moment_times.tobytes(), dtype=np.float64),
                ),
                typing.cast(
                    "IntArray[OneDimension]",
                    np.frombuffer(self.moment_steps.tobytes(), dtype=np.int64),
                ),
            )
            self.moment_cache = cached
        return cached[1], cached[2]

    def column_arrays(self, kid: int) -> tuple[NumberArray[OneDimension], IntArray[OneDimension]]:
        """
        Returns one vector's values and moments as arrays.

        :param kid: The vector's id.
        :returns: `(values, moments)`, copies of the report's columns, so the report can keep
            growing. Do not change them.
        """
        return (
            typing.cast(
                "NumberArray[OneDimension]",
                np.frombuffer(self.key_values[kid].tobytes(), dtype=np.float64),
            ),
            typing.cast(
                "IntArray[OneDimension]",
                np.frombuffer(self.key_moments[kid].tobytes(), dtype=np.int32),
            ),
        )

    def sequence_array(self) -> IntArray[OneDimension]:
        """
        Returns the vector id of every record, in recording order, as an array.

        :returns: A copy of the report's column.
        """
        return typing.cast(
            "IntArray[OneDimension]", np.frombuffer(self.sequence.tobytes(), dtype=np.int32)
        )

    def grouping(self) -> tuple[IntArray[OneDimension], IntArray[OneDimension]]:
        """
        Groups the recording positions of the records by vector.

        :returns: `(grouped, starts)`. `grouped[starts[k]:starts[k + 1]]` are the recording
            positions of vector `k`'s records, in order.
        """
        count = len(self.sequence)
        cached = self.grouping_cache
        if cached is None or cached[0] != count:
            sequence = self.sequence_array()
            grouped = np.argsort(sequence, kind="stable")
            counts = np.bincount(sequence, minlength=len(self.key_names))
            starts = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
            cached = (
                count,
                typing.cast("IntArray[OneDimension]", grouped),
                typing.cast("IntArray[OneDimension]", starts),
            )
            self.grouping_cache = cached
        return cached[1], cached[2]

    def build_record(self, *, kid: int, index: int) -> SummaryRecord:
        """
        Builds the `SummaryRecord` of one vector's `index`-th value.

        :param kid: The vector's id.
        :param index: Which of the vector's values, counted from zero.
        :returns: The record.
        """
        moment = self.key_moments[kid][index]
        step = self.moment_steps[moment]
        return SummaryRecord(
            key=self.key_names[kid],
            time=self.moment_times[moment],
            value=self.key_values[kid][index],
            time_step=None if step == NO_TIME_STEP else step,
            date=self.moment_dates[moment],
        )

    def record_at_position(self, position: int) -> SummaryRecord:
        """
        Builds the record that was made `position`-th.

        :param position: Where in recording order, counted from zero.
        :returns: The record.
        """
        kid = self.sequence[position]
        if position == len(self.sequence) - 1:
            return self.build_record(kid=kid, index=len(self.key_values[kid]) - 1)

        grouped, starts = self.grouping()
        within = int(np.flatnonzero(grouped[starts[kid] : starts[kid + 1]] == position)[0])
        return self.build_record(kid=kid, index=within)

    def iter_records(self) -> typing.Iterator[SummaryRecord]:
        """
        Walks every record in recording order.

        :returns: An iterator of records.
        """
        seen = [0] * len(self.key_names)
        for kid in self.sequence.tolist():
            yield self.build_record(kid=kid, index=seen[kid])
            seen[kid] += 1

    def discard_after(self, *, time: Number) -> int:
        """
        Removes every record made after `time`, of every vector, so that time can be recorded
        again. Use it when a run goes back to an earlier time, such as a restart.

        :param time: Elapsed time to keep records up to. A record at exactly `time` is kept.
        :returns: How many records were removed.
        """
        total = len(self.sequence)
        if not total:
            return 0

        moment_times, moment_steps = self.moment_arrays()
        moment_kept = moment_times <= time
        grouped, starts = self.grouping()
        columns = [self.column_arrays(kid) for kid in range(len(self.key_names))]
        keep_position = np.ones(total, dtype=np.bool_)
        for kid, (_, moments) in enumerate(columns):
            keep_position[grouped[starts[kid] : starts[kid + 1]]] = moment_kept[moments]

        removed = total - int(np.count_nonzero(keep_position))
        if not removed:
            return 0

        sequence = self.sequence_array()[keep_position]
        # Vectors that lost every record go, and the rest keep the order they first appear in
        survivors, first_seen = np.unique(sequence, return_index=True)
        old_ids = survivors[np.argsort(first_seen)]
        new_ids = np.full(len(columns), -1, dtype=np.int64)
        new_ids[old_ids] = np.arange(old_ids.shape[0])

        kept_moments = [moments[moment_kept[moments]] for _, moments in columns]
        used = (
            np.unique(np.concatenate([kept_moments[int(old)] for old in old_ids]))
            if old_ids.shape[0]
            else np.empty(0, dtype=np.int32)
        )
        names = self.key_names
        dates = self.moment_dates
        self.key_names = [names[int(old)] for old in old_ids]
        self.key_ids = {name: kid for kid, name in enumerate(self.key_names)}
        self.key_values = [
            to_array("d", columns[int(old)][0][moment_kept[columns[int(old)][1]]])
            for old in old_ids
        ]
        self.key_moments = [
            to_array("i", np.searchsorted(used, kept_moments[int(old)]).astype(np.int32))
            for old in old_ids
        ]
        self.sequence = to_array("i", new_ids[sequence].astype(np.int32))
        self.moment_times = to_array("d", moment_times[used])
        self.moment_steps = to_array("q", moment_steps[used])
        self.moment_dates = [dates[int(moment)] for moment in used]
        self.series_cache.clear()
        self.moment_cache = None
        self.grouping_cache = None
        return removed

    def keys(self) -> frozenset[str]:
        """
        Returns every distinct vector key recorded so far.

        :returns: The set of recorded keys.
        """
        return frozenset(self.key_names)

    def count(self, key: str, /) -> int:
        """
        Returns how many values of this vector have been recorded.

        :param key: The vector to count.
        :returns: The number of records for `key`, `0` if never recorded.
        """
        kid = self.key_ids.get(key)
        return 0 if kid is None else len(self.key_values[kid])

    def get(self, key: str, /) -> list[SummaryRecord]:
        """
        Returns every record of this vector, in recording order.

        :param key: The vector to retrieve.
        :returns: The vector's records. Empty if `key` was never recorded.
        """
        kid = self.key_ids.get(key)
        if kid is None:
            return []
        return [
            self.build_record(kid=kid, index=index) for index in range(len(self.key_values[kid]))
        ]

    def series(self, key: str, /) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        This vector's full time series, in recording order.

        :param key: The vector to retrieve.
        :returns: `(times, values)`, each shape `(n_records_for_key,)`, always in double
            precision whatever the run's working precision, so reported values keep the precision
            they were recorded with. Both empty if `key` was never recorded. Rebuilt only when
            `key` has gained records since the last call, so treat the
            returned arrays as read-only.
        """
        kid = self.key_ids.get(key)
        if kid is None:
            empty = np.empty(0, dtype=np.float64)
            return typing.cast("NumberArray[OneDimension]", empty), typing.cast(
                "NumberArray[OneDimension]", empty.copy()
            )

        count = len(self.key_values[kid])
        cached = self.series_cache.get(key)
        if cached is not None and cached[0] == count:
            return cached[1], cached[2]

        values, moments = self.column_arrays(kid)
        times = typing.cast("NumberArray[OneDimension]", self.moment_arrays()[0][moments])
        values = typing.cast("NumberArray[OneDimension]", values.copy())
        self.series_cache[key] = (count, times, values)
        return times, values

    def last(self, key: str, /) -> SummaryRecord | None:
        """
        This vector's most recently recorded value.

        :param key: The vector to retrieve.
        :returns: The last `SummaryRecord` for `key`, or `None` if never recorded.
        """
        kid = self.key_ids.get(key)
        if kid is None or not self.key_values[kid]:
            return None
        return self.build_record(kid=kid, index=len(self.key_values[kid]) - 1)

    def at(self, key: str, /, *, time: Number) -> SummaryRecord | None:
        """
        This vector's most recent record at or before `time`.

        :param key: The vector to retrieve.
        :param time: Elapsed time to look up.
        :returns: The latest `SummaryRecord` for `key` with `record.time <= time`,
            or `None` if there is none.
        """
        kid = self.key_ids.get(key)
        if kid is None:
            return None

        moments = self.key_moments[kid]
        times = self.moment_times
        low, high = 0, len(moments)
        while low < high:
            middle = (low + high) // 2
            if times[moments[middle]] <= time:
                low = middle + 1
            else:
                high = middle

        if low == 0:
            return None
        return self.build_record(kid=kid, index=low - 1)

    def between(
        self, key: str, /, *, start: Number, end: Number
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        This vector's time series restricted to `start <= time <= end`.

        :param key: The vector to retrieve.
        :param start: Earliest elapsed time to include.
        :param end: Latest elapsed time to include.
        :returns: `(times, values)` within the window, in recording order.
        """
        times, values = self.series(key)
        mask = (times >= start) & (times <= end)
        return typing.cast("NumberArray[OneDimension]", times[mask]), typing.cast(
            "NumberArray[OneDimension]", values[mask]
        )

    def __len__(self) -> int:
        return len(self.sequence)

    def __iter__(self) -> typing.Iterator[SummaryRecord]:
        return self.iter_records()

    def __contains__(self, key: object, /) -> bool:
        return isinstance(key, str) and key in self.key_ids

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SummaryReport):
            return NotImplemented
        if self.key_names != other.key_names or self.sequence != other.sequence:
            return False
        for key in self.key_names:
            if not np.array_equal(
                self.series(key)[1], other.series(key)[1], equal_nan=True
            ) or not np.array_equal(self.series(key)[0], other.series(key)[0]):
                return False
        return all(
            a.time_step == b.time_step and a.date == b.date
            for a, b in zip(self.iter_records(), other.iter_records(), strict=True)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"SummaryReport(n_records={len(self)}, n_keys={len(self.key_names)})"

    def __dump__(self) -> dict[str, typing.Any]:
        """
        Dumps the report as a few flat arrays and the vector keys.

        :returns: The vector keys, and for every record in recording order its vector, value and
            moment, then for every moment its time, time-step index and date.
        """
        count = len(self.sequence)
        values = np.empty(count, dtype=np.float64)
        moments = np.empty(count, dtype=np.int32)
        grouped, starts = self.grouping()
        for kid in range(len(self.key_names)):
            positions = grouped[starts[kid] : starts[kid + 1]]
            values[positions], moments[positions] = self.column_arrays(kid)
        times, steps = self.moment_arrays()
        return {
            "format": REPORT_FORMAT,
            "keys": list(self.key_names),
            "key_index": dump_ndarray(self.sequence_array()),
            "values": dump_ndarray(values),
            "moment_index": dump_ndarray(moments),
            "times": dump_ndarray(times),
            "time_steps": dump_ndarray(steps),
            "dates": [date.isoformat() if date is not None else "" for date in self.moment_dates],
        }

    @classmethod
    def __load__(cls, data: typing.Mapping[str, typing.Any]) -> Self:
        """
        Rebuilds a report from what `__dump__` wrote.

        :param data: The dumped report.
        :returns: The report.
        :raises ValueError: If the data is not a report of the current format or its arrays do
            not agree in length.
        """
        if data.get("format") != REPORT_FORMAT:
            raise ValueError(
                f"A summary report must be in format {REPORT_FORMAT}, but this one is in "
                f"format {data.get('format')!r}."
            )
        names = [str(name) for name in data["keys"]]
        sequence = deserialize_ndarray(data["key_index"], dtype=np.int32).ravel()
        values = deserialize_ndarray(data["values"], dtype=np.float64).ravel()
        moments = deserialize_ndarray(data["moment_index"], dtype=np.int32).ravel()
        times = deserialize_ndarray(data["times"], dtype=np.float64).ravel()
        steps = deserialize_ndarray(data["time_steps"], dtype=np.int64).ravel()
        dates = [datetime.datetime.fromisoformat(text) if text else None for text in data["dates"]]

        if not (sequence.shape == values.shape == moments.shape):
            raise ValueError("The report's records disagree in length.")
        if not (times.shape == steps.shape and times.shape[0] == len(dates)):
            raise ValueError("The report's moments disagree in length.")

        if sequence.size and (
            sequence.min() < 0
            or sequence.max() >= len(names)
            or moments.min() < 0
            or moments.max() >= times.shape[0]
        ):
            raise ValueError("The report refers to a vector or a moment it does not have.")

        report = cls()
        report.key_names = names
        report.key_ids = {name: kid for kid, name in enumerate(names)}
        grouped = np.argsort(sequence, kind="stable")
        counts = np.bincount(sequence, minlength=len(names))
        starts = np.concatenate(([0], np.cumsum(counts)))
        report.key_values = [
            to_array("d", values[grouped[starts[kid] : starts[kid + 1]]])
            for kid in range(len(names))
        ]
        report.key_moments = [
            to_array("i", moments[grouped[starts[kid] : starts[kid + 1]]])
            for kid in range(len(names))
        ]
        report.sequence = to_array("i", sequence)
        report.moment_times = to_array("d", times)
        report.moment_steps = to_array("q", steps)
        report.moment_dates = dates
        return report

    @classmethod
    def from_columns(
        cls,
        *,
        keys: typing.Sequence[str],
        times: NumberArray[OneDimension],
        values: NumberArray[TwoDimensions],
        time_steps: IntArray[OneDimension] | None = None,
        dates: typing.Sequence[datetime.datetime | None] | None = None,
    ) -> Self:
        """
        Builds a report from whole columns at once, which is what reading a result file gives.

        Every vector has a value at every moment, `NaN` included. Recording that many values with
        `record_all` in a loop would cost Python work for each value.

        :param keys: The vectors, each once.
        :param times: The elapsed time of each moment, strictly increasing.
        :param values: The values, shaped `(moments, vectors)`.
        :param time_steps: The time-step index of each moment, none tracked if `None`.
        :param dates: The calendar date of each moment, none tracked if `None`.
        :returns: The report.
        :raises SummaryError: If a key is repeated, the arrays disagree in length, or the times do
            not strictly increase.
        """
        moments = int(times.shape[0])
        if len(set(keys)) != len(keys):
            raise SummaryError("Give each key of a report once.")
        if values.shape != (moments, len(keys)):
            raise SummaryError(
                f"The values are shaped {values.shape}, but {moments} moments of {len(keys)} "
                "vectors were given."
            )
        if time_steps is not None and time_steps.shape != (moments,):
            raise SummaryError("Give one time-step index for each moment.")
        if dates is not None and len(dates) != moments:
            raise SummaryError("Give one date for each moment.")
        if moments > 1 and not bool((np.diff(times) > 0).all()):
            raise SummaryError("The times of a report must strictly increase.")

        report = cls()
        report.key_names = list(keys)
        report.key_ids = {name: kid for kid, name in enumerate(keys)}
        index = np.arange(moments, dtype=np.int32)
        as_floats = np.ascontiguousarray(values, dtype=np.float64)
        report.key_values = [to_array("d", as_floats[:, kid]) for kid in range(len(keys))]
        report.key_moments = [to_array("i", index) for _ in keys]
        report.sequence = to_array("i", np.tile(np.arange(len(keys), dtype=np.int32), moments))
        report.moment_times = to_array("d", np.asarray(times, dtype=np.float64))
        report.moment_steps = to_array(
            "q",
            np.full(moments, NO_TIME_STEP, dtype=np.int64)
            if time_steps is None
            else np.asarray(time_steps, dtype=np.int64),
        )
        report.moment_dates = [None] * moments if dates is None else list(dates)
        return report

    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: None = None,
        layout: SummaryLayout = ...,
        keys: str | typing.Sequence[str] | None = ...,
        start: Number | None = ...,
        end: Number | None = ...,
        include_dates: Boolean | None = ...,
        include_time_steps: Boolean | None = ...,
        split_keys: Boolean = ...,
        categorical: Boolean = ...,
    ) -> AnyDataFrame: ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: typing.Literal["pandas"],
        layout: SummaryLayout = ...,
        keys: str | typing.Sequence[str] | None = ...,
        start: Number | None = ...,
        end: Number | None = ...,
        include_dates: Boolean | None = ...,
        include_time_steps: Boolean | None = ...,
        split_keys: Boolean = ...,
        categorical: Boolean = ...,
    ) -> "pd.DataFrame": ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: typing.Literal["polars"],
        layout: SummaryLayout = ...,
        keys: str | typing.Sequence[str] | None = ...,
        start: Number | None = ...,
        end: Number | None = ...,
        include_dates: Boolean | None = ...,
        include_time_steps: Boolean | None = ...,
        split_keys: Boolean = ...,
        categorical: Boolean = ...,
    ) -> "pl.DataFrame": ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: Backend,
        layout: SummaryLayout = ...,
        keys: str | typing.Sequence[str] | None = ...,
        start: Number | None = ...,
        end: Number | None = ...,
        include_dates: Boolean | None = ...,
        include_time_steps: Boolean | None = ...,
        split_keys: Boolean = ...,
        categorical: Boolean = ...,
    ) -> AnyDataFrame: ...
    def as_dataframe(
        self,
        *,
        backend: Backend | None = None,
        layout: SummaryLayout = "wide",
        keys: str | typing.Sequence[str] | None = None,
        start: Number | None = None,
        end: Number | None = None,
        include_dates: Boolean | None = None,
        include_time_steps: Boolean | None = None,
        split_keys: Boolean = False,
        categorical: Boolean = False,
    ) -> AnyDataFrame:
        """
        Turns this report into a pandas or polars data frame.

        :param backend: `"pandas"` or `"polars"`. The library must be installed.
        :param layout: `"wide"` for a row for each time and a column for each vector, or `"long"`
            for a row for each record.
        :param keys: Vector keys or patterns such as `"WBHP:*"` to include. Every vector if not given.
        :param start: Earliest elapsed time to include.
        :param end: Latest elapsed time to include.
        :param include_dates: Whether to add a `date` column. Added when any record has a date if not given.
        :param include_time_steps: Whether to add a `time_step` column. Added when any record
            has a time-step index if not given.
        :param split_keys: For the `"long"` layout, add `vector` and `qualifier` columns.
        :param categorical: For the `"long"` layout, store the key columns as categoricals.
        :returns: A `pandas.DataFrame` or `polars.DataFrame`.
        """
        return as_dataframe(
            self,
            backend=backend,
            layout=layout,
            keys=keys,
            start=start,
            end=end,
            include_dates=include_dates,
            include_time_steps=include_time_steps,
            split_keys=split_keys,
            categorical=categorical,
        )


@attrs.frozen(kw_only=True, slots=True)
class RecordSummary(Action[ModelT]):
    """
    Evaluates `quantities` and records what they return to the run's `SummaryReport`.

    Pair with whichever `Event` should drive reporting cadence (`IntervalEvent`
    for "every N time units", `TimeStepEvent` for "every timestep", and so on).
    """

    quantities: tuple[Summary[ModelT], ...] = attrs.field(converter=tuple)
    """Every vector to evaluate and record when this action fires. Each key may appear once."""

    edits_model: typing.ClassVar[bool] = False
    """Recording reads the model and never changes it."""

    keys: tuple[str, ...] = attrs.field(init=False, repr=False, eq=False)
    """The key of each of `quantities`, in the same order."""

    cache: list[typing.Any] = attrs.field(init=False, repr=False, eq=False, factory=list)
    """The grid of the last model read and the `RowReader` that found its wells and cells, so
    they are found once and not at every record."""

    def __attrs_post_init__(self) -> None:
        keys = tuple(quantity.key for quantity in self.quantities)
        object.__setattr__(self, "keys", keys)
        repeated = sorted(key for key, count in collections.Counter(keys).items() if count > 1)
        if repeated:
            raise ValidationError(
                f"{type(self).__name__} would record {repeated} more than once at the same time. "
                "Give each summary vector once."
            )

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Evaluates every one of `quantities` and records each under its own key.

        :param model: The model to read from. Returned unchanged.
        :param context: The current moment's context. `context.extra` must
            carry a `"summary_report"` key with a `SummaryReport` value.
        :returns: `model`, unchanged.
        :raises SummaryError: If `context.extra["summary_report"]` is
            missing or isn't a `SummaryReport`.
        """
        report = context.extra.get("summary_report")
        if not isinstance(report, SummaryReport):
            raise SummaryError(
                f"{type(self).__name__} needs key 'summary_report' in `context.extra`, "
                f"with a `SummaryReport` value, but got {report!r}."
            )

        date = None
        if context.start_date is not None:
            date = get_current_date(
                start_date=context.start_date,
                elapsed_time=context.time,
                unit_system=context.unit_system,
            )

        # Every vector is read before any is recorded, so one that fails records nothing. The
        # state does not change while they are read, so they share what each would recompute.
        shared = attrs.evolve(context, extra={**context.extra, SHARED_VALUES_KEY: {}})
        values = self.read_values(model=model, context=shared)
        report.record_all(
            keys=self.keys,
            values=values,
            time=context.time,
            time_step=context.time_step,
            date=date,
        )
        if is_logging_changes():
            log_change(
                subject="The summary report",
                change=f"recorded {len(self.keys)} vectors ({list_names(self.keys)})",
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model

    def read_values(self, *, model: ModelT, context: ScheduleContext) -> list[Number]:
        """
        Reads every one of `quantities`, the wells' and cells' vectors of one kind together.

        :param model: The model to read from.
        :param context: The current moment's context.
        :returns: The value of each vector, in order.
        :raises Exception: What the first vector that can not be read raises.
        """
        # A model without wells or a grid, which only a custom vector can read
        if not hasattr(model, "wells") or not hasattr(model, "grid"):
            return [quantity(model, context) for quantity in self.quantities]

        from bores.outputs.evaluation import RowReader

        if not self.cache or self.cache[0] is not model.grid:  # type: ignore[attr-defined]
            self.cache[:] = [model.grid, RowReader(quantities=self.quantities)]  # type: ignore[arg-type,attr-defined]

        failures: list[tuple[int, Exception]] = []

        def note_failure(quantity: typing.Any, error: Exception) -> None:
            failures.append((self.quantities.index(quantity), error))

        values = np.empty(len(self.quantities), dtype=np.float64)
        self.cache[1].read(model=model, context=context, out=values, on_error=note_failure)
        if failures:
            raise min(failures, key=lambda failure: failure[0])[1]
        return values.tolist()  # type: ignore[return-value]


T = typing.TypeVar("T")

SHARED_VALUES_KEY = "shared_summary_values"
"""Key in `ScheduleContext.extra` of the values `RecordSummary` lets its vectors share for one call."""


def get_shared_value(
    *, context: ScheduleContext | None, key: typing.Hashable, compute: typing.Callable[[], T]
) -> T:
    """
    Returns a value that every vector read in one `RecordSummary` call can share.

    Outside such a call, or with no context, there is nothing to share with, so the value is
    computed each time. The shared value must not be changed by the caller.

    :param context: The current moment's context, `None` when a vector is read on its own.
    :param key: What identifies the value among those the call shares.
    :param compute: Computes the value when it has not been computed in this call.
    :returns: The value.
    """
    shared = getattr(context, "extra", {}).get(SHARED_VALUES_KEY)
    if not isinstance(shared, dict):
        return compute()
    if key not in shared:
        shared[key] = compute()
    return typing.cast(T, shared[key])


def get_workspace(*, context: ScheduleContext) -> "SimulationWorkspace":
    """
    Reads the run's `SimulationWorkspace` from `context.extra["workspace"]`.

    :param context: The current moment's context.
    :returns: The run's `SimulationWorkspace`.
    :raises SummaryError: If the key is missing or isn't a `SimulationWorkspace`.
    """
    from bores.simulation.case.workspace import SimulationWorkspace

    workspace = context.extra.get("workspace")
    if not isinstance(workspace, SimulationWorkspace):
        raise SummaryError(
            "Summary vectors that read the run's state need key 'workspace' in "
            f"`context.extra`, with a `SimulationWorkspace` value, but got {workspace!r}."
        )
    return workspace


@attrs.frozen(kw_only=True, slots=True)
class EveryStep:
    """An event that holds at every check, so its action runs at the end of every step."""

    at: Number = 0.0
    """The time it is live from, the start of the run. A schedule built from a deck orders its items by it."""

    def __call__(self, model: typing.Any, context: ScheduleContext) -> bool:
        return True


@attrs.frozen(kw_only=True, slots=True)
class TrackSummary(Action[ModelT]):
    """
    Action that lets the summary vectors that follow the run step by step keep what they need,
    through their `track(model=, context=)` method, such as the influx at the end of the step a
    rate over the last step is taken from. It changes nothing in the model.
    """

    quantities: tuple[Summary[ModelT], ...]
    """The vectors to track, each one with a `track` method."""

    edits_model: typing.ClassVar[bool] = False

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        for quantity in self.quantities:
            quantity.track(model=model, context=context)  # type: ignore[attr-defined]
        return model


def build_summary_items(
    quantities: typing.Sequence[Summary[ModelT]],
    *,
    report_times: typing.Sequence[Number],
    compiled_at: Number = 0.0,
    time_factor: Number = 1.0,
) -> list[ScheduleItem[ModelT]]:
    """
    Builds one schedule item per report time that records the same set of summary vectors.

    :param quantities: Every vector to record at each report time. No items are built when it
        is empty.
    :param report_times: The times to record at, in the unit the report times are given in.
    :param compiled_at: Only report times strictly after this point become items, in the same
        unit as `report_times`.
    :param time_factor: Multiplies each report time to express it in the schedule's time unit.
    :returns: One `ScheduleItem` per qualifying report time, in report time order, each wrapping
        the same `RecordSummary` action.
    """
    if not quantities:
        return []

    action = RecordSummary(quantities=quantities)
    # A schedule has an item for every report time, so the constant is read once for all of them
    interval_tolerance = c.SCHEDULE_INTERVAL_TOLERANCE
    items: list[ScheduleItem[ModelT]] = []
    tracked = tuple(quantity for quantity in quantities if hasattr(quantity, "track"))
    if tracked:
        # First, so that a report time finds the step it ends already tracked
        items.append(
            ScheduleItem(
                event=EveryStep(),
                action=TrackSummary(quantities=tracked),
                name="summary-track",
                max_firings=math.inf,
            )
        )
    items.extend(
        ScheduleItem(
            event=TimeEvent(at=time * time_factor),
            action=action,
            name=f"summary@{time}",
            interval_tolerance=interval_tolerance,
        )
        for time in report_times
        if time > compiled_at
    )
    return items


def build_summary_schedule(
    quantities: typing.Sequence[Summary[ModelT]],
    *,
    deck_file: "DeckFile",
    compiled_at: Number = 0.0,
    unit_system: UnitSystem | None = None,
) -> Schedule[ModelT]:
    """
    Builds a schedule that records summary vectors at every report time of a deck.

    A deck's `SUMMARY` section has no cadence of its own, so each vector is recorded at every
    `TSTEP` or `DATES` boundary.

    :param quantities: Every vector to record at each report time.
    :param deck_file: The deck whose report times to record at.
    :param compiled_at: The point on the schedule clock the model was compiled at, in the deck's
        time unit. Only report times strictly after this are recorded.
    :param unit_system: The unit system the schedule's times are expressed in. Defaults to the
        deck's own.
    :returns: A `Schedule` with one item per qualifying report time. Empty if `quantities` is
        empty.
    """
    time_factor = get_conversion_factors(
        deck_file.unit_system, unit_system or deck_file.unit_system
    )["time"]
    return Schedule(
        items=build_summary_items(
            quantities,
            report_times=deck_file.report_times,
            compiled_at=compiled_at,
            time_factor=time_factor,
        )
    )


def record_every(
    *,
    every: Number,
    quantities: typing.Sequence[Summary[ModelT]],
    start: Number = 0.0,
    name: str | None = None,
    max_firings: Number | None = None,
) -> ScheduleItem[ModelT]:
    """
    Builds a `ScheduleItem` recording `quantities` every `every` time units.

    The common case: deck-style reporting at a fixed cadence, all
    requested vectors recorded together at each report time.

    :param every: How often to record, in the schedule's unit system.
    :param quantities: Every vector to record at each report time.
    :param start: The first time recording is eligible to fire.
    :param name: Optional label for the item.
    :param max_firings: The most times to record. Defaults to no limit.
    :returns: A `ScheduleItem` pairing an `IntervalEvent` with `RecordSummary`.
    """
    return ScheduleItem(
        event=IntervalEvent(every=every, start=start),
        action=RecordSummary(quantities=quantities),
        name=name
        or f"record_every(every={every!r}, {','.join(quantity.key for quantity in quantities)})",
        max_firings=max_firings,
    )


def record_at(
    *,
    quantities: typing.Sequence[Summary[ModelT]],
    time: Number | None = None,
    time_step: int | None = None,
    name: str | None = None,
) -> ScheduleItem[ModelT]:
    """
    Builds a `ScheduleItem` recording `quantities` once, at an elapsed time
    or at a time step.

    :param quantities: Every vector to record.
    :param time: Elapsed time to record at. Give exactly one of `time` or `time_step`.
    :param time_step: Time-step index to record at.
    :param name: Optional label for the item.
    :returns: A `ScheduleItem` pairing a `TimeEvent` or `TimeStepEvent`
        with `RecordSummary`.
    :raises ValidationError: If neither or both of `time` and `time_step` are given.
    """
    if (time is None) == (time_step is None):
        raise ValidationError("Give exactly one of `time` or `time_step`.")

    event: TimeEvent | TimeStepEvent
    if time is not None:
        event = TimeEvent(at=time)
        label = f"record_at(time={time!r})"
    else:
        event = TimeStepEvent(at=typing.cast(int, time_step))
        label = f"record_at(time_step={time_step!r})"
    return ScheduleItem(
        event=event,
        action=RecordSummary(quantities=quantities),
        name=name or f"{label[:-1]}, {','.join(quantity.key for quantity in quantities)})",
    )


def select_summary_keys(
    report: SummaryReport, keys: str | typing.Sequence[str] | None
) -> list[str]:
    """
    Works out which of a report's vectors a data frame covers.

    :param report: The report to select from.
    :param keys: Vector keys, or deck-style patterns such as `"WBHP:*"` or `"F*PR"`, or
        `None` for every recorded vector.
    :returns: The matching keys, in the order they were first recorded for `None` and in the
        order they were asked for otherwise, each once.
    :raises ValidationError: If a key was never recorded or a pattern matches nothing.
    """
    available = list(report.key_names)
    if keys is None:
        return available

    chosen: list[str] = []
    for pattern in [keys] if isinstance(keys, str) else list(keys):
        if pattern in report.key_ids:
            matches = [pattern]
        elif any(character in pattern for character in "*?["):
            matches = [key for key in available if fnmatch.fnmatchcase(key, pattern)]
        else:
            matches = [pattern] if pattern in report.key_ids else []

        if not matches:
            shown = available[:20]
            more = f" and {len(available) - 20} more" if len(available) > 20 else ""
            raise ValidationError(
                f"No recorded summary vector matches {pattern!r}. Recorded vectors: {shown}{more}."
            )
        chosen.extend(key for key in matches if key not in chosen)
    return chosen


def get_time_step_values(steps: IntArray[OneDimension]) -> typing.Any:
    """
    Prepares the time-step column of a data frame.

    :param steps: The time-step index of each row, `NO_TIME_STEP` where a row has none.
    :returns: The array itself where every row has a step, else a list with `None` for the rows
        that have none.
    """
    missing = steps == NO_TIME_STEP
    if not missing.any():
        return steps
    return np.where(missing, None, steps.astype(object)).tolist()  # type: ignore[arg-type]


@typing.overload
def as_dataframe(
    report: SummaryReport,
    *,
    backend: None = None,
    layout: SummaryLayout = ...,
    keys: str | typing.Sequence[str] | None = ...,
    start: Number | None = ...,
    end: Number | None = ...,
    include_dates: Boolean | None = ...,
    include_time_steps: Boolean | None = ...,
    split_keys: Boolean = ...,
    categorical: Boolean = ...,
) -> AnyDataFrame: ...
@typing.overload
def as_dataframe(
    report: SummaryReport,
    *,
    backend: typing.Literal["pandas"],
    layout: SummaryLayout = ...,
    keys: str | typing.Sequence[str] | None = ...,
    start: Number | None = ...,
    end: Number | None = ...,
    include_dates: Boolean | None = ...,
    include_time_steps: Boolean | None = ...,
    split_keys: Boolean = ...,
    categorical: Boolean = ...,
) -> "pd.DataFrame": ...
@typing.overload
def as_dataframe(
    report: SummaryReport,
    *,
    backend: typing.Literal["polars"],
    layout: SummaryLayout = ...,
    keys: str | typing.Sequence[str] | None = ...,
    start: Number | None = ...,
    end: Number | None = ...,
    include_dates: Boolean | None = ...,
    include_time_steps: Boolean | None = ...,
    split_keys: Boolean = ...,
    categorical: Boolean = ...,
) -> "pl.DataFrame": ...
@typing.overload
def as_dataframe(
    report: SummaryReport,
    *,
    backend: Backend,
    layout: SummaryLayout = ...,
    keys: str | typing.Sequence[str] | None = ...,
    start: Number | None = ...,
    end: Number | None = ...,
    include_dates: Boolean | None = ...,
    include_time_steps: Boolean | None = ...,
    split_keys: Boolean = ...,
    categorical: Boolean = ...,
) -> AnyDataFrame: ...
def as_dataframe(
    report: SummaryReport,
    *,
    backend: Backend | None = None,
    layout: SummaryLayout = "wide",
    keys: str | typing.Sequence[str] | None = None,
    start: Number | None = None,
    end: Number | None = None,
    include_dates: Boolean | None = None,
    include_time_steps: Boolean | None = None,
    split_keys: Boolean = False,
    categorical: Boolean = False,
) -> AnyDataFrame:
    """
    Turns a `SummaryReport` into a pandas or polars data frame.

    In the `"wide"` layout, the default, there is one row for each time any chosen vector was
    recorded and one column for each vector, named by its key. A vector that was not recorded at
    some time has a missing value there: NaN in pandas and null in polars. This is the form to
    plot or to compare vectors in.

    In the `"long"` layout there is one row for each record, with the columns `key`, `time` and
    `value`. This is the form to group by well or to filter on a vector.

    Values are double precision. Times are in the run's unit system, as recorded.

    :param report: The report to convert.
    :param backend: `"pandas"` or `"polars"`. The library must be installed.
    :param layout: `"wide"` or `"long"`.
    :param keys: Vector keys or patterns such as `"WBHP:*"`, one or a sequence, to include. Every
        recorded vector if not given.
    :param start: Earliest elapsed time to include. No lower limit if not given.
    :param end: Latest elapsed time to include. No upper limit if not given.
    :param include_dates: Whether to add a `date` column. If not given, it is added when any
        included record has a date.
    :param include_time_steps: Whether to add a `time_step` column. If not given, it is added
        when any included record has a time-step index.
    :param split_keys: For the `"long"` layout, add `vector` and `qualifier` columns, which
        split `"WBHP:PROD1"` into `"WBHP"` and `"PROD1"`. The qualifier is missing for a key with
        no colon.
    :param categorical: For the `"long"` layout, store the `key`, `vector` and `qualifier`
        columns as categoricals, which saves memory for a large report.
    :returns: A `pandas.DataFrame` or `polars.DataFrame`, ordered by time. Records of the
        `"long"` layout keep the order they were recorded in.
    :raises ValidationError: If an option is not valid for the layout, `start` is after `end`,
        or a key matches no recorded vector.
    :raises ImportError: If the library behind `backend` is not installed.
    """
    backend_name = resolve_backend_name(backend)
    resolve_backend(backend_name)
    if layout not in ("wide", "long"):
        raise ValidationError(f"`layout` must be 'wide' or 'long'; got {layout!r}.")
    if layout == "wide" and (split_keys or categorical):
        raise ValidationError(
            "`split_keys` and `categorical` apply to the 'long' layout, where keys are values "
            "of a column. The 'wide' layout names a column for each key."
        )
    if start is not None and end is not None and start > end:
        raise ValidationError(f"`start` ({start}) must not be after `end` ({end}).")

    chosen = select_summary_keys(report, keys)
    moment_times, moment_steps = report.moment_arrays()
    has_date = np.array([date is not None for date in report.moment_dates], dtype=np.bool_)
    dates_by_moment = np.empty(len(report.moment_dates), dtype=object)
    dates_by_moment[:] = report.moment_dates

    # For each chosen vector, the records inside the window
    kept: dict[str, tuple[IntArray[OneDimension], IntArray[OneDimension]]] = {}
    for key in chosen:
        values, moments = report.column_arrays(report.key_ids[key])
        times = moment_times[moments]
        keep = np.ones(times.shape[0], dtype=np.bool_)
        if start is not None:
            keep &= times >= start
        if end is not None:
            keep &= times <= end
        kept[key] = (
            typing.cast("IntArray[OneDimension]", np.flatnonzero(keep)),
            typing.cast("IntArray[OneDimension]", moments[keep]),
        )

    all_moments = (
        np.concatenate([moments for _, moments in kept.values()])
        if kept
        else np.empty(0, dtype=np.int32)
    )
    if include_dates is None:
        include_dates = bool(has_date[all_moments].any())
    if include_time_steps is None:
        include_time_steps = bool((moment_steps[all_moments] != NO_TIME_STEP).any())

    if layout == "long":
        grouped, starts = report.grouping()
        positions: list[IntArray[OneDimension]] = []
        key_ids: list[IntArray[OneDimension]] = []
        values_list: list[NumberArray[OneDimension]] = []
        moment_list: list[IntArray[OneDimension]] = []
        for key in chosen:
            kid = report.key_ids[key]
            indices, moments = kept[key]
            positions.append(grouped[starts[kid] + indices])  # type: ignore[arg-type]
            key_ids.append(np.full(indices.shape[0], kid, dtype=np.int64))
            values_list.append(report.column_arrays(kid)[0][indices])  # type: ignore[arg-type]
            moment_list.append(moments)
        if positions:
            order = np.argsort(np.concatenate(positions), kind="stable")
            ids = np.concatenate(key_ids)[order]
            selected_values = np.concatenate(values_list)[order]
            selected_moments = np.concatenate(moment_list)[order]
        else:
            ids = np.empty(0, dtype=np.int64)
            selected_values = np.empty(0, dtype=np.float64)
            selected_moments = np.empty(0, dtype=np.int32)

        names = np.empty(len(report.key_names), dtype=object)
        names[:] = report.key_names
        selected_keys: list[str] = names[ids].tolist()
        columns = [Column(name="key", values=selected_keys, kind="str", categorical=categorical)]
        if split_keys:
            vectors, qualifiers = [], []
            for selected_key in selected_keys:
                vector, separator, qualifier = selected_key.partition(":")
                vectors.append(vector)
                qualifiers.append(qualifier if separator else None)
            columns += [
                Column(name="vector", values=vectors, kind="str", categorical=categorical),
                Column(name="qualifier", values=qualifiers, kind="str", categorical=categorical),
            ]

        columns += [
            Column(name="time", values=moment_times[selected_moments]),
            Column(name="value", values=selected_values),
        ]
        if include_time_steps:
            columns.append(
                Column(
                    name="time_step",
                    values=get_time_step_values(moment_steps[selected_moments]),  # type: ignore[arg-type]
                    kind="int",
                )
            )
        if include_dates:
            columns.append(
                Column(
                    name="date", values=dates_by_moment[selected_moments].tolist(), kind="datetime"
                )
            )
        return build_dataframe(columns, backend=backend_name)

    series: dict[str, tuple[NumberArray[OneDimension], NumberArray[OneDimension]]] = {}
    for key in chosen:
        indices, moments = kept[key]
        values = report.column_arrays(report.key_ids[key])[0]
        series[key] = typing.cast(
            "tuple[NumberArray[OneDimension], NumberArray[OneDimension]]",
            (moment_times[moments], values[indices]),
        )

    times_present = [times for times, _ in series.values() if times.size]
    row_times = np.unique(np.concatenate(times_present)) if times_present else np.empty(0)
    n_rows = row_times.shape[0]

    columns = [Column(name="time", values=row_times)]
    if include_dates or include_time_steps:
        # The first vector, in the order asked for, that has a date or a step at a time gives it
        row_dates = np.empty(n_rows, dtype=object)
        row_dates[:] = None
        row_has_date = np.zeros(n_rows, dtype=np.bool_)
        row_steps = np.full(n_rows, NO_TIME_STEP, dtype=np.int64)
        for key in chosen:
            rows = np.searchsorted(row_times, series[key][0])
            moments = kept[key][1]
            new_dates = ~row_has_date[rows] & has_date[moments]
            row_dates[rows[new_dates]] = dates_by_moment[moments[new_dates]]
            row_has_date[rows[new_dates]] = True
            new_steps = (row_steps[rows] == NO_TIME_STEP) & (moment_steps[moments] != NO_TIME_STEP)
            row_steps[rows[new_steps]] = moment_steps[moments[new_steps]]

        if include_dates:
            columns.append(Column(name="date", values=row_dates.tolist(), kind="datetime"))
        if include_time_steps:
            columns.append(
                Column(name="time_step", values=get_time_step_values(row_steps), kind="int")
            )

    for key in chosen:
        times, values = series[key]
        column = np.full(n_rows, np.nan, dtype=np.float64)
        column[np.searchsorted(row_times, times)] = values
        columns.append(Column(name=key, values=column, missing_is_null=True))
    return build_dataframe(columns, backend=backend_name)
