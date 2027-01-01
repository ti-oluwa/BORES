"""
Summary files: which vectors a run recorded (SMSPEC), their values at every step (UNSMRY, or one
file for each report step), and the same values by vector (ESMRY), written from a
`SummaryReport` and read back into one.

The values in a file are in the units the file states, which are not those a model counts in
(see `bores.outputs.units`). Writing converts a model's values, reading converts them back to
the unit system asked for. A value is a 32-bit float in the file, so a value read back is the
value written to a float's precision, and two steps closer in time than that have the same time.

The vectors `TIME` and `YEARS` come first, then the vectors of the report in the order they were
recorded. A time is a report step.
"""

import datetime
import logging
import os
import typing
from pathlib import Path

import attrs
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.errors import OutputFormatError, UnsafeDataError, ValidationError
from bores.files.names import to_path
from bores.logs.utils import warn_once
from bores.outputs.keywords import (
    NO_NAME,
    NO_NUMBER,
    VectorName,
    VectorScope,
    build_key,
    parse_key,
    quantity_of,
)
from bores.outputs.naming import CaseFiles, OutputFile, SeparateFile, to_file_text
from bores.outputs.records import ElementType, Record, RecordFile, RecordWriter, write_records
from bores.outputs.records.index import TYPE_CODES
from bores.outputs.records.shapes import as_matrix, as_number_vector, as_whole_vector
from bores.outputs.restart import date_after
from bores.outputs.units import (
    FileQuantity,
    file_unit_system,
    from_file_factor,
    get_units,
    infer_unit_system,
    to_file_factor,
    unit_code,
    unit_label,
    unit_system_of_code,
)
from bores.schedule.summary import SummaryReport
from bores.serde.limits import get_array_limit
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
    TwoDimensions,
    UnitSystem,
)

__all__ = [
    "DEFAULT_START_DATE",
    "SIMULATOR_CODE",
    "SummaryFile",
    "SummaryLayout",
    "SummaryWriter",
    "build_layout",
    "write_column_records",
    "write_column_summary",
    "write_summary_files",
]

logger = logging.getLogger(__name__)

MAXIMUM_OPEN_FILES: Integer = 64
"""The most values files a reader keeps open. A case may have one for each report step, thousands
in all."""

TEXT_TYPES = (ElementType.CHARACTER, ElementType.STRING)
"""The element types of a record of strings."""

SIMULATOR_CODE: Integer = 100
"""The simulator code a file states, which readers branch on."""

DEFAULT_START_DATE = datetime.datetime(1983, 1, 1)
"""The start date of a run that has none: the default of a deck without `START`."""

TIME_KEYWORD = "TIME"
"""The first vector of every summary file, the elapsed time."""

YEARS_KEYWORD = "YEARS"
"""The second vector of every summary file, the elapsed time in years."""

PIECE_BYTES: Integer = 8 * 1024 * 1024
"""How much of a summary file is read at once to pick one vector out of every step."""

WORD_READ_ROW_BYTES: Integer = 64 * 1024
"""A step larger than this is read word by word, since reading all of it would waste the read."""

BATCH_STEPS: Integer = 256
"""How many steps are handed to the system together when a finished report is written."""

COLUMN_BATCH_BYTES: Integer = 8 * 1024 * 1024
"""The most bytes of values the column summary reads at once."""

SPECIFICATION_NAME_WIDTH: Integer = 8
"""The most characters of a well, group or other name that a specification file holds."""


@attrs.frozen(kw_only=True, slots=True)
class SummaryLayout:
    """Which vectors a summary file holds, and how they are named: the content of an SMSPEC."""

    unit_system: UnitSystem
    """The unit system the file states: metric, field or lab."""

    dimensions: tuple[Integer, Integer, Integer]
    """The cells of the grid along `i`, `j` and `k`."""

    start_date: datetime.datetime
    """The date that elapsed time `0` stands for."""

    vectors: tuple[VectorName, ...]
    """What names each vector, `TIME` and `YEARS` first."""

    units: tuple[str, ...]
    """The unit label of each vector."""

    keys: tuple[str, ...]
    """The key of each vector in a `SummaryReport`, `TIME` and `YEARS` included."""

    columns: tuple[Integer, ...]
    """Where each vector stands among the vectors of the file it was read from."""


def build_layout(
    *,
    keys: typing.Sequence[str],
    unit_system: UnitSystem,
    dimensions: tuple[Integer, Integer, Integer],
    start_date: datetime.datetime | None,
) -> SummaryLayout:
    """
    Works out which vectors of a report a file can hold, and names them.

    A vector that BORES records but that has no keyword or unit here, or a key that does not fit
    its scope, is left out and named in one warning, since a file with a wrong unit would be worse.

    :param keys: The keys of the vectors, such as `"FOPR"` and `"WBHP:PROD"`.
    :param unit_system: The unit system of the model that the values are in.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param start_date: The date elapsed time `0` stands for, `1983-01-01` if `None`.
    :returns: The layout, with `TIME` and `YEARS` before the vectors.
    """
    if start_date is None:
        logger.info(
            "The run has no start date, so the summary files start on %s.", DEFAULT_START_DATE
        )
        start_date = DEFAULT_START_DATE
    vectors = [
        VectorName(mnemonic=TIME_KEYWORD, scope=VectorScope.FIELD),
        VectorName(mnemonic=YEARS_KEYWORD, scope=VectorScope.FIELD),
    ]
    units = [unit_label(quantity=FileQuantity.TIME, unit_system=unit_system), "YEARS"]
    kept = [TIME_KEYWORD, YEARS_KEYWORD]
    left_out: list[str] = []
    for key in keys:
        try:
            vector = parse_key(key=key, dimensions=dimensions)
        except ValidationError:
            left_out.append(key)
            continue
        quantity = quantity_of(vector.mnemonic)
        if quantity is None:
            left_out.append(key)
            continue
        vectors.append(vector)
        units.append(unit_label(quantity=quantity, unit_system=unit_system))
        kept.append(key)
    if left_out:
        logger.warning(
            "The summary files leave out %d vectors with no known unit or name: %s.",
            len(left_out),
            ", ".join(left_out[:20]) + (" ..." if len(left_out) > 20 else ""),
        )
    return SummaryLayout(
        unit_system=file_unit_system(unit_system),
        dimensions=(int(dimensions[0]), int(dimensions[1]), int(dimensions[2])),
        start_date=start_date,
        vectors=tuple(vectors),
        units=tuple(units),
        keys=tuple(kept),
        columns=tuple(range(len(kept))),
    )


def start_date_record(date: datetime.datetime) -> list[int]:
    """
    Gives a date as the six numbers of a `STARTDAT` record.

    :param date: The date.
    :returns: The day, month, year, hour, minute, and the seconds in microseconds.
    """
    return [
        date.day,
        date.month,
        date.year,
        date.hour,
        date.minute,
        date.second * 1_000_000 + date.microsecond,
    ]


def check_columns(*, handle: RecordFile, count: Integer) -> None:
    """
    Checks that a column summary holds the vectors its keys name, `V0` on, all of `REAL` and of one
    length. The index is searched once for all of them.

    :param handle: The open `ESMRY`.
    :param count: How many vectors there are.
    :raises OutputFormatError: If one is missing, of another type or of another length.
    """
    names = handle.entries.names
    wanted = np.array(
        [f"V{number}".ljust(8).encode("ascii") for number in range(count)], dtype=names.dtype
    )
    order = np.argsort(names, kind="stable")
    places = np.minimum(np.searchsorted(names, wanted, sorter=order), names.shape[0] - 1)
    positions = order[places]
    if (
        (names[positions] != wanted).any()
        or (handle.entries.codes[positions] != TYPE_CODES[ElementType.REAL]).any()
        or (handle.entries.counts[positions] != handle.entries.counts[positions[0]]).any()
    ):
        raise OutputFormatError(
            f"The vectors of {str(handle.path)!r} are not all there, `REAL` and of one length."
        )


def layout_records(layout: SummaryLayout, *, formatted: Boolean = False) -> list[Record]:
    """
    Builds the records of a summary specification file.

    :param layout: The vectors of the file.
    :param formatted: Whether they are written as text.
    :returns: The records, in order.
    """
    whole = [to_file_text(vector.name, formatted=formatted) for vector in layout.vectors]
    names = [name[:SPECIFICATION_NAME_WIDTH] for name in whole]
    changed = [
        vector.name
        for vector, name in zip(layout.vectors, whole, strict=True)
        if name != vector.name
    ]
    if changed:
        warn_once(
            logger,
            "specification-names-changed",
            "The names %s hold characters a file cannot hold, so the specification file holds "
            "them as plain ASCII.",
            ", ".join(sorted(set(changed))[:10]),
        )
    cut = [vector.name for vector in layout.vectors if len(vector.name) > SPECIFICATION_NAME_WIDTH]
    if cut:
        logger.warning(
            "The names of %d vectors are longer than %d characters. The specification file "
            "holds them cut to that length, as other programs do, and only the column summary "
            "(ESMRY) holds them whole.",
            len(cut),
            SPECIFICATION_NAME_WIDTH,
        )
    names_record = Record(name="WGNAMES", element_type=ElementType.CHARACTER, values=names)
    nx, ny, nz = layout.dimensions
    return [
        Record(
            name="INTEHEAD",
            element_type=ElementType.INTEGER,
            values=[unit_code(layout.unit_system), SIMULATOR_CODE],
        ),
        Record(name="RESTART", element_type=ElementType.CHARACTER, values=[""] * 9),
        Record(
            name="DIMENS",
            element_type=ElementType.INTEGER,
            values=[len(layout.vectors), nx, ny, nz, 0, 0],
        ),
        Record(
            name="KEYWORDS",
            element_type=ElementType.CHARACTER,
            values=[vector.mnemonic for vector in layout.vectors],
        ),
        names_record,
        Record(
            name="NUMS",
            element_type=ElementType.INTEGER,
            values=[vector.number for vector in layout.vectors],
        ),
        Record(name="UNITS", element_type=ElementType.CHARACTER, values=list(layout.units)),
        Record(
            name="STARTDAT",
            element_type=ElementType.INTEGER,
            values=start_date_record(layout.start_date),
        ),
    ]


def factors_for(
    *, layout: SummaryLayout, model_unit_system: UnitSystem
) -> NumberArray[OneDimension]:
    """
    Gives the number to multiply each vector of a model by to get the value in the file.

    :param layout: The vectors of the file.
    :param model_unit_system: The unit system the values are in.
    :returns: One factor for each vector, `TIME` and `YEARS` included. `YEARS` is worked out from
        the time, so its factor is 1.
    """
    factors = np.ones(len(layout.vectors), dtype=np.float64)
    for position, vector in enumerate(layout.vectors):
        if position == 1:
            continue
        quantity = FileQuantity.TIME if position == 0 else quantity_of(vector.mnemonic)
        if quantity is not None:
            factors[position] = to_file_factor(quantity=quantity, unit_system=model_unit_system)
    return factors


def years_per_file_time(*, unit_system: UnitSystem) -> Number:
    """
    Gives the years in one unit of the elapsed time of a file.

    :param unit_system: The unit system of the file.
    :returns: Years per day, or per hour for a lab file.
    """
    seconds = get_units(FileQuantity.TIME).file_si[file_unit_system(unit_system)]
    return seconds / (c.SECONDS_PER_DAY * c.DAYS_PER_YEAR)


class SummaryWriter:
    """
    Writes the steps of a summary into an UNSMRY file as a run goes, so that it can append to it.
    A step is a `MINISTEP` and the `PARAMS` of every vector, and it belongs to a report step: the
    `SEQHDR` with the number of the report step comes before the first step of that report step
    and not before the others. A step given no report step is a report step of its own.
    """

    def __init__(
        self,
        *,
        layout: SummaryLayout,
        model_unit_system: UnitSystem,
        path: Path,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        overwrite: Boolean = False,
        first_step: Integer = 0,
        first_report: Integer = 0,
        sync_interval: Number = 30.0,
    ) -> None:
        """
        :param layout: The vectors of the file, which the SMSPEC of the case holds too.
        :param model_unit_system: The unit system of the values that are appended.
        :param path: The UNSMRY file.
        :param formatted: Whether to write text.
        :param append: Continue a file that is there, after cutting off a step that was cut off.
        :param keep_until: With `append`, a byte offset at the end of a record to cut back to.
        :param overwrite: Without `append`, replace a file that is there.
        :param first_step: The number of the first `MINISTEP` written.
        :param first_report: The number of the report step of the last step the file keeps, so that
            a step of the same report step has no `SEQHDR` of its own. `0` for a new file.
        :param sync_interval: Seconds between the times the file is forced to disk, besides on
            close.
        """
        self.layout = layout
        """The vectors of the file."""

        self.factors = factors_for(layout=layout, model_unit_system=model_unit_system)
        """The number to multiply each vector of the model by."""

        self.years_per_time = years_per_file_time(unit_system=layout.unit_system)
        """Years in one unit of the time of the file."""

        self.step = int(first_step)
        """The number of the next `MINISTEP`."""

        self.last_report: Integer = int(first_report)
        """The number of the report step of the last step added, written or not yet."""

        self.committed_report: Integer = int(first_report)
        """The number of the report step of the last step written."""

        self.queued_steps: Integer = 0
        """How many steps were added and are not written yet."""

        self.writer = RecordWriter(
            path,
            formatted=formatted,
            append=append,
            keep_until=keep_until,
            group_end="PARAMS",
            overwrite=overwrite,
            sync_interval=sync_interval,
        )
        """The writer of the records."""

    def add_step(
        self,
        *,
        time: Number,
        values: NumberArray[OneDimension],
        report: Integer | None = None,
        commit: Boolean = True,
    ) -> None:
        """
        Adds the values of every vector at one time. A `NaN` is written as `0`, which is what a
        shut well's pressure is in a file.

        :param time: The elapsed time, in the unit of the model.
        :param values: One value for each vector after `TIME` and `YEARS`, in the unit of the
            model.
        :param report: The number of the report step the step belongs to. The `SEQHDR` is written
            when it is not that of the last step. Left out, the step is a report step of its own.
        :param commit: Whether to write the step now. Without it, `commit` writes a batch.
        :raises ValidationError: If the number of values is not that of the vectors.
        """
        if values.shape != (len(self.layout.vectors) - 2,):
            raise ValidationError(
                f"Got {values.shape[0]} values for {len(self.layout.vectors) - 2} vectors."
            )
        row = np.empty(len(self.layout.vectors), dtype=np.float64)
        row[0] = time
        row[1] = 0.0
        row[2:] = values
        row *= self.factors
        row[1] = row[0] * self.years_per_time
        row[np.isnan(row)] = 0.0
        if np.isinf(row).any():
            warn_once(logger, "summary-infinite", "The summary holds values that are infinite.")
        number = self.step + 1 if report is None else int(report)
        queued = len(self.writer.pending)
        try:
            if number != self.last_report:
                self.writer.add(name="SEQHDR", values=[number], element_type=ElementType.INTEGER)
            self.writer.add(name="MINISTEP", values=[self.step], element_type=ElementType.INTEGER)
            self.writer.add(name="PARAMS", values=row, element_type=ElementType.REAL)
        except BaseException:
            # Nothing of a step that failed stays, so the next step starts a clean group
            del self.writer.pending[queued:]
            raise
        self.step += 1
        self.last_report = number
        self.queued_steps += 1
        if commit:
            self.commit()

    def commit(self) -> None:
        """
        Writes the steps added so far and flushes them.

        :raises OSError: If the disk refuses the write. The file is cut back to the last whole
            step, and the steps that were waiting are dropped.
        """
        queued, self.queued_steps = self.queued_steps, 0
        try:
            self.writer.commit()
        except BaseException:
            self.step -= queued
            self.last_report = self.committed_report
            raise
        self.committed_report = self.last_report

    def close(self) -> None:
        """Writes nothing more, forces the file to disk and closes it."""
        self.writer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()


@attrs.frozen(kw_only=True, slots=True)
class ReportColumns:
    """A `SummaryReport` as a table: one row for each time, one column for each vector."""

    times: NumberArray[OneDimension]
    """The elapsed times, strictly increasing."""

    values: NumberArray[TwoDimensions]
    """The values shaped `(times, vectors)`, `NaN` where a vector was not recorded."""


def collect_columns(*, report: SummaryReport, keys: typing.Sequence[str]) -> ReportColumns:
    """
    Lays the vectors of a report out as a table. Moments at the same time become one row.

    :param report: The report.
    :param keys: The vectors to take, each recorded in the report.
    :returns: The table.
    """
    times, _ = report.moment_arrays()
    unique, inverse = np.unique(times, return_inverse=True)
    values = np.full((unique.shape[0], len(keys)), np.nan, dtype=np.float64)
    for column, key in enumerate(keys):
        recorded, moments = report.column_arrays(report.key_ids[key])
        values[inverse[moments], column] = recorded
    return ReportColumns(times=as_number_vector(unique), values=values)


def write_summary_files(
    *,
    report: SummaryReport,
    directory: Path,
    name: str,
    unit_system: UnitSystem,
    dimensions: tuple[Integer, Integer, Integer],
    start_date: datetime.datetime | None = None,
    keys: typing.Sequence[str] | None = None,
    formatted: Boolean = False,
    column_summary: Boolean = False,
    overwrite: Boolean = False,
    batch_steps: Integer = BATCH_STEPS,
) -> list[Path]:
    """
    Writes the SMSPEC and the UNSMRY of a finished report, and the ESMRY if asked.

    Every time of the report is a report step. A vector that was not recorded at a time is written
    as `0` there. Nothing is written if a file is already there and `overwrite` is not given.

    :param report: The recorded vectors.
    :param directory: Where the files go.
    :param name: The base name of the case.
    :param unit_system: The unit system the values of the report are in.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param start_date: The date elapsed time `0` stands for, `1983-01-01` if `None`.
    :param keys: The vectors to write, all of the report if `None`.
    :param formatted: Whether to write the text forms of SMSPEC and UNSMRY. The ESMRY has none.
    :param column_summary: Whether to write the ESMRY too.
    :param overwrite: Whether to replace files that are there.
    :param batch_steps: How many steps are handed to the system together.
    :returns: The paths written: the SMSPEC, the UNSMRY, and the ESMRY if asked.
    :raises FileExistsError: If a file is there and `overwrite` is not given.
    :raises ValidationError: If a value does not fit its field, or a key is not in the report.
    """
    chosen = list(report.key_names if keys is None else keys)
    missing = [key for key in chosen if key not in report.key_ids]
    if missing:
        raise ValidationError(f"The report has no vector {missing[:5]}.")

    layout = build_layout(
        keys=chosen,
        unit_system=unit_system,
        dimensions=dimensions,
        start_date=start_date,
    )
    files = CaseFiles(directory=directory, name=name)
    targets = [
        files.path(OutputFile.SMSPEC, formatted=formatted),
        files.path(OutputFile.UNSMRY, formatted=formatted),
    ]
    if column_summary:
        targets.append(files.path(OutputFile.ESMRY))

    if not overwrite:
        for target in targets:
            if os.path.lexists(target):
                raise FileExistsError(
                    f"{target} is there already. Give `overwrite=True` to replace it."
                )

    table = collect_columns(report=report, keys=layout.keys[2:])
    write_records(
        path=targets[0],
        records=layout_records(layout, formatted=formatted),
        formatted=formatted,
    )
    batch = max(int(batch_steps), 1)
    with SummaryWriter(
        layout=layout,
        model_unit_system=unit_system,
        path=targets[1],
        formatted=formatted,
        overwrite=True,
    ) as writer:
        for row in range(table.times.shape[0]):
            writer.add_step(time=table.times[row], values=table.values[row], commit=False)
            if (row + 1) % batch == 0:
                writer.commit()
        writer.commit()

    if column_summary:
        write_column_summary(
            layout=layout,
            model_unit_system=unit_system,
            times=table.times,
            values=table.values,
            path=targets[2],
        )
    return targets


def write_column_summary(
    *,
    layout: SummaryLayout,
    model_unit_system: UnitSystem,
    times: NumberArray[OneDimension],
    values: NumberArray[TwoDimensions],
    path: Path,
    reports: IntArray[OneDimension] | None = None,
) -> None:
    """
    Writes an ESMRY: the summary by vector, one record for each, so that one vector is read
    without the others. It cannot be appended to, so it is written whole at the end of a run.

    :param layout: The vectors, `TIME` and `YEARS` included.
    :param model_unit_system: The unit system the times and values are in.
    :param times: The elapsed times, in the unit of the model.
    :param values: The values shaped `(times, vectors after TIME and YEARS)`.
    :param path: The file, which is replaced.
    :param reports: For each time, the number of the report step it ends, `0` for a time that
        does not end one. Left out, every time is a report step of its own.
    """
    factors = factors_for(layout=layout, model_unit_system=model_unit_system)

    def read_columns(start: Integer, stop: Integer) -> NumberArray[TwoDimensions]:
        return as_matrix(values[:, start:stop] * factors[start + 2 : stop + 2])

    write_column_records(
        layout=layout,
        times=as_number_vector(times * factors[0]),
        read_columns=read_columns,
        path=path,
        reports=reports,
    )


def write_column_records(
    *,
    layout: SummaryLayout,
    times: NumberArray[OneDimension],
    read_columns: typing.Callable[[Integer, Integer], NumberArray[TwoDimensions]],
    path: Path,
    reports: IntArray[OneDimension] | None = None,
    batch_bytes: Integer = COLUMN_BATCH_BYTES,
) -> None:
    """
    Writes an ESMRY from values that are in the units of the files already, taking the vectors a
    group at a time, so that the whole summary is not held in memory.

    :param layout: The vectors, `TIME` and `YEARS` included.
    :param times: The elapsed times, in the unit of the file.
    :param read_columns: Gives the values of the vectors from one place to another, counted from
        the first after `TIME` and `YEARS`, shaped `(times, vectors)`.
    :param path: The file, which is replaced.
    :param reports: For each time, the number of the report step it ends, `0` for a time that
        does not end one. Left out, every time is a report step of its own.
    :param batch_bytes: The most bytes of values read at once.
    """
    years = times * years_per_file_time(unit_system=layout.unit_system)
    date = layout.start_date
    steps = np.arange(times.shape[0], dtype=np.int32)
    vectors = len(layout.keys) - 2
    group = max(1, int(batch_bytes) // (8 * max(1, times.shape[0])))

    def records() -> typing.Iterator[Record]:
        yield Record(
            name="START",
            element_type=ElementType.INTEGER,
            values=[
                date.day,
                date.month,
                date.year,
                date.hour,
                date.minute,
                date.second,
                date.microsecond // 1000,
            ],
        )
        keys = [to_file_text(key) for key in layout.keys]
        yield Record(
            name="KEYCHECK",
            element_type=ElementType.STRING,
            values=keys,
            element_size=max(len(key) for key in keys),
        )
        yield Record(
            name="UNITS",
            element_type=ElementType.STRING,
            values=list(layout.units),
            element_size=max(max(len(unit) for unit in layout.units), 1),
        )
        yield Record(
            name="RSTEP",
            element_type=ElementType.INTEGER,
            values=steps + 1 if reports is None else reports,
        )
        yield Record(name="TSTEP", element_type=ElementType.INTEGER, values=steps)
        yield Record(name="V0", element_type=ElementType.REAL, values=times)
        yield Record(name="V1", element_type=ElementType.REAL, values=years)  # type: ignore[arg-type]

        for start in range(0, vectors, group):
            values = read_columns(start, min(start + group, vectors))
            np.nan_to_num(values, copy=False, nan=0.0, posinf=np.inf, neginf=-np.inf)
            for column in range(values.shape[1]):
                yield Record(
                    name=f"V{start + column + 2}",
                    element_type=ElementType.REAL,
                    values=values[:, column],  # type: ignore[arg-type]
                )

    write_records(path=path, records=records())


class SummaryFile:
    """
    The summary of a case, read from its files: an SMSPEC with an UNSMRY (or the files of the
    separate report steps), or an ESMRY alone. Only the records are indexed when it opens, and a
    vector is read from the file when it is asked for, so one vector of a long run does not read
    the others. Close it when done, or use it as a context manager.
    """

    def __init__(self, path: PathOrStr) -> None:
        """
        :param path: Any file of the case, such as `run/CASE.UNSMRY`, or `run/CASE` alone. An
            `.ESMRY` is read as it is. Otherwise the SMSPEC is read, with the text or binary
            UNSMRY, or the files of the separate report steps if there is no UNSMRY.
        :raises FileNotFoundError: If the files of the case are not there.
        :raises OutputFormatError: If a file is damaged, or the specification and the values
            disagree.
        """
        self.files = CaseFiles.from_path(path)
        """The directory and the base name of the case."""

        self.handles: list[RecordFile] = []
        """The files that are open."""

        self.params: list[tuple[RecordFile, IntArray[OneDimension]]] = []
        """For each file of values, its `PARAMS` records, in order of the steps."""

        self.column_file: RecordFile | None = None
        """The ESMRY, if that is what is read."""

        self.layout: SummaryLayout
        """The vectors the file holds."""

        try:
            if to_path(path).suffix.upper() == f".{OutputFile.ESMRY.extension}":
                self.open_columns()
            else:
                self.open_steps()
        except BaseException:
            self.close()
            raise

    @property
    def keys(self) -> tuple[str, ...]:
        """The vectors, by their key in a `SummaryReport`, without `TIME` and `YEARS`."""
        return self.layout.keys[2:]

    @property
    def units(self) -> dict[str, str]:
        """The unit label the file gives each vector."""
        return dict(zip(self.layout.keys[2:], self.layout.units[2:], strict=True))

    @property
    def unit_system(self) -> UnitSystem:
        """The unit system the file states."""
        return self.layout.unit_system

    @property
    def start_date(self) -> datetime.datetime:
        """The date that elapsed time `0` stands for."""
        return self.layout.start_date

    def open_file(self, path: Path) -> RecordFile:
        """
        Opens a record file and keeps it to close later.

        :param path: The file.
        :returns: The open file.
        """
        handle = RecordFile(path)
        self.handles.append(handle)
        return handle

    def open_steps(self) -> None:
        """
        Reads the specification and finds the values of every step.

        :raises FileNotFoundError: If there is no specification or no values.
        :raises OutputFormatError: If the specification or a `PARAMS` record is damaged.
        """
        binary_spec = self.files.path(OutputFile.SMSPEC)
        formatted = (
            not binary_spec.exists()
            and self.files.path(OutputFile.SMSPEC, formatted=True).exists()
        )
        spec_path = self.files.path(OutputFile.SMSPEC, formatted=formatted)
        if not spec_path.exists():
            if self.files.path(OutputFile.ESMRY).exists():
                self.open_columns()
                return
            raise FileNotFoundError(f"There is no summary specification {spec_path}.")

        with RecordFile(spec_path) as spec:
            self.layout, count = read_layout(spec)

        sources: list[Path] = []
        for text in (formatted, not formatted):
            candidate = self.files.path(OutputFile.UNSMRY, formatted=text)
            if candidate.exists():
                sources = [candidate]
                break

        if not sources:
            for text in (formatted, not formatted):
                separate = self.files.separate_steps(SeparateFile.SUMMARY, formatted=text)
                if separate:
                    sources = [path for _, path in separate]
                    break

        if not sources:
            raise FileNotFoundError(f"There are no summary values for {self.files.name!r}.")

        for number, source in enumerate(sources):
            handle = self.open_file(source)
            positions = handle.entries.positions("PARAMS")
            if positions.shape[0] and (handle.entries.counts[positions] != count).any():
                raise OutputFormatError(
                    f"A PARAMS record of {str(source)!r} does not hold the {count} vectors of the "
                    "specification."
                )

            # The words are picked out as `REAL`, so any other type would be read as wrong numbers
            if (handle.entries.codes[positions] != TYPE_CODES[ElementType.REAL]).any():
                raise OutputFormatError(f"A PARAMS record of {str(source)!r} is not `REAL`.")

            self.params.append((handle, positions))
            if number >= MAXIMUM_OPEN_FILES:
                handle.source.park()

    def open_columns(self) -> None:
        """
        Reads an ESMRY.

        :raises FileNotFoundError: If it is not there.
        :raises OutputFormatError: If a record it needs is missing or the keys, units and
            vectors do not agree.
        """
        path = self.files.path(OutputFile.ESMRY)
        handle = self.open_file(path)
        self.column_file = handle
        start_record = handle.require("START", types=(ElementType.INTEGER,), at_least=7)
        start = typing.cast("IntArray[OneDimension]", handle.read(start_record)).tolist()
        keys_record = handle.require("KEYCHECK", types=TEXT_TYPES, at_least=2)
        keys = [str(key) for key in handle.read(keys_record)]
        units_record = handle.require("UNITS", types=TEXT_TYPES, at_least=2)
        units = [str(unit).strip() for unit in handle.read(units_record)]
        if len(start) < 7 or len(units) != len(keys) or keys[:2] != [TIME_KEYWORD, YEARS_KEYWORD]:
            raise OutputFormatError("The `START`, keys and units of an `ESMRY` do not agree.")

        try:
            date = datetime.datetime(
                start[2], start[1], start[0], start[3], start[4], start[5], start[6] * 1000
            )
        except (ValueError, OverflowError) as error:
            raise OutputFormatError("The `START` date of an `ESMRY` is not a date.") from error

        check_columns(handle=handle, count=len(keys))

        labelled = [
            (quantity, label)
            for key, label in zip(keys, units, strict=True)
            if (quantity := quantity_of(key.partition(":")[0])) is not None
        ]
        self.layout = SummaryLayout(
            unit_system=infer_unit_system(labels=labelled),
            dimensions=(0, 0, 0),
            start_date=date,
            vectors=tuple(
                VectorName(mnemonic=key.partition(":")[0], scope=VectorScope.FIELD) for key in keys
            ),
            units=tuple(units),
            keys=tuple(keys),
            columns=tuple(range(len(keys))),
        )

    def read_matrix(self, positions: IntArray[OneDimension]) -> NumberArray[TwoDimensions]:
        """
        Reads some vectors at every step, as the file holds them.

        :param positions: Which vectors of the layout, `TIME` being 0.
        :returns: The values shaped `(steps, vectors)`, 32-bit floats made into doubles.
        """
        columns = np.array([self.layout.columns[i] for i in positions], dtype=np.int64)
        if self.column_file is not None:
            wanted = [self.column_file.find(f"V{column}").read() for column in columns]
            return as_matrix(np.column_stack(wanted).astype(np.float64))

        return self.read_records(columns=as_whole_vector(columns))

    def read_records(self, *, columns: IntArray[OneDimension]) -> NumberArray[TwoDimensions]:
        """
        Reads words of every `PARAMS` record by their place in the record, whatever the
        specification calls them. A vector two keys of which are the same in the specification
        (wells whose names share their first 8 characters) is read by its place.

        :param columns: The places in a `PARAMS` record, `TIME` being 0.
        :returns: The values shaped `(steps, columns)`, 32-bit floats made into doubles.
        :raises UnsafeDataError: If they would take more memory than the limit allows.
        """
        steps = sum(found.shape[0] for _, found in self.params)
        needed = steps * columns.shape[0] * 8
        if needed > get_array_limit():
            raise UnsafeDataError(
                f"Reading {columns.shape[0]} vectors at {steps} steps takes {needed:,} bytes, over "
                f"the limit of {get_array_limit():,}."
            )

        parts = []
        for number, (handle, found) in enumerate(self.params):
            parts.append(read_params(handle=handle, positions=found, columns=columns))
            if number >= MAXIMUM_OPEN_FILES:
                handle.source.park()

        if not parts:
            return np.empty((0, columns.shape[0]), dtype=np.float64)
        return as_matrix(np.concatenate(parts, axis=0))

    def read_report_numbers(self, *, last_ends_report: Boolean) -> IntArray[OneDimension]:
        """
        Gives, for each step, the number of the report step it ends: the one its `SEQHDR` states if
        the next record is another `SEQHDR` (or the file ends and `last_ends_report` is given),
        and `0` for a step that is followed by another of its own report step.

        :param last_ends_report: Whether the last step of the file ends its report step. The file
            cannot say, as nothing follows it.
        :returns: The numbers, one for each step.
        :raises ValueError: If the file read is an ESMRY.
        """
        if self.column_file is not None:
            raise ValueError("An ESMRY holds its report step numbers already.")

        parts: list[IntArray[OneDimension]] = []
        for number, (handle, positions) in enumerate(self.params):
            numbers = np.zeros(positions.shape[0], dtype=np.int32)
            if positions.shape[0]:
                entries = handle.entries
                headers = entries.positions("SEQHDR")
                stated = np.array(
                    [
                        handle.read(
                            handle.require("SEQHDR", types=(ElementType.INTEGER,), position=at)
                        )[0]
                        for at in headers
                    ],
                    dtype=np.int32,
                )
                ends = np.isin(positions + 1, headers)
                ends[-1] = last_ends_report
                owner = np.searchsorted(headers, positions, side="right") - 1
                report = np.where(owner >= 0, stated[np.maximum(owner, 0)], 0)
                numbers = np.where(ends, report, 0).astype(np.int32)

            if number >= MAXIMUM_OPEN_FILES:
                handle.source.park()
            parts.append(as_whole_vector(numbers))

        if not parts:
            return as_whole_vector(np.zeros(0, dtype=np.int32))
        return as_whole_vector(np.concatenate(parts))

    def read(self, key: str) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        Reads one vector at every step, in the units of the file.

        :param key: The key of the vector, such as `"FOPR"` or `"WBHP:PROD"`.
        :returns: The elapsed times and the values.
        :raises KeyError: If the file has no such vector.
        """
        if key not in self.layout.keys[2:]:
            raise KeyError(f"The summary has no vector {key!r}.")

        matrix = self.read_matrix(
            as_whole_vector(np.array([0, self.layout.keys.index(key)], dtype=np.int64))
        )
        return as_number_vector(matrix[:, 0]), as_number_vector(matrix[:, 1])

    def to_report(self, *, unit_system: UnitSystem | None = None) -> SummaryReport:
        """
        Builds a `SummaryReport` of the vectors of the file, in the units of a model.

        Times are 32-bit floats in the file, so two steps that are very close can have the same
        time: of those, the last stays. A step that is not later than the one before is dropped.
        Both are counted in one warning. A vector that this package has no unit for is kept as it
        is when the model's unit system is the file's, and left out otherwise.

        :param unit_system: The unit system of the model to give values in, that of the file if
            `None`.
        :returns: The report. Each time has a date: the start of the run and the elapsed time.
        """
        file_system = self.layout.unit_system
        target = file_system if unit_system is None else unit_system
        same_system = file_unit_system(target) is file_system

        positions = [0]
        keys: list[str] = []
        factors: list[Number] = []
        left_out: list[str] = []
        for index, key in enumerate(self.layout.keys):
            if index < 2:
                continue

            quantity = quantity_of(key.partition(":")[0])
            if quantity is not None:
                factor = from_file_factor(
                    quantity=quantity, file_system=file_system, unit_system=target
                )
            elif same_system:
                factor = 1.0
            else:
                left_out.append(key)
                continue

            positions.append(index)
            keys.append(key)
            factors.append(factor)

        if left_out:
            logger.warning(
                "The summary vectors %s have no known unit and are left out of a report in %s.",
                left_out[:10],
                target.name,
            )

        matrix = self.read_matrix(as_whole_vector(np.array(positions, dtype=np.int64)))
        if not np.isfinite(matrix[:, 0]).all():
            raise OutputFormatError(f"A time of the summary of {self.files.name!r} is no number.")

        times = matrix[:, 0] * from_file_factor(
            quantity=FileQuantity.TIME, file_system=file_system, unit_system=target
        )
        # The matrix is this call's own, so its values are scaled where they are
        values = matrix[:, 1:]
        values *= np.array(factors, dtype=np.float64)[None, :]

        # Of steps at the same time the last stays: it is the state the run ended the time at
        keep = np.ones(times.shape[0], dtype=np.bool_)
        keep[:-1] = times[1:] > times[:-1]
        kept = np.flatnonzero(keep)
        if kept.shape[0] > 1:
            later = np.ones(kept.shape[0], dtype=np.bool_)
            later[1:] = times[kept][1:] > np.maximum.accumulate(times[kept])[:-1]
            kept = kept[later]

        every_step = kept.shape[0] == times.shape[0]
        if not every_step:
            logger.warning(
                "The summary of %s has %d steps at the time of a later step, or not later than "
                "the one before. They were left out.",
                self.files.name,
                times.shape[0] - kept.shape[0],
            )

        seconds = get_units(FileQuantity.TIME).file_si[file_system]
        dates = [
            date_after(start=self.layout.start_date, seconds=float(value) * float(seconds))
            for value in matrix[kept, 0]
        ]
        # A run normally keeps every step, which needs no second copy of them
        return SummaryReport.from_columns(
            keys=keys,
            times=as_number_vector(times if every_step else times[kept]),
            values=as_matrix(values if every_step else values[kept]),
            dates=dates,
        )

    def close(self) -> None:
        """Closes the files. Closing again does nothing."""
        for handle in self.handles:
            handle.close()
        self.handles = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()


def read_layout(spec: RecordFile) -> tuple[SummaryLayout, Integer]:
    """
    Reads the vectors of a summary specification file. The counts it states are claims: they are
    checked against the records, never used to allocate.

    Vectors whose keyword has no scope (timing and iteration counters) are not read. A file
    without `YEARS` gets its `TIME` in that place, so that the two leading vectors always exist.

    :param spec: The open SMSPEC.
    :returns: The layout, and how many vectors each `PARAMS` record of the file must hold.
    :raises OutputFormatError: If a record is missing or the records disagree in length.
    """

    def read(name: str, *, types: tuple[ElementType, ...], at_least: Integer = 0) -> typing.Any:
        return spec.read(spec.require(name, types=types, at_least=at_least))

    whole = (ElementType.INTEGER,)
    head = read("INTEHEAD", types=whole, at_least=1) if "INTEHEAD" in spec else None
    dimens = read("DIMENS", types=whole, at_least=4)
    keywords = [str(word) for word in read("KEYWORDS", types=TEXT_TYPES)]
    names_record = "WGNAMES" if "WGNAMES" in spec else "NAMES"
    names = (
        [str(word) for word in read(names_record, types=TEXT_TYPES)]
        if names_record in spec
        else None
    )
    numbers = read("NUMS", types=whole).tolist() if "NUMS" in spec else None
    units = [str(word).strip() for word in read("UNITS", types=TEXT_TYPES)]
    start = read("STARTDAT", types=whole, at_least=3).tolist()

    # Some files hold only the day, month and year
    start += [0] * (6 - len(start))
    count = len(keywords)
    if int(dimens[0]) != count or len(units) != count:
        raise OutputFormatError(
            f"The specification states {int(dimens[0])} vectors, but has {count} keywords and "
            f"{len(units)} units."
        )

    if (names is not None and len(names) != count) or (
        numbers is not None and len(numbers) != count
    ):
        raise OutputFormatError(
            "The names and numbers of the specification do not match its keywords."
        )

    if TIME_KEYWORD not in keywords:
        raise OutputFormatError("The summary specification has no TIME vector.")

    if head is None:
        if not any(label for word, label in zip(keywords, units, strict=True) if word != "TIME"):
            logger.warning(
                "The summary specification states no unit system and labels no vector with a "
                "unit, so its values are read as metric."
            )
        # Some files state the units only by their labels
        unit_system = infer_unit_system(
            labels=[
                (quantity, label)
                for word, label in zip(keywords, units, strict=True)
                if (quantity := quantity_of(word)) is not None
                or (quantity := FileQuantity.TIME if word == TIME_KEYWORD else None) is not None
            ]
        )
    else:
        try:
            unit_system = unit_system_of_code(int(head[0]))
        except ValidationError as error:
            raise OutputFormatError(str(error)) from error

    dimensions = (int(dimens[1]), int(dimens[2]), int(dimens[3]))
    try:
        seconds, microseconds = divmod(int(start[5]), 1_000_000)
        date = datetime.datetime(
            start[2], start[1], start[0], start[3], start[4], seconds, microseconds
        )
    except ValueError as error:
        raise OutputFormatError("The start date of the specification is not a date.") from error

    found: dict[str, tuple[int, VectorName]] = {}
    ordered: list[str] = []
    for position, word in enumerate(keywords):
        if word in (TIME_KEYWORD, YEARS_KEYWORD):
            vector = VectorName(mnemonic=word, scope=VectorScope.FIELD)
            key = word
        else:
            try:
                scope = VectorScope(word[:1])
            except ValueError:
                continue

            vector = VectorName(
                mnemonic=word,
                scope=scope,
                name=NO_NAME if names is None else names[position],
                number=NO_NUMBER if numbers is None else int(numbers[position]),
            )
            try:
                key = build_key(vector=vector, dimensions=dimensions)
            except ZeroDivisionError:
                continue

        if key in found:
            logger.warning("The summary has the vector %s twice. The first is kept.", key)
            continue
        found[key] = (position, vector)
        ordered.append(key)

    if YEARS_KEYWORD not in found:
        found[YEARS_KEYWORD] = (
            found[TIME_KEYWORD][0],
            VectorName(mnemonic=YEARS_KEYWORD, scope=VectorScope.FIELD),
        )
        ordered.insert(1, YEARS_KEYWORD)

    leading = [TIME_KEYWORD, YEARS_KEYWORD]
    ordered = leading + [key for key in ordered if key not in leading]
    layout = SummaryLayout(
        unit_system=unit_system,
        dimensions=dimensions,
        start_date=date,
        vectors=tuple(found[key][1] for key in ordered),
        units=tuple(units[found[key][0]] for key in ordered),
        keys=tuple(ordered),
        columns=tuple(found[key][0] for key in ordered),
    )
    return layout, count


def read_params(
    *,
    handle: RecordFile,
    positions: IntArray[OneDimension],
    columns: IntArray[OneDimension],
) -> NumberArray[TwoDimensions]:
    """
    Picks some vectors out of every `PARAMS` record of a file. The file is read in pieces of 8 MB
    and the words are picked out of each piece, or, when a record is over 64 KB, only the words
    asked for are read.

    :param handle: The open file of values.
    :param positions: The positions of its `PARAMS` records among its records.
    :param columns: The positions of the vectors in a record.
    :returns: The values shaped `(records, columns)`.
    :raises OutputFormatError: If the file ends inside a record.
    """
    steps = positions.shape[0]
    out = np.empty((steps, columns.shape[0]), dtype=np.float64)
    if not steps or not columns.shape[0]:
        return out

    entries = handle.entries
    # Where a word is can only be worked out for blocks of the usual size
    if handle.formatted or not entries.regular[positions].all():
        for row, position in enumerate(positions.tolist()):
            out[row] = np.asarray(handle.read(entries[position]))[columns]
        return out

    data_offsets = entries.data_offsets[positions]
    ends = entries.ends[positions]
    word = 4
    # The first marker of a record is 4 bytes, and every block of 1000 elements adds two more
    inside = word * (columns + 2 * (columns // 1000)) + 4
    order = handle.byte_order
    # The markers of the first and the last block of each record, which is of `count` words
    counts = entries.counts[positions]
    head = word * np.minimum(counts, 1000)
    tail = word * ((counts - 1) % 1000 + 1)
    if int((ends - data_offsets).max()) > WORD_READ_ROW_BYTES:
        for row in range(steps):
            for offset, size in (
                (int(data_offsets[row]), int(head[row])),
                (int(ends[row]) - word, int(tail[row])),
            ):
                raw = handle.source.read_bytes(offset=offset, size=word)
                if len(raw) != word or np.frombuffer(raw, dtype=f"{order}i4")[0] != size:
                    raise OutputFormatError("A PARAMS record has a wrong block marker.")

            for slot, offset in enumerate(inside.tolist()):
                raw = handle.source.read_bytes(offset=data_offsets[row] + offset, size=word)
                if len(raw) != word:
                    raise OutputFormatError("The file ends inside a PARAMS record.")
                out[row, slot] = np.frombuffer(raw, dtype=f"{order}f4")[0]
        return out

    first = 0
    while first < steps:
        last = first
        while last + 1 < steps and ends[last + 1] - data_offsets[first] <= PIECE_BYTES:
            last += 1

        start = data_offsets[first]
        raw = handle.source.read_bytes(offset=start, size=ends[last] - start)
        if len(raw) != ends[last] - start:
            raise OutputFormatError("The file ends inside a PARAMS record.")

        words = np.frombuffer(raw, dtype=f"{order}f4")
        markers = np.frombuffer(raw, dtype=f"{order}i4")
        opening = (data_offsets[first : last + 1] - start) // word
        closing = (ends[first : last + 1] - start) // word - 1
        if (markers[opening] != head[first : last + 1]).any() or (
            markers[closing] != tail[first : last + 1]
        ).any():
            raise OutputFormatError("A PARAMS record has a wrong block marker.")

        index = (data_offsets[first : last + 1, None] - start + inside[None, :]) // word
        out[first : last + 1] = words[index]
        first = last + 1
    return out
