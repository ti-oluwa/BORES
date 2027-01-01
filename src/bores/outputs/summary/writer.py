"""
Writes summary files: step by step as a run goes, or whole from a `SummaryReport`.
"""

import datetime
import logging
import os
import typing
from pathlib import Path

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.logs.utils import warn_once
from bores.outputs.naming import CaseFiles, OutputFile, to_file_text
from bores.outputs.records import ElementType, Record, RecordWriter, write_records
from bores.outputs.records.shapes import as_matrix, as_number_vector
from bores.outputs.summary.layout import (
    SummaryLayout,
    build_layout,
    factors_for,
    layout_records,
    years_per_file_time,
)
from bores.schedule.summary import SummaryReport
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

__all__ = [
    "SummaryWriter",
    "collect_columns",
    "write_column_records",
    "write_column_summary",
    "write_summary_files",
]

logger = logging.getLogger(__name__)


BATCH_STEPS: Integer = 256
"""How many steps are handed to the system together when a finished report is written."""


COLUMN_BATCH_BYTES: Integer = 8 * 1024 * 1024
"""The most bytes of values the column summary reads at once."""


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
    :param batch_steps: How many steps are handed to the system together, at least 1. More of
        them write faster and hold more in memory.
    :returns: The paths written: the SMSPEC, the UNSMRY, and the ESMRY if asked.
    :raises FileExistsError: If a file is there and `overwrite` is not given.
    :raises ValidationError: If a value does not fit its field, a key is not in the report, or
        `batch_steps` is below 1.
    """
    if batch_steps < 1:
        raise ValidationError(f"`batch_steps` is at least 1, not {batch_steps}.")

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
    with SummaryWriter(
        layout=layout,
        model_unit_system=unit_system,
        path=targets[1],
        formatted=formatted,
        overwrite=True,
    ) as writer:
        for row in range(table.times.shape[0]):
            writer.add_step(time=table.times[row], values=table.values[row], commit=False)
            if (row + 1) % batch_steps == 0:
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
