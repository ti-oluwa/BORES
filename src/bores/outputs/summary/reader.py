"""
Reads summary files back, and gives their vectors or a `SummaryReport`.
"""

import datetime
import logging
import typing
from pathlib import Path

import numpy as np
from typing_extensions import Self

from bores.errors import OutputFormatError, UnsafeDataError, ValidationError
from bores.files.names import to_path
from bores.outputs.keywords import (
    NO_NAME,
    NO_NUMBER,
    VectorName,
    VectorScope,
    build_key,
    quantity_of,
)
from bores.outputs.naming import CaseFiles, OutputFile, SeparateFile
from bores.outputs.records import ElementType, RecordFile
from bores.outputs.records.index import TYPE_CODES
from bores.outputs.records.shapes import as_matrix, as_number_vector, as_whole_vector
from bores.outputs.restart import date_after
from bores.outputs.summary.layout import (
    TEXT_TYPES,
    TIME_KEYWORD,
    YEARS_KEYWORD,
    SummaryLayout,
)
from bores.outputs.units import (
    FileQuantity,
    file_unit_system,
    from_file_factor,
    get_units,
    infer_unit_system,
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
    "MAXIMUM_OPEN_FILES",
    "SummaryFile",
    "read_layout",
]

logger = logging.getLogger(__name__)


MAXIMUM_OPEN_FILES: Integer = 64
"""The most values files a reader keeps open. A case may have one for each report step, thousands
in all."""


PIECE_BYTES: Integer = 8 * 1024 * 1024
"""How much of a summary file is read at once to pick one vector out of every step."""


WORD_READ_ROW_BYTES: Integer = 64 * 1024
"""A step larger than this is read word by word, since reading all of it would waste the read."""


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


class SummaryFile:
    """
    The summary of a case, read from its files: an SMSPEC with an UNSMRY (or the files of the
    separate report steps), or an ESMRY alone. Only the records are indexed when it opens, and a
    vector is read from the file when it is asked for, so one vector of a long run does not read
    the others. Close it when done, or use it as a context manager.
    """

    def __init__(
        self, path: PathOrStr, *, maximum_open_files: Integer = MAXIMUM_OPEN_FILES
    ) -> None:
        """
        :param path: Any file of the case, such as `run/CASE.UNSMRY`, or `run/CASE` alone. An
            `.ESMRY` is read as it is. Otherwise the SMSPEC is read, with the text or binary
            UNSMRY, or the files of the separate report steps if there is no UNSMRY.
        :param maximum_open_files: The most values files kept open. A case that writes one for each
            report step may have thousands, and those past this number are opened again for each
            read.
        :raises ValidationError: If `maximum_open_files` is below 1.
        :raises FileNotFoundError: If the files of the case are not there.
        :raises OutputFormatError: If a file is damaged, or the specification and the values
            disagree.
        """
        if maximum_open_files < 1:
            raise ValidationError(f"`maximum_open_files` is at least 1, not {maximum_open_files}.")

        self.maximum_open_files = maximum_open_files
        """The most values files kept open."""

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
            if number >= self.maximum_open_files:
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
            if number >= self.maximum_open_files:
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

            if number >= self.maximum_open_files:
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
