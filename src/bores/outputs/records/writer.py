"""
Writing a record file: appended group by group, or whole and in one atomic step.

`RecordWriter` gathers the records of a group (one time step, one report step) and hands them to
the operating system in order on `commit`. A killed process can leave only the last group
partial and never touches an earlier one, and the next writer cuts the partial group off.
`write_records` writes a small file whole through a temporary file, so a reader sees the complete
old file or the complete new one.
"""

import contextlib
import io
import os
import time as clock
import typing

import attrs
from typing_extensions import Self

from bores.errors import OutputFormatError, ValidationError
from bores.files.names import to_path
from bores.files.operations import atomic_write
from bores.files.safety import open_binary_file_for_update, open_new_binary_file
from bores.outputs.records.binary import (
    BIG_ENDIAN,
    encode_header,
    iter_encoded_blocks,
    new_buffer,
    prepare_numeric,
)
from bores.outputs.records.formatted import encode_header_line, encode_values
from bores.outputs.records.reader import RecordFile
from bores.outputs.records.types import (
    MAXIMUM_ELEMENTS_PER_HEADER,
    ElementType,
    Record,
    RecordValues,
    element_bytes,
)
from bores.types import Boolean, Integer, Number, PathOrStr

__all__ = ["RecordWriter", "write_records"]

GROUP_FLUSH_BYTES = 4 * 1024 * 1024
"""Bytes of a group gathered in memory before they are handed to the file."""


@attrs.frozen(kw_only=True, slots=True)
class PendingRecord:
    """A record that was added to a group and is not written yet."""

    name: str
    """The name of the record."""

    element_type: ElementType
    """The type its elements are written as."""

    element_size: Integer
    """Bytes of one element."""

    count: Integer
    """How many elements it has."""

    values: typing.Any
    """The elements: an array that is read when the group is committed, or a list of strings."""


def prepare_record(
    *,
    name: str,
    values: RecordValues | None,
    element_type: ElementType,
    element_size: Integer | None,
) -> PendingRecord:
    """
    Checks the elements of a record and works out its count and element size.

    :param name: The name of the record.
    :param values: The elements.
    :param element_type: The type they are written as.
    :param element_size: The characters of one element of a `STRING` record. Not used for the
        other types.
    :returns: The record, ready to be written.
    :raises ValidationError: If a message has elements, a string record has no width or a string
        does not fit it, or a number does not fit the type.
    """
    if element_type is ElementType.MESSAGE:
        if values is not None and len(values) != 0:  # type: ignore[arg-type]
            raise ValidationError(f"The record {name!r} is a message and cannot have elements.")
        return PendingRecord(
            name=name, element_type=element_type, element_size=0, count=0, values=None
        )

    if values is None:
        raise ValidationError(f"The record {name!r} needs its elements.")

    if element_type in (ElementType.CHARACTER, ElementType.STRING):
        strings = [str(value) for value in values]
        if element_type is ElementType.STRING:
            if element_size is None:
                raise ValidationError(f"The string record {name!r} needs an `element_size`.")
            size = int(element_size)
        else:
            size = element_bytes(element_type=element_type, element_size=0)
        prepared: typing.Any = strings
        count = len(strings)
    else:
        size = element_bytes(element_type=element_type, element_size=0)
        prepared = prepare_numeric(values=values, element_type=element_type, name=name)
        count = prepared.shape[0]

    if count > MAXIMUM_ELEMENTS_PER_HEADER:
        raise ValidationError(f"The record {name!r} has {count:,} elements, which is too many.")
    return PendingRecord(
        name=name, element_type=element_type, element_size=size, count=count, values=prepared
    )


def write_record(
    *,
    file: typing.BinaryIO,
    record: PendingRecord,
    formatted: Boolean,
    buffers: dict[ElementType, typing.Any],
) -> None:
    """
    Writes one record: its header and its data blocks.

    :param file: The file, open for writing bytes.
    :param record: The record.
    :param formatted: Whether to write text.
    :param buffers: Buffers to reuse, by element type, which this fills as it needs them.
    """
    if formatted:
        file.write(
            encode_header_line(
                name=record.name,
                count=record.count,
                element_type=record.element_type,
                element_size=record.element_size,
            )
        )
        for text in encode_values(
            values=record.values,
            element_type=record.element_type,
            element_size=record.element_size,
            name=record.name,
        ):
            file.write(text)
        return

    file.write(
        encode_header(
            name=record.name,
            count=record.count,
            element_type=record.element_type,
            element_size=record.element_size,
        )
    )
    buffer = None
    if record.element_type not in (
        ElementType.CHARACTER,
        ElementType.STRING,
        ElementType.MESSAGE,
    ):
        buffer = buffers.get(record.element_type)
        if buffer is None:
            buffer = buffers[record.element_type] = new_buffer(record.element_type)

    for piece in iter_encoded_blocks(
        values=record.values,
        element_type=record.element_type,
        element_size=record.element_size,
        name=record.name,
        buffer=buffer,
    ):
        file.write(piece)


class RecordWriter:
    """
    Appends records to a file in whole groups, so that a killed run loses at most the last one.

    Add the records of a group with `add`, then `commit` writes them in order and flushes. The
    values of an array are read at `commit`, so do not change an array between `add` and `commit`.
    There is one writer for a file: take a lock outside this class.
    """

    def __init__(
        self,
        path: PathOrStr,
        *,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        group_end: str | None = None,
        overwrite: Boolean = False,
        sync_interval: Number = 30.0,
    ) -> None:
        """
        Opens a file for writing. A new file must not exist yet, and a link of its name is never
        followed.

        :param path: The file.
        :param formatted: Whether to write text.
        :param append: Continue a file that is there, after cutting off what is not a whole
            group. A file that is not there is made.
        :param keep_until: With `append`, a byte offset at the end of a record to cut the file
            back to, to drop the groups after it, such as the steps after a restart. Must be
            where a record ends.
        :param group_end: With `append`, the name of the record that ends a group (`"PARAMS"`
            for a summary file). A last group that does not end with it is cut off. Without it
            the file is cut only to its last whole record.
        :param overwrite: Without `append`, replace a file that is there.
        :param sync_interval: Seconds between the times the file is forced to disk, besides on
            close. A power cut loses at most that much of a run.
        :raises FileExistsError: If the file is there, and neither `append` nor `overwrite` is
            given.
        :raises OutputFormatError: If an appended file is not of the form asked for, or is
            written in the other byte order, or is damaged.
        :raises ValidationError: If `keep_until` is not where a record ends.
        :raises OSError: If the file cannot be opened.
        """
        self.path = to_path(path)
        """The file."""

        self.formatted = bool(formatted)
        """Whether the file is text."""

        self.sync_interval = float(sync_interval)
        """Seconds between forced writes to disk."""

        self.pending: list[PendingRecord] = []
        """The records of the group that is being gathered."""

        self.buffers: dict[ElementType, typing.Any] = {}
        """Buffers of blocks, reused for every record of a type."""

        self.last_sync = clock.monotonic()
        """When the file was last forced to disk."""

        self.committed_end: Integer = 0
        """Where the last committed group ends."""

        self.group = io.BytesIO()
        """The bytes of the group being committed that are not yet handed to the file."""

        self.damaged: Boolean = False
        """Whether the last failed commit could not cut the file back to `committed_end`."""

        self.file: typing.BinaryIO | None = None
        """The open file, `None` once closed."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if append:
            self.open_for_append(keep_until=keep_until, group_end=group_end)
        else:
            if overwrite:
                with contextlib.suppress(FileNotFoundError):
                    self.path.unlink()
            self.file = open_new_binary_file(self.path, buffering=0)

        self.file = typing.cast("typing.BinaryIO", self.file)

    def open_for_append(self, *, keep_until: Integer | None, group_end: str | None) -> None:
        """
        Opens an existing file and cuts it back to a whole group.

        :param keep_until: A byte offset at the end of a record to cut back to, or `None`.
        :param group_end: The name of the record that ends a group, or `None`.
        :raises OutputFormatError: If the file is not of the form asked for or not big-endian.
        :raises ValidationError: If `keep_until` is not where a record ends.
        """
        cut = 0
        if self.path.exists() and self.path.stat().st_size:
            with RecordFile(self.path) as existing:
                if existing.formatted != self.formatted:
                    raise OutputFormatError(
                        f"Cannot append to {str(self.path)!r}: it is "
                        f"{'text' if existing.formatted else 'binary'}."
                    )

                if existing.byte_order != BIG_ENDIAN:
                    raise OutputFormatError(
                        f"Cannot append to {str(self.path)!r}: it is not big-endian."
                    )

                cut = int(existing.valid_end)
                if group_end is not None:
                    ends = existing.entries.positions(group_end)
                    cut = int(existing.entries.ends[ends[-1]]) if ends.shape[0] else 0

                if keep_until is not None:
                    boundaries = {0, *existing.entries.ends.tolist()}
                    if int(keep_until) not in boundaries:
                        raise ValidationError(
                            f"Cannot keep {self.path} until byte {keep_until}: no record ends there."
                        )
                    cut = min(cut, int(keep_until))

        file = open_binary_file_for_update(self.path, buffering=0)
        try:
            file.truncate(cut)
            file.seek(cut)
        except BaseException:
            file.close()
            raise

        self.file = file
        self.committed_end = cut

    def add(
        self,
        *,
        name: str,
        values: RecordValues | None = None,
        element_type: ElementType,
        element_size: Integer | None = None,
    ) -> None:
        """
        Adds a record to the group being gathered. The element type is always given by the
        caller: guessing it from the array would let a `float64` array become `DOUB` where
        readers expect `REAL`.

        :param name: The name, of up to 8 ASCII characters.
        :param values: The elements, `None` for a message.
        :param element_type: The type they are written as.
        :param element_size: The characters of one element of a `STRING` record.
        :raises ValidationError: If the elements do not fit the type.
        """
        self.pending.append(
            prepare_record(
                name=name,
                values=values,
                element_type=element_type,
                element_size=element_size,
            )
        )

    def commit(self) -> None:
        """
        Writes the group that was gathered, in order, and flushes it. The file is forced to disk
        if `sync_interval` seconds have passed since it last was. If a write fails, the file is
        cut back to the end of the last group and the error is raised, so no partial group stays.
        If the cut itself fails, the next commit tries it again before writing, or raises.

        :raises ValidationError: If a value does not fit the type of the file.
        :raises OSError: If the disk refuses the write.
        """
        file = self.get_file()
        records, self.pending = self.pending, []
        if self.damaged:
            self.cut_back(file=file)

        try:
            for record in records:
                write_record(
                    file=typing.cast("typing.BinaryIO", self.group),
                    record=record,
                    formatted=self.formatted,
                    buffers=self.buffers,
                )
                if self.group.tell() >= GROUP_FLUSH_BYTES:
                    self.hand_over(file=file)

            self.hand_over(file=file)
        except BaseException:
            self.group.seek(0)
            self.group.truncate(0)
            try:
                self.cut_back(file=file)
            except OSError:
                self.damaged = True
            raise

        self.committed_end = file.tell()
        if clock.monotonic() - self.last_sync >= self.sync_interval:
            self.sync()

    def hand_over(self, *, file: typing.BinaryIO) -> None:
        """
        Writes the bytes gathered for the group to the file, all of them, and empties the
        gathered bytes. The file is not buffered, so a failure leaves nothing in memory.

        :param file: The open file.
        :raises OSError: If the disk refuses the write.
        """
        with self.group.getbuffer() as view:
            written = 0
            while written < len(view):
                with view[written:] as rest:
                    count = file.write(rest)
                if not count:
                    raise OSError(f"The write to {str(self.path)!r} made no progress.")
                written += count
        self.group.seek(0)
        self.group.truncate(0)

    def cut_back(self, *, file: typing.BinaryIO) -> None:
        """
        Cuts the file back to the end of the last committed group and clears `damaged`.

        :param file: The open file.
        :raises OSError: If the file cannot be cut, in which case `damaged` stays set.
        """
        os.ftruncate(file.fileno(), int(self.committed_end))
        file.seek(int(self.committed_end))
        self.damaged = False

    def sync(self) -> None:
        """Forces what was written to disk."""
        file = self.get_file()
        file.flush()
        os.fsync(file.fileno())
        self.last_sync = clock.monotonic()

    def get_file(self) -> typing.BinaryIO:
        """
        Gives the open file.

        :returns: The file.
        :raises ValueError: If the writer is closed.
        """
        if self.file is None:
            raise ValueError(f"The writer of {str(self.path)!r} is closed.")
        return self.file

    def close(self) -> None:
        """Forces the file to disk and closes it. A group that was not committed is dropped."""
        if self.file is None:
            return

        file, self.file = self.file, None
        self.pending = []
        try:
            file.flush()
            os.fsync(file.fileno())
        finally:
            file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()


def write_records(
    *,
    path: PathOrStr,
    records: typing.Iterable[Record],
    formatted: Boolean = False,
) -> None:
    """
    Writes a whole file in one atomic step: readers see the complete old file or the complete
    new one, and a failed write leaves the old one as it was.

    :param path: The file, which is replaced if it is there.
    :param records: The records, in order.
    :param formatted: Whether to write text.
    :raises ValidationError: If a record does not fit its type.
    :raises OSError: If the disk refuses the write.
    """
    path = to_path(path)
    # `atomic_write` writes through a link, which in a directory others can write to may point at
    # any file of the user's
    if path.is_symlink():
        path.unlink()

    buffers: dict[ElementType, typing.Any] = {}
    with atomic_write(path) as handle:
        for record in records:
            pending = prepare_record(
                name=record.name,
                values=record.values,
                element_type=record.element_type,
                element_size=record.element_size or None,
            )
            write_record(
                file=typing.cast("typing.BinaryIO", handle),
                record=pending,
                formatted=formatted,
                buffers=buffers,
            )
