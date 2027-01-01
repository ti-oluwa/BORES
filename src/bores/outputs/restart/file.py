"""
A restart file read back record by record.
"""

import typing

import numpy as np
from typing_extensions import Self

from bores.errors import OutputFormatError
from bores.files.names import to_path
from bores.outputs.records import ElementType, RecordFile
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
)

__all__ = [
    "RestartFile",
]


class RestartFile:
    """
    A restart file read back: the groups it holds, found by the numbers of their report steps,
    and the arrays of each read when they are asked for. Close it when done.
    """

    def __init__(self, path: PathOrStr) -> None:
        """
        :param path: The restart file, binary or text.
        :raises OutputFormatError: If the file is damaged or a group has no `DOUBHEAD`.
        """
        self.file = RecordFile(path)
        """The records of the file."""

        try:
            self.starts = self.file.entries.positions("SEQNUM")
            """The position of the first record of each group."""

            # The file of one report step has no `SEQNUM`, and its number is in its name
            numbered = self.starts.shape[0] > 0
            if not numbered:
                self.starts = self.file.entries.positions("INTEHEAD")

            # Each group's records are those between its first and that of the next, so that a
            # group that lacks one cannot be given that of another
            following = np.append(self.starts[1:], len(self.file.entries))
            head_places, complete = self.find_in_groups("DOUBHEAD", following=following)  # type: ignore[arg-type]
            end_places, ended = self.find_in_groups("ENDSOL", following=following)  # type: ignore[arg-type]
            complete &= ended  # type: ignore[operator]

            # The last group is not served if it was cut off before its end
            if complete.shape[0] and not complete[-1]:
                self.starts = self.starts[:-1]
                head_places, end_places = head_places[:-1], end_places[:-1]
                complete = complete[:-1]

            if not complete.all():
                raise OutputFormatError(
                    f"A group of {str(path)!r} has no `DOUBHEAD` or no `ENDSOL`."
                )

            self.ends = self.file.entries.positions("ENDSOL")[end_places]
            """The position of the last record of each group."""

            suffix = to_path(path).suffix[2:]
            if numbered:
                found = [
                    self.file.require("SEQNUM", types=(ElementType.INTEGER,), position=position)
                    for position in self.starts
                ]
                numbers = [self.file.read(entry)[0] for entry in found]
            else:
                numbers = [int(suffix) if suffix.isdigit() else 0] * self.starts.shape[0]

            self.sequences = np.array(numbers, dtype=np.int64)
            """The number of the report step of each group."""

            heads = [
                self.file.require("DOUBHEAD", types=(ElementType.DOUBLE,), position=position)
                for position in self.file.entries.positions("DOUBHEAD")[head_places]
            ]
            self.times = np.array(
                [self.file.read(entry, start=0, stop=1)[0] for entry in heads], dtype=np.float64
            )
            """The elapsed time of each group, in the unit of the file."""
        except BaseException:
            self.file.close()
            raise

    def find_in_groups(
        self, name: str, *, following: IntArray[OneDimension]
    ) -> tuple[IntArray[OneDimension], NumberArray[OneDimension]]:
        """
        Finds the first record of a name in each group.

        :param name: The name.
        :param following: The position of the first record after each group.
        :returns: Which of the records of that name each group's is, and whether it has one.
        """
        positions = self.file.entries.positions(name)
        places = np.searchsorted(positions, self.starts)
        # A place past the last record is given one that is in no group
        padded = np.append(positions, len(self.file.entries))
        return places, padded[places] < following  # type: ignore[return-value]

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    def find(self, name: str, *, group: Integer) -> Integer | None:
        """
        Finds a record of one group.

        :param name: The name of the record.
        :param group: The position of the group in the file, from 0.
        :returns: The position of the record among the records, `None` if the group has none.
        """
        inside = self.find_all(name, group=group)
        return inside[0] if inside.shape[0] else None

    def find_all(self, name: str, *, group: Integer) -> IntArray[OneDimension]:
        """
        Finds every record of a name in one group.

        :param name: The name of the record.
        :param group: The position of the group in the file, from 0.
        :returns: The positions of the records among the records, in the order of the file.
        """
        positions = self.file.entries.positions(name)
        low, high = self.starts[group], self.ends[group]
        return positions[(positions >= low) & (positions <= high)]  # type: ignore[return-value]

    def read(self, name: str, *, group: Integer) -> typing.Any:
        """
        Reads one record of one group.

        :param name: The name of the record.
        :param group: The position of the group in the file, from 0.
        :returns: The elements of the record.
        :raises KeyError: If the group has no such record.
        """
        position = self.find(name, group=group)
        if position is None:
            raise KeyError(f"Group {group} of the restart file has no record {name!r}.")
        return self.file.read(self.file.entries[position])

    def cut_after(
        self, *, time: Number, tolerance: Number = 1e-9
    ) -> tuple[Integer, Integer, Integer]:
        """
        Finds where to cut the file back to keep the groups up to a time.

        :param time: The elapsed time to keep up to, in the unit of the file.
        :param tolerance: How much later than `time`, relatively, a group may be and be kept.
        :returns: The number of groups kept, the number of the report step of the last of them
            (`-1` if none), and the byte offset where the last kept group ends (`0` if none).
        """
        limit = time + abs(time) * tolerance + 1e-12
        kept = np.searchsorted(self.times, limit, side="right")
        if kept == 0:
            return 0, -1, 0

        end = self.file.entries.ends[self.ends[kept - 1]]
        return kept, self.sequences[kept - 1], int(end)

    def cut_at(self, *, kept: Integer) -> tuple[Integer, Integer]:
        """
        Finds where to cut the file back to keep a number of its groups.

        :param kept: How many groups to keep.
        :returns: The number of the report step of the last of them (`-1` if none), and the byte
            offset where it ends (`0` if none).
        """
        if kept <= 0:
            return -1, 0
        end = self.file.entries.ends[self.ends[kept - 1]]
        return int(self.sequences[kept - 1]), int(end)

    def close(self) -> None:
        """Closes the file."""
        self.file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()
