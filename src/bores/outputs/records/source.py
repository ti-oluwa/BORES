"""A file that is read at given positions, the way a record file is, with no mapping in memory."""

import os
import typing

from typing_extensions import Self

from bores.files.names import to_path
from bores.files.operations import open_regular_file
from bores.types import Integer, PathOrStr

__all__ = ["PositionalFile", "positioned_read"]


def positioned_read(*, descriptor: int, size: Integer, offset: Integer) -> bytes:
    """
    Reads once from a position. Where the system has no positioned read (Windows), the position of
    the descriptor is moved first, so there one reader of a file must not be used by two threads.

    :param descriptor: The open file.
    :param size: How many bytes to ask for.
    :param offset: Where to start.
    :returns: The bytes read, fewer than asked for at the end of the file.
    """
    if hasattr(os, "pread"):
        return os.pread(descriptor, int(size), int(offset))

    os.lseek(descriptor, offset, os.SEEK_SET)  # type: ignore[arg-type]
    return os.read(descriptor, size)  # type: ignore[arg-type]


class PositionalFile:
    """
    A regular file open for reading at given positions.

    Reads never move a shared position, and never map the file, so a file that another process
    cuts short raises an error here and not a signal. Every read of the bytes of a record file
    goes through `read_into` or `read_bytes`, so a test can count them by wrapping those two.
    """

    def __init__(self, path: PathOrStr) -> None:
        """
        :param path: The file.
        :raises UnsafeDataError: If it is not a regular file.
        :raises OSError: If it cannot be opened.
        """
        self.path = to_path(path)
        """The file."""

        self.descriptor: int | None = None
        """The open descriptor, `None` once closed."""

        self.descriptor, _ = open_regular_file(self.path)

        self.parked = False
        """Whether the descriptor was given up until the next read."""

    @property
    def size(self) -> Integer:
        """The size of the file now, in bytes."""
        return os.fstat(self.get_descriptor()).st_size

    def get_descriptor(self) -> int:
        """
        Gives the open descriptor.

        :returns: The descriptor.
        :raises ValueError: If the file is closed.
        """
        if self.descriptor is None and self.parked:
            self.descriptor, _ = open_regular_file(self.path)
            self.parked = False
        if self.descriptor is None:
            raise ValueError(f"The file {str(self.path)!r} is closed.")
        return self.descriptor

    def read_bytes(self, *, offset: Integer, size: Integer) -> bytes:
        """
        Reads up to a number of bytes from a position.

        :param offset: Where to start.
        :param size: How many bytes to ask for.
        :returns: The bytes, fewer than asked for if the file ends first.
        """
        descriptor = self.get_descriptor()
        pieces: list[bytes] = []
        position = int(offset)
        wanted = int(size)
        while wanted > 0:
            piece = positioned_read(descriptor=descriptor, size=wanted, offset=position)
            if not piece:
                break

            pieces.append(piece)
            position += len(piece)
            wanted -= len(piece)
        return pieces[0] if len(pieces) == 1 else b"".join(pieces)

    def read_into(self, *, offset: Integer, buffer: typing.Any) -> Integer:
        """
        Reads from a position into a buffer that is given, without making a copy of the bytes.

        :param offset: Where to start.
        :param buffer: A writable buffer of bytes, such as a `memoryview` of a NumPy array.
        :returns: How many bytes were read, fewer than the buffer holds if the file ends first.
        """
        descriptor = self.get_descriptor()
        view = memoryview(buffer).cast("B")
        done = 0
        total = len(view)
        while done < total:
            if hasattr(os, "preadv"):
                got = os.preadv(descriptor, [view[done:]], offset + done)
            else:  # pragma: no cover - Windows has no positioned read into a buffer
                piece = positioned_read(
                    descriptor=descriptor, size=total - done, offset=offset + done
                )
                got = len(piece)
                view[done : done + got] = piece

            if got == 0:
                break
            done += got
        return done

    def park(self) -> None:
        """
        Gives up the descriptor until the next read opens the file again, for a reader of more
        files than the system lets be open at once.
        """
        if self.descriptor is not None:
            self.close()
            self.parked = True

    def close(self) -> None:
        """Closes the file. Closing it again does nothing."""
        self.parked = False
        if self.descriptor is not None:
            descriptor, self.descriptor = self.descriptor, None
            os.close(descriptor)

    def __del__(self) -> None:
        try:
            self.close()
        except OSError:
            pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()
