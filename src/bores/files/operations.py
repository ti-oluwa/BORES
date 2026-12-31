"""Helpers for files that both the serialization and the simulation packages write."""

import contextlib
import errno
import os
import shutil
import stat
import sys
import time as clock
import typing
import uuid
from pathlib import Path

from bores.errors import UnsafeDataError
from bores.types import Integer

__all__ = [
    "OPEN_FILE_DELAYS",
    "atomic_write",
    "keep_mode",
    "open_regular_file",
    "read_file_bytes",
    "read_regular_file",
    "retry_while_open",
    "sync_directory",
    "sync_file",
]

T = typing.TypeVar("T")

OPEN_FILE_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
"""Seconds between the tries of `retry_while_open`. A virus scanner or an indexer that looks at a new
file is done with it in less."""


def retry_while_open(action: typing.Callable[[], T], *, platform: str = sys.platform) -> T:
    """
    Replaces or removes a file that another program may have open. Windows refuses that, where other
    systems do not mind, so there it is tried for about a second.

    :param action: What to do.
    :param platform: `sys.platform` of the machine.
    :returns: What `action` returns.
    :raises PermissionError: If the file is still open.
    """
    if platform == "win32":
        for delay in OPEN_FILE_DELAYS:
            try:
                return action()
            except PermissionError:
                clock.sleep(delay)
    return action()


def read_file_bytes(path: Path, *, platform: str = sys.platform) -> bytes:
    """
    Reads a whole file that another process may replace at that moment. Windows refuses to open a
    file in the instant it is being replaced (one `PermissionError` in 248 loads of a JSON store
    that was dumped to meanwhile), so there the read is tried for about a second.

    :param path: The file.
    :param platform: `sys.platform` of the machine.
    :returns: The content.
    :raises PermissionError: If the file stays refused.
    :raises FileNotFoundError: If the file is missing.
    """
    return retry_while_open(path.read_bytes, platform=platform)


def open_regular_file(path: Path) -> tuple[int, int]:
    """
    Opens a file for reading that has to be a regular file. The type is that of the file that is
    opened, so a name that is swapped for a link or a pipe between a check and the read is not
    read: a pipe is never waited for, and a device is never read.

    :param path: The file.
    :returns: The open descriptor, which the caller closes, and the size of the file in bytes.
    :raises UnsafeDataError: If the file is not a regular file.
    :raises OSError: If the file cannot be opened.
    """
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise UnsafeDataError(f"Cannot read {str(path)!r}: it is not a regular file.")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor, status.st_size


def read_regular_file(path: Path, *, maximum_bytes: Integer) -> bytes:
    """
    Reads a file that has to be a regular file of a limited size. The type and the size are those
    of the file that is opened, so a name that is swapped for a link or a pipe between a check and
    the read is not read: a pipe is never waited for, and a device is never read. Only as many
    bytes as the file has are asked for, so a large limit allocates nothing.

    :param path: The file.
    :param maximum_bytes: The most bytes the file may hold.
    :returns: The content.
    :raises UnsafeDataError: If the file is not a regular file, or has more than `maximum_bytes`.
    :raises OSError: If the file cannot be opened or read.
    """
    descriptor, size = open_regular_file(path)
    try:
        if size > maximum_bytes:
            raise UnsafeDataError(
                f"Cannot read {str(path)!r}: it has {size:,} bytes, over the limit of "
                f"{maximum_bytes:,}."
            )
        with open(descriptor, "rb", closefd=False) as file:
            # Only as many bytes as the file has, and one more to see that it did not grow past
            # the limit meanwhile, so that a large limit allocates nothing
            data = file.read(min(maximum_bytes, size) + 1)
    finally:
        os.close(descriptor)

    if len(data) > maximum_bytes:
        raise UnsafeDataError(
            f"Cannot read {str(path)!r}: it is over the limit of {maximum_bytes:,} bytes."
        )
    return data


def refresh_directory(path: Path, *, platform: str = sys.platform) -> None:
    """
    Makes the machine ask the file server for the current content of a directory. An NFS client
    remembers that a name was missing for up to 30 seconds, also after another host made it, and
    opening the directory is what makes it ask again. Where it does no harm and nothing is cached
    (a local disk) this costs one system call. Windows cannot open a directory, so there it does
    nothing.

    :param path: The directory. A missing one, or one that cannot be opened, is left alone.
    :param platform: `sys.platform` of the machine.
    """
    if platform == "win32":
        return
    with contextlib.suppress(OSError):
        os.close(os.open(path, os.O_RDONLY))


def exists_now(path: Path, *, platform: str = sys.platform) -> bool:
    """
    Whether a file or directory exists, even if another host made it a moment ago. On NFS
    `Path.exists` kept answering no for 30 seconds after another host made the file, so a store
    that existed loaded as empty (678,030 loads in a row returned nothing while another host wrote
    66 entries) and a resume ran finished members again. The directory that holds the name is
    opened and the name asked for again, which costs a call only when the first answer was no.

    :param path: The file or directory.
    :param platform: `sys.platform` of the machine.
    """
    if path.exists():
        return True
    refresh_directory(path.parent, platform=platform)
    return path.exists()


def sync_directory(path: Path, *, platform: str = sys.platform) -> None:
    """
    Writes a directory's entries to disk, so that a file renamed or created in it stays there after
    a power cut. Windows cannot open a directory, and a file system that cannot sync one is left
    alone, so there this does nothing.

    On macOS `os.fsync` hands the data to the drive, which may still hold it in its own cache;
    only `fcntl.F_FULLFSYNC` reaches the medium. It is not used here or in `sync_file`: it is much
    slower, and the only loss it prevents is that of a power cut at the instant after a write, not
    a crash of the process or of the system.

    :param path: The directory.
    :param platform: `sys.platform` of the machine.
    """
    if platform == "win32":
        return
    with contextlib.suppress(OSError):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def sync_file(path: Path) -> None:
    """
    Writes a closed file's content to disk, so that a power cut after a rename cannot leave the
    renamed file empty.

    :param path: The file.
    """
    # Windows only syncs a descriptor that can be written to
    with open(path, "r+b") as file:
        os.fsync(file.fileno())


@contextlib.contextmanager
def atomic_write(
    path: Path,
    *,
    mode: str = "wb",
    encoding: str | None = None,
    platform: str = sys.platform,
) -> typing.Generator[typing.IO[typing.Any], None, None]:
    """
    Writes to `path` so that readers see either the complete old file or the complete new one.

    The content goes to a temporary file in the same directory, is flushed to disk and then
    moved over `path` in one atomic step. If the body raises, `path` is left untouched and the
    temporary file is removed. A crash halfway through a write therefore never destroys the
    previous contents, which a plain `open(path, "wb")` would. The directory is created if it does
    not exist. After the move the directory is synced as well (not on Windows), so that a power cut
    cannot undo the rename and bring back the old file. Windows refuses to replace a file that a
    reader has open, so there the move is tried again for about a second.

    :param path: Destination file.
    :param mode: Open mode of the temporary file (`"wb"` or `"w"`).
    :param encoding: Text encoding, for text modes.
    :param platform: `sys.platform` of the machine.
    :raises PermissionError: If, on Windows, the file stays open by another program.
    """
    # A symbolic link stays a link: the file it points to is the one that is replaced
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = str(path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"))
    # Created like any file, so the umask of the process decides who may read it
    descriptor = os.open(
        temporary_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666
    )
    try:
        with os.fdopen(descriptor, mode, encoding=encoding) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())

        keep_mode(source=Path(temporary_name), destination=path, platform=platform)
        retry_while_open(lambda: os.replace(temporary_name, path), platform=platform)
        sync_directory(path.parent, platform=platform)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary_name)
        raise


def keep_mode(*, source: Path, destination: Path, platform: str) -> None:
    """
    Gives a file that is about to replace `destination` the permissions of it. Windows cannot
    replace a read-only file, and a copy of that flag would make the temporary file read-only as
    well, so it could not be removed after the failed replace: there a read-only destination is
    refused at once, without the second of retries, and nothing is copied.

    :param source: The file that replaces `destination`.
    :param destination: The file that is replaced, if it exists.
    :param platform: `sys.platform` of the machine.
    :raises PermissionError: If, on Windows, `destination` is read-only.
    """
    if not destination.exists():
        return
    if platform == "win32":
        if not os.access(destination, os.W_OK):
            raise PermissionError(
                errno.EACCES, f"{destination} is read-only. Clear its read-only flag to write it"
            )
        return
    shutil.copymode(destination, source)
