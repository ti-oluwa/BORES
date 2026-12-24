"""Helpers for files that both the serialization and the simulation packages write."""

import contextlib
import os
import sys
import time as clock
import typing
from pathlib import Path

__all__ = [
    "OPEN_FILE_DELAYS",
    "read_file_bytes",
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
