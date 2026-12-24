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


def sync_directory(path: Path, *, platform: str = sys.platform) -> None:
    """
    Writes a directory's entries to disk, so that a file renamed or created in it stays there after
    a power cut. Windows cannot open a directory, and a file system that cannot sync one is left
    alone, so there this does nothing.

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
