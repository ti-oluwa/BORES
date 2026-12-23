"""
Locks on files that keep two processes from writing the same results.

The lock is on a file of its own, which is left in place: if it were removed, one process could hold
the lock of the old file and another that of a new one. The operating system lets go of it when the
process that holds it ends, however it ends.
"""

import errno
import importlib
import logging
import sys
import time as clock
import typing
from pathlib import Path

from bores.types import Boolean, Number

__all__ = ["FileLock"]

logger = logging.getLogger(__name__)

CHECK_INTERVAL = 0.05
"""Seconds between two tries for a lock that is held. It only decides how soon it is noticed that the
lock is free, so it is not a setting."""

HELD_ERRORS = (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)
"""What asking for a lock that another process holds gives."""


class FileLock:
    """
    An exclusive lock on a file, held from when it is made until `release`.

    It keeps out other processes and any other `FileLock` of this one. Where the file system has no
    locks, as on some network drives, it warns and does nothing.
    """

    def __init__(self, *, path: Path, timeout: Number = 0, platform: str = sys.platform) -> None:
        """
        :param path: The lock file, made if it is missing, as is its directory.
        :param timeout: Seconds to wait for whoever holds it.
        :param platform: `sys.platform` of the machine.
        :raises TimeoutError: If it is still held after that.
        :raises OSError: If the file cannot be made.
        """
        self.path = path
        self._platform = platform
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: typing.IO[bytes] | None = open(path, "ab")
        deadline = clock.monotonic() + float(timeout)
        try:
            while not self._try():
                if clock.monotonic() >= deadline:
                    raise TimeoutError(f"{path} is held by another process.")
                clock.sleep(CHECK_INTERVAL)
        except BaseException:
            self.release()
            raise

    @property
    def is_held(self) -> Boolean:
        """Whether `release` was not called yet."""
        return self._file is not None

    def release(self) -> None:
        """Lets go of the lock. Calling it again does nothing."""
        file, self._file = self._file, None
        if file is not None:
            # Closing the file releases it on every platform
            file.close()

    def _try(self) -> Boolean:
        """Takes the lock if nobody holds it, and says whether that is settled."""
        assert self._file is not None, "the lock was released"
        try:
            if self._platform == "win32":
                msvcrt: typing.Any = importlib.import_module("msvcrt")
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in HELD_ERRORS:
                return False
            logger.warning(
                "%s cannot be locked, so nothing keeps others out: %s", self.path, error
            )
        return True
