"""The claim that makes a store have one writer at a time, and any number of readers."""

import errno
import importlib
import logging
import os
import sys
import time as clock
import typing
from pathlib import Path

from bores.errors import StorageError
from bores.types import Number

__all__ = ["DEFAULT_WRITER_WAIT", "WriterClaim"]

logger = logging.getLogger(__name__)

DEFAULT_WRITER_WAIT: Number = 10.0
"""
Seconds a single write (`append`, `dump`) of a store that is not open waits for another writer to
finish its own. A write takes milliseconds to a second, so this only runs out when another process
holds the store open for a whole session, which a second writer cannot share. Opening a store for
writing never waits: it gets the claim or fails.
"""

_HELD_ERRORS = (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)
"""What asking for a lock that another process holds gives. Facts of the operating systems."""

_CHECK_INTERVAL = 0.01
"""Seconds between two tries for a claim that is held. It only decides how soon it is noticed that
the claim is free, so it is not a setting."""

_PROCESS_ID_OFFSET = 1
"""Where the process id starts in the claim file. Windows locks the first byte, and a locked byte
cannot be read, so the id is written after it."""


def get_claim_path(store_path: Path) -> Path:
    """
    The file that holds the writer claim of a store, next to it and hidden. It is never removed:
    if it were, one process could hold the claim on the old file and another on a new one.

    :param store_path: The file or directory of the store.
    :returns: The path of the claim file.
    """
    return store_path.with_name(f".{store_path.name}.writer")


class WriterClaim:
    """
    An exclusive operating system lock on a file next to a store, held until `release`.

    The system lets go of it when the process that holds it ends, however it ends, so a killed
    writer never blocks the store. Readers do not take it. It keeps out other processes and every
    other `WriterClaim` of this process, so two store objects on one path exclude each other too.
    Where the file system has no locks (some network drives) it logs a warning and keeps nothing out.
    """

    def __init__(
        self,
        *,
        path: Path,
        store: object,
        timeout: Number = 0,
        platform: str = sys.platform,
    ) -> None:
        """
        :param path: The claim file, made if it is missing, as is its directory.
        :param store: The store, named in the error.
        :param timeout: Seconds to wait for the current writer.
        :param platform: `sys.platform` of the machine.
        :raises StorageError: If another writer still holds the store after `timeout`, naming its
            process id when it is known.
        """
        self.path = path
        self._platform = platform
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: typing.IO[bytes] | None = open(path, "a+b")
        deadline = clock.monotonic() + float(timeout)
        try:
            while not self._try():
                if clock.monotonic() >= deadline:
                    raise StorageError(
                        f"{store!r} is being written by {self._holder()}, and a store has one "
                        'writer at a time. Read it with mode="r" meanwhile, or wait until '
                        "that writer has closed it."
                    )
                clock.sleep(_CHECK_INTERVAL)
            self._write_process_id()
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Lets go of the claim. Calling it again does nothing."""
        file, self._file = self._file, None
        if file is not None:
            # Closing the file releases the lock on every platform
            file.close()

    def _try(self) -> bool:
        """Takes the lock if nobody holds it, and says whether that is settled."""
        assert self._file is not None, "the claim was released"
        try:
            if self._platform == "win32":
                msvcrt: typing.Any = importlib.import_module("msvcrt")
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in _HELD_ERRORS:
                return False
            logger.warning(
                "%s cannot be locked, so nothing keeps other writers out: %s", self.path, error
            )
        return True

    def _write_process_id(self) -> None:
        """Records who holds the claim, for the error of the next writer."""
        assert self._file is not None
        self._file.seek(_PROCESS_ID_OFFSET)
        self._file.truncate()
        self._file.write(str(os.getpid()).encode())
        self._file.flush()

    def _holder(self) -> str:
        """Describes the holder from the claim file: its process id, if it can be read."""
        try:
            content = self.path.read_bytes()[_PROCESS_ID_OFFSET:].strip()
        except OSError:
            content = b""
        return f"process {content.decode()}" if content.isdigit() else "another process"
