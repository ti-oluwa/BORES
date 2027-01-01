"""
The lock on a file that keeps two processes from writing the same thing.

Both the stores of `bores.serde` (one writer at a time) and the ensemble of `bores.simulation` (one
ensemble per results directory, one worker per member) use it, so it sits here, where neither
package has to import the other.

The lock is on a file of its own. The operating system lets go of it when the process that holds it
ends, however it ends. The file is left in place unless the lock is asked to remove it. Removing it is
safe because whoever locks a file then checks that the path still names it, so a process that locked a
file another has removed tries again with the new one.
"""

import contextlib
import errno
import importlib
import logging
import os
import re
import socket
import stat
import sys
import threading
import time as clock
import typing
from pathlib import Path

from typing_extensions import Self

from bores.errors import FileLockError, LocalLocksError, UnsafePathError
from bores.files.mounts import get_local_locks_reason, is_on_network
from bores.types import Boolean, Integer, Number

__all__ = ["FileLock", "open_lock_file"]

logger = logging.getLogger(__name__)

HELD_ERRORS = (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK)
"""What asking for a lock that another process holds gives. Facts of the operating systems."""

CHECK_INTERVAL = 0.01
"""Seconds between two tries for a lock that is held. It only decides how soon it is noticed that
the lock is free, so it is not a setting."""

NO_LOCK_ERRORS = tuple({
    code
    for code in (
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EINVAL", None),
        getattr(errno, "ENOLCK", None),
    )
    if code is not None
})
"""What a file system that has no locks answers (not implemented, not supported, invalid, no locks
available). Any other error is not a statement about the file system, so it is raised: with Wine's
unset `errno` two processes both took the lock and only a warning was logged."""

_WARNED: set[str] = set()
"""The directories already warned about, so a store that is written 1,000 times warns once."""

MAXIMUM_LOCK_FILE_BYTES: Integer = 1024
"""Most bytes a file may hold to be taken for a lock file, and most that are read of one. A lock file
holds a byte, a process id and a host name."""

HOST_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]")
"""What a host name read from a lock file may not hold, as it goes into error messages."""

MAXIMUM_OPEN_TRIES: Integer = 100
"""Most times a lock file is opened again because it was removed as it was opened."""

PROCESS_ID_OFFSET = 1
"""Where the holder is written in the lock file, as `<process id>@<host name>`. Windows locks the
first byte, and a locked byte cannot be read, so it is written after it."""


def open_lock_file(path: Path) -> typing.IO[bytes]:
    """
    Opens a lock file, made if it is missing. What is there has to be a lock file: a regular file
    with one name and no more content than a holder's name. A symbolic link (which would have the
    next write cut to a stranger's file), a hard link, a directory or a large file is refused.

    :param path: The lock file.
    :returns: The file, open for appending and reading.
    :raises UnsafePathError: If the path is not a lock file.
    :raises OSError: If it cannot be opened.
    """
    if sys.platform == "win32" and path.is_symlink():
        raise UnsafePathError(f"{path} is not a lock file of BORES (it is a symbolic link).")
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
    flags |= (
        getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    flags |= getattr(os, "O_BINARY", 0)
    for _ in range(int(MAXIMUM_OPEN_TRIES)):
        try:
            descriptor = os.open(path, flags, 0o666)
        except OSError as error:
            if error.errno == errno.ELOOP or path.is_symlink():
                raise UnsafePathError(
                    f"{path} is not a lock file of BORES (it is a symbolic link). Remove it if "
                    "you do not know it."
                ) from error
            if error.errno == errno.EISDIR:
                raise UnsafePathError(
                    f"{path} is not a lock file of BORES (it is a directory). Remove it if you do "
                    "not know it."
                ) from error
            raise

        try:
            status = os.fstat(descriptor)
            if not stat.S_ISREG(status.st_mode):
                kind = "not a regular file"
            elif status.st_nlink > 1:
                kind = "a file with another name too"
            elif status.st_size > MAXIMUM_LOCK_FILE_BYTES:
                kind = f"larger than {MAXIMUM_LOCK_FILE_BYTES} bytes"
            elif status.st_nlink == 0:
                # Removed by its holder between the open and now: the next open makes a new one
                os.close(descriptor)
                continue
            else:
                return os.fdopen(descriptor, "a+b")
            raise UnsafePathError(
                f"{path} is not a lock file of BORES (it is {kind}). Remove it if you do not know it."
            )
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(descriptor)
            raise

    raise OSError(f"{path} was removed each of {MAXIMUM_OPEN_TRIES} times it was opened.")


class FileLock:
    """
    An exclusive operating system lock on a file, held from `acquire` until `release`.

    The system lets go of it when the process that holds it ends, however it ends, so a killed
    holder never blocks the next one. It keeps out other processes and every other `FileLock` of
    this one, also those of other threads, because each takes its own handle of the file. One
    `FileLock` object may be shared by threads: the first to acquire it holds it, and it is not
    re-entrant. Where the file system has no locks (some network drives) it logs a warning and keeps
    nothing out.

    It is also a context manager: entering acquires it, waiting `wait` seconds, leaving releases it.
    """

    def __init__(
        self,
        *,
        path: Path,
        wait: Number = 0,
        platform: str = sys.platform,
        refuse_local_locks: Boolean = False,
        remove: Boolean = False,
    ) -> None:
        """
        :param path: The lock file, made if it is missing, as is its directory.
        :param wait: Seconds `acquire` waits for the holder when it is not told otherwise.
        :param platform: `sys.platform` of the machine.
        :param refuse_local_locks: What to do on a file system whose locks keep out only this
            machine (see `bores.files.mounts`). `False` logs a warning, once for each
            directory. `True` refuses with `LocalLocksError`.
        :param remove: Whether `release` removes the lock file. It is left in place on a network
            file system, and where the file system has no locks, as the check that makes removing
            safe cannot be relied on there. Processes of an older BORES do not make the check, so
            they must not share the file with ones that remove it.
        """
        self.path = path
        """The lock file."""
        self.wait = wait
        """Seconds `acquire` and entering the lock wait for the holder by default."""
        self._platform = platform
        self.refuse_local_locks = refuse_local_locks
        """Whether `acquire` refuses a file system whose locks stay on this machine."""
        self.remove = remove
        """Whether `release` removes the lock file."""
        self._file: typing.IO[bytes] | None = None
        self._unlockable = False
        self._local_only: str | None = None
        self._state = threading.Lock()

    @property
    def is_held(self) -> Boolean:
        """Whether this object holds the lock: `acquire` was called and `release` was not."""
        return self._file is not None

    @property
    def holder(self) -> Integer | None:
        """The process id the current holder wrote into the file, `None` if it is not known."""
        process_id, _ = self._read_holder()
        return process_id

    @property
    def holder_host(self) -> str | None:
        """The host name the current holder wrote into the file, `None` if it is not known."""
        _, host = self._read_holder()
        return host

    def _read_holder(self) -> tuple[Integer | None, str | None]:
        """
        Reads the holder from after the locked byte. Opened unbuffered and seeked, not read from
        the start, because Windows refuses a read that touches a locked byte.
        """
        try:
            with open(self.path, "rb", buffering=0) as file:
                file.seek(PROCESS_ID_OFFSET)
                content = file.read(int(MAXIMUM_LOCK_FILE_BYTES)).decode(errors="replace").strip()
        except OSError:
            return None, None

        process_id, _, host = content.partition("@")
        if not process_id.isdigit() or len(process_id) > 10:
            return None, None
        host = HOST_CHARACTERS.sub("", host)[:255]
        return int(process_id), host or None

    def acquire(self, *, wait: Number | None = None) -> Self:
        """
        Takes the lock, and records this process as its holder.

        :param wait: Seconds to wait for the holder. `0` tries once. `None` is the `wait` of the
            lock.
        :returns: The lock, so that `FileLock(path=path).acquire()` can be assigned.
        :raises FileLockError: If another holder still has it after `wait` seconds, or this object
            already holds it. It is a `TimeoutError` too, and names the holder's process id when
            that is known.
        :raises LocalLocksError: If the lock refuses local locks and the file is on a file system
            whose locks stay on this machine.
        :raises UnsafePathError: If the path holds something that is not a lock file: a link, a
            directory or a file that is large.
        :raises OSError: If the file cannot be made or the system gives an error that does not say
            the file system has no locks.
        """
        seconds = self.wait if wait is None else wait
        with self._state:
            if self._file is not None:
                raise FileLockError(
                    f"{self.path} is already held by this lock.", holder=os.getpid()
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            deadline = clock.monotonic() + float(seconds)
            while True:
                file: typing.IO[bytes] = open_lock_file(self.path)
                try:
                    if self._try(file=file) and self._is_current(file=file):
                        break
                except BaseException:
                    file.close()
                    raise

                # Held by another, or the file was removed and made again since it was opened
                file.close()
                if clock.monotonic() >= deadline:
                    holder, host = self._read_holder()
                    who = "another process" if holder is None else f"process {holder}"
                    if host is not None and host != socket.gethostname():
                        who += f" on {host}"
                    raise FileLockError(f"{self.path} is held by {who}.", holder=holder)
                clock.sleep(CHECK_INTERVAL)

            self._file = file
            try:
                self._check_shared()
                self._write_process_id(file=file)
            except BaseException:
                self._file = None
                file.close()
                raise
        return self

    def release(self) -> None:
        """
        Lets go of the lock, and removes its file if the lock was made to. Calling it again, or
        without having acquired it, does nothing.
        """
        with self._state:
            file, self._file = self._file, None
        if file is None:
            return

        # Closing the file releases the lock on every platform
        if not self.remove or self._must_keep():
            file.close()
        elif self._platform == "win32":
            # An open file cannot be removed, so it is let go first, and left if another has it
            file.close()
            with contextlib.suppress(OSError):
                self.path.unlink()
        else:
            # Removed while the lock is held, so whoever locks it next sees it is gone
            try:
                with contextlib.suppress(OSError):
                    if self._is_current(file=file):
                        self.path.unlink()
            finally:
                file.close()

    def _must_keep(self) -> Boolean:
        """Whether removing the file is not safe where it is."""
        return (
            self._unlockable
            or self._local_only is not None
            or is_on_network(self.path, platform=self._platform)
        )

    def _is_current(self, *, file: typing.IO[bytes]) -> Boolean:
        """
        Whether the path still names the file that was locked, and not one made after it was
        removed.
        """
        try:
            there = os.stat(self.path, follow_symlinks=False)
        except FileNotFoundError:
            return False
        mine = os.fstat(file.fileno())
        return (there.st_dev, there.st_ino) == (mine.st_dev, mine.st_ino)

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(self, *exception: object) -> None:
        self.release()

    def _check_shared(self) -> None:
        """Warns or refuses if the locks of the file system stay on this machine."""
        if self._local_only is None:
            self._local_only = get_local_locks_reason(self.path, platform=self._platform)
        reason = self._local_only
        if reason is None:
            return
        message = (
            f"The lock {self.path.name} cannot keep other machines out: {reason}, where locks "
            "only keep out processes of this machine."
        )
        if self.refuse_local_locks:
            raise LocalLocksError(
                f"{message} Use a local disk, mount it with locks that go through the server "
                "(NFS without nolock or local_lock, SMB without nobrl), or use one machine only."
            )
        if reason not in _WARNED:
            _WARNED.add(reason)
            logger.warning("%s Write from one machine only.", message)

    def _try(self, *, file: typing.IO[bytes]) -> Boolean:
        """Takes the lock if nobody holds it, and says whether that is settled."""
        try:
            if self._platform == "win32":
                msvcrt: typing.Any = importlib.import_module("msvcrt")
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in HELD_ERRORS:
                return False
            if error.errno not in NO_LOCK_ERRORS:
                raise
            if error.errno == getattr(errno, "ENOLCK", None):
                # An NFS 3 server without its lock service: locks cannot be shared
                self._local_only = f"{self.path.parent} has no lock service ({error})"
                return True
            self._unlockable = True
            logger.warning(
                "%s cannot be locked, so nothing keeps others out: %s", self.path, error
            )
        return True

    @staticmethod
    def _write_process_id(*, file: typing.IO[bytes]) -> None:
        """Records who holds the lock, for the error of the next one."""
        file.seek(PROCESS_ID_OFFSET)
        file.truncate()
        file.write(f"{os.getpid()}@{socket.gethostname()}".encode())
        file.flush()
