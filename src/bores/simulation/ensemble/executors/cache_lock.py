"""
A lock on numba's on-disk cache, so that several processes can fill it at once.

Numba saves a compiled function in two steps: it reads the index of that function's compiled
versions and picks a free data file name, then writes the index and the data. Two processes that
save different versions of one function together can pick the same name. One entry is then lost, or
points at the other version's code, and a later process computes wrong numbers with no error
(both were reproduced). `install_numba_cache_lock` makes every save hold a file lock.

Each worker process calls it before it runs a kernel. Importing this module changes nothing.

The cache directory must be one that only you can write to: a directory that others write to is
warned about once, because a compiled function that someone else saved there runs as yours.

The lock covers saves, not loads. A load that meets a half-made save finds no data file and
compiles again, except just after the source of a kernel was edited, when a stale file may still
have the name. Do not edit the kernels while an ensemble runs.

Numba's cache holds compiled code, and numba loads it with `pickle`. A directory that another
account can write to is a way to run code as the user, so point `NUMBA_CACHE_DIR` only at a
directory that nobody else can write to. Sharing one between accounts lets each run code as the
others. `install_numba_cache_lock` logs a warning for a directory that is open to others.

On Windows the lock covers loads too. A file that another process reads cannot be replaced there.
Numba writes the index first and drops the error of the data file, so the index would go on pointing
at the stale file for good.
"""

import contextlib
import errno
import functools
import hashlib
import importlib
import inspect
import logging
import os
import re
import stat
import sys
import tempfile
import threading
import time as clock
import typing
from pathlib import Path

import numba

from bores.types import Boolean, Integer

__all__ = [
    "find_cache_directory_problem",
    "install_numba_cache_lock",
    "lock_cache_directory",
]

logger = logging.getLogger(__name__)

LOCK_FILE_NAME = ".bores-numba-cache.lock"
"""
Name of the lock file in a cache directory. It is left there: removing it would let a process
that waits on the old file and one that makes a new one both hold the lock.
"""

OLDEST_NUMBA_VERSION = (0, 63)
"""First numba version, as `(major, minor)`, the patch is meant for."""

UNSUPPORTED_NUMBA_VERSION = (1, 0)
"""First numba version the patch is not applied to, since its private classes may differ."""

LOCK_INTERVAL = 0.01
"""Seconds between two tries for the lock. Windows has no call that waits for it (the one that
looks as if it did tries once a second, ten times), and a lock that is never given up would hang
every worker for good. A save takes milliseconds."""

LOCK_TIMEOUT = 60.0
"""Seconds to try for the lock before a kernel is left out of the cache. Far longer than all workers
take to save one after another. On Windows a file that may not be locked at all gives the same error
as one that is locked."""

LOCK_FILE_MODE = 0o600
"""Permissions of a lock file made in the temporary directory."""

PRIVATE_DIRECTORY_MODE = 0o700
"""Permissions of the directory in the temporary directory that holds the lock files."""

MAXIMUM_LOCK_FILE_BYTES = 1024
"""Most bytes a file may hold to be taken for a lock file, which holds none."""

_INSTALLED_MARK = "_bores_cache_lock"
"""Attribute that marks numba's save method as already wrapped."""

_held = threading.local()
"""The cache directories this thread holds the lock of, as `directories`."""


def _lock_file(file: typing.IO[bytes], *, platform: str = sys.platform) -> None:
    """
    Takes the exclusive lock of an open file. Closing the file releases it.

    :raises TimeoutError: If another process still holds it after `LOCK_TIMEOUT`.
    """
    deadline = clock.monotonic() + LOCK_TIMEOUT
    if platform == "win32":
        msvcrt: typing.Any = importlib.import_module("msvcrt")
        # The lock is on the byte at the file's position, which may be past the end of the file
        file.seek(0)
        while True:
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno != errno.EACCES:
                    raise
                if clock.monotonic() >= deadline:
                    raise TimeoutError(
                        f"no lock on {file.name} within {LOCK_TIMEOUT:g} s"
                    ) from error
            clock.sleep(LOCK_INTERVAL)
    else:
        import fcntl

        while True:
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError as error:
                if clock.monotonic() >= deadline:
                    raise TimeoutError(
                        f"no lock on {file.name} within {LOCK_TIMEOUT:g} s"
                    ) from error
            clock.sleep(LOCK_INTERVAL)


def _unlock_file(file: typing.IO[bytes], *, platform: str = sys.platform) -> None:
    """Releases the lock of an open file."""
    if platform == "win32":
        msvcrt: typing.Any = importlib.import_module("msvcrt")
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def _open_lock_file_safely(path: Path) -> typing.IO[bytes]:
    """
    Opens a lock file of this module, which is a regular file with one name and no content to speak
    of. A link, a hard link, a directory or a large file is not one, and is not opened for locking.

    :param path: The file, made if it is missing.
    :returns: The open file.
    :raises OSError: If it cannot be opened, or is not a lock file.
    """
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
    flags |= (
        getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    flags |= getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, LOCK_FILE_MODE)
    try:
        status = os.fstat(descriptor)
        if (
            not stat.S_ISREG(status.st_mode)
            or status.st_nlink != 1
            or status.st_size > MAXIMUM_LOCK_FILE_BYTES
        ):
            raise OSError(errno.EPERM, f"{path} is not a lock file of BORES")
        return os.fdopen(descriptor, "ab")
    except BaseException:
        os.close(descriptor)
        raise


def _make_private_directory() -> Path:
    """
    Makes, or finds, the directory in the temporary directory that holds the lock files of this user.

    :returns: The directory, which only this user can write to.
    :raises OSError: If it exists and is a link, belongs to another user or is open to others.
    """
    user = os.getuid() if hasattr(os, "getuid") else None
    name = f"bores-{user}" if user is not None else "bores"
    directory = Path(tempfile.gettempdir()) / name
    with contextlib.suppress(FileExistsError):
        directory.mkdir(mode=PRIVATE_DIRECTORY_MODE)
    status = directory.lstat()
    if not stat.S_ISDIR(status.st_mode):
        raise OSError(errno.ENOTDIR, f"{directory} is not a directory")
    if user is not None and (status.st_uid != user or status.st_mode & 0o022):
        raise OSError(errno.EPERM, f"{directory} is not private to this user")
    return directory


def _open_lock_file(*, directory: Path) -> typing.IO[bytes]:
    """
    Opens the lock file of a cache directory, in a directory of the system's temporary directory
    that is private to this user (named by the cache directory's path) if the cache directory
    cannot be written.
    """
    try:
        return _open_lock_file_safely(directory / LOCK_FILE_NAME)
    except OSError:
        key = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:16]
        return _open_lock_file_safely(_make_private_directory() / f"numba-cache-{key}.lock")


@contextlib.contextmanager
def lock_cache_directory(
    *, directory: Path, platform: str = sys.platform
) -> typing.Iterator[None]:
    """
    Holds the lock of a cache directory, waiting for whoever has it.

    It keeps out other processes and other threads of this one. It is released on leaving the
    block, also by an exception, and by the operating system if the process dies. It cannot be
    entered twice by one thread.

    :param directory: The cache directory.
    :param platform: `sys.platform` of the machine.
    :returns: A context manager.
    :raises OSError: If no lock file can be opened, in the directory or the temporary one, or if
        the lock is not to be had within `LOCK_TIMEOUT`.
    """
    with _open_lock_file(directory=directory) as file:
        _lock_file(file, platform=platform)
        try:
            yield
        finally:
            _unlock_file(file, platform=platform)


@contextlib.contextmanager
def _enter_lock(*, directory: Path, platform: str) -> typing.Iterator[None]:
    """`lock_cache_directory`, but a thread that has the lock may enter again: loading a kernel can
    import a module, which can load another."""
    held: frozenset[Path] = getattr(_held, "directories", frozenset())
    if directory in held:
        yield
        return
    with lock_cache_directory(directory=directory, platform=platform):
        _held.directories = held | {directory}
        try:
            yield
        finally:
            _held.directories = held


def find_cache_directory_problem(
    *,
    directory: Path,
    user_id: Integer | None = None,
    group_ids: typing.Collection[Integer] | None = None,
    platform: str = sys.platform,
) -> str | None:
    """
    Says why a cache directory cannot be trusted with compiled code, if it cannot.

    :param directory: The cache directory. One that does not exist yet is not a problem.
    :param user_id: The user, this process's if not given.
    :param group_ids: The groups of the user, this process's if not given. A directory another of
        those groups can write to is the user's own business.
    :param platform: `sys.platform` of the machine. Windows has no owner or mode to look at.
    :returns: What is wrong with it, or `None` if it is owned by this user or root and nobody else
        can write to it.
    """
    if platform == "win32" or not hasattr(os, "getuid"):
        return None
    try:
        status = directory.stat()
    except OSError:
        return None
    user = os.getuid() if user_id is None else user_id
    groups = frozenset(os.getgroups() if group_ids is None else group_ids) | {os.getgid()}
    if status.st_uid not in (user, 0):
        return f"it belongs to the user {status.st_uid}, not to this one ({user}) or root"
    if status.st_mode & stat.S_IWOTH:
        return "everybody can write to it"
    if status.st_mode & stat.S_IWGRP and status.st_gid not in groups:
        return f"the group {status.st_gid}, which this user is not in, can write to it"
    return None


_warned_directories: set[Path] = set()
"""The cache directories that `install_numba_cache_lock` has warned about."""


def _warn_about_cache_directory() -> None:
    """Logs, once for each directory, that the cache directory named by the environment is open."""
    configured = numba.config.CACHE_DIR
    if not configured:
        return
    directory = Path(configured)
    problem = find_cache_directory_problem(directory=directory)
    if problem is None or directory in _warned_directories:
        return
    _warned_directories.add(directory)
    logger.warning(
        "The numba cache directory %s cannot be trusted: %s. Numba loads compiled code from it, "
        "so whoever can write to it can run code as this user. Point NUMBA_CACHE_DIR at a "
        "directory only you can write to.",
        directory,
        problem,
    )


def _get_numba_version() -> tuple[int, int] | None:
    """Numba's `(major, minor)`, `None` if its version string has no such form."""
    match = re.match(r"(\d+)\.(\d+)", numba.__version__)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _find_cache_file_class() -> typing.Any | None:
    """Numba's private class that saves and loads a cache entry, `None` if it is not the one
    expected."""
    from numba.core import caching

    cache_file = getattr(caching, "IndexDataCacheFile", None)
    save = getattr(cache_file, "save", None)
    load = getattr(cache_file, "load", None)
    if cache_file is None or save is None or load is None:
        return None
    if list(inspect.signature(save).parameters) != ["self", "key", "data"]:
        return None
    if list(inspect.signature(load).parameters) != ["self", "key"]:
        return None
    if "cache_path" not in inspect.signature(cache_file).parameters:
        return None
    return cache_file


def install_numba_cache_lock(*, platform: str = sys.platform) -> Boolean:
    """
    Makes every numba cache save in this process hold the lock of its cache directory, and on
    Windows every load.

    Call it in each worker process before it runs a BORES kernel. Calling it again does nothing.
    It affects this process only, and every numba function in it, not just those of BORES.

    Numba has no public way to do this, so the `save` method of its private class
    `numba.core.caching.IndexDataCacheFile` is replaced, on Windows `load` as well. A numba release may rename or change that
    class. The numba version, the class and its signatures are therefore checked first. If they are
    not the ones expected, nothing is replaced and a warning is logged: kernels still compile and
    are cached, but without protection from two processes saving at once.

    :param platform: `sys.platform` of the machine.
    :returns: Whether the lock is in place.
    """
    _warn_about_cache_directory()
    version = _get_numba_version()
    if version is None or not OLDEST_NUMBA_VERSION <= version < UNSUPPORTED_NUMBA_VERSION:
        logger.warning(
            "The numba cache is not locked: numba %s is not a version the lock is known to work "
            "with. Processes that compile at the same time may damage the cache.",
            numba.__version__,
        )
        return False

    cache_file = _find_cache_file_class()
    if cache_file is None:
        logger.warning(
            "The numba cache is not locked: numba %s has no "
            "`numba.core.caching.IndexDataCacheFile.save` of the expected form. Processes that "
            "compile at the same time may damage the cache.",
            numba.__version__,
        )
        return False

    original_save = cache_file.save
    if getattr(original_save, _INSTALLED_MARK, False):
        return True

    @functools.wraps(original_save)
    def save_with_lock(self: typing.Any, key: typing.Any, data: typing.Any) -> None:
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(
                    _enter_lock(directory=Path(self._cache_path), platform=platform)
                )
            except OSError as error:
                # An unlocked save could damage the cache. Without the entry, it only compiles again
                logger.warning("A compiled kernel is not cached: no lock on the cache: %s", error)
                return
            original_save(self, key, data)

    setattr(save_with_lock, _INSTALLED_MARK, True)
    cache_file.save = save_with_lock
    if platform != "win32":
        return True

    original_load = cache_file.load

    @functools.wraps(original_load)
    def load_with_lock(self: typing.Any, key: typing.Any) -> typing.Any:
        directory = Path(self._cache_path)
        if not directory.is_dir():
            return original_load(self, key)
        with contextlib.ExitStack() as stack:
            # Without the lock a load is as safe as it is elsewhere
            with contextlib.suppress(OSError):
                stack.enter_context(_enter_lock(directory=directory, platform=platform))
            return original_load(self, key)

    cache_file.load = load_with_lock
    return True
