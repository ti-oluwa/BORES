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
import inspect
import logging
import os
import re
import stat
import sys
import tempfile
import threading
import typing
from pathlib import Path

import numba

from bores.errors import UnsafePathError
from bores.filesystem.locks import FileLock, open_lock_file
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


LOCK_TIMEOUT = 60.0
"""Seconds to try for the lock before a kernel is left out of the cache. Far longer than all workers
take to save one after another. On Windows a file that may not be locked at all gives the same error
as one that is locked."""


PRIVATE_DIRECTORY_MODE = 0o700
"""Permissions of the directory in the temporary directory that holds the lock files."""


_INSTALLED_MARK = "_bores_cache_lock"
"""Attribute that marks numba's save method as already wrapped."""

_held = threading.local()
"""The cache directories this thread holds the lock of, as `directories`."""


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


def _acquire_lock(*, directory: Path, platform: str) -> FileLock:
    """
    Takes the lock of a cache directory, from a lock file in it or, if that directory cannot hold
    one, from one in a directory of the system's temporary directory that is private to this user
    (named by the cache directory's path).

    :raises TimeoutError: If another holder still has the lock after `LOCK_TIMEOUT`.
    :raises OSError: If no lock file can be opened, or the one found is not a lock file.
    """
    if directory.is_dir():
        path = directory / LOCK_FILE_NAME
        try:
            open_lock_file(path).close()
        except (OSError, UnsafePathError):
            pass
        else:
            return FileLock(path=path, platform=platform).acquire(wait=LOCK_TIMEOUT)
    key = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:16]
    path = _make_private_directory() / f"numba-cache-{key}.lock"
    try:
        return FileLock(path=path, platform=platform).acquire(wait=LOCK_TIMEOUT)
    except UnsafePathError as error:
        raise OSError(errno.EPERM, str(error)) from error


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
        the lock is not to be had within `LOCK_TIMEOUT` (a `FileLockError`, which is a
        `TimeoutError`).
    """
    lock = _acquire_lock(directory=directory, platform=platform)
    try:
        yield
    finally:
        lock.release()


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
    configured = numba.config.CACHE_DIR  # type: ignore[attr-defined]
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
