"""
A lock on numba's on-disk cache, so that several processes can fill it at once.

Numba saves a compiled function in two steps: it reads the index of that function's compiled
versions and picks a free data file name, then writes the index and the data. Two processes that
save different versions of one function together can pick the same name. One entry is then lost, or
points at the other version's code, and a later process computes wrong numbers with no error
(both were reproduced). `install_numba_cache_lock` makes every save hold a file lock.

Each worker process calls it before it runs a kernel. Importing this module changes nothing.

The lock covers saves, not loads. A load that meets a half-made save finds no data file and
compiles again, except just after the source of a kernel was edited, when a stale file may still
have the name. Do not edit the kernels while an ensemble runs.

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
import re
import sys
import tempfile
import threading
import time as clock
import typing
from pathlib import Path

import numba

from bores.types import Boolean

__all__ = ["install_numba_cache_lock", "lock_cache_directory"]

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

WINDOWS_LOCK_INTERVAL = 0.01
"""Seconds between two tries for the lock on Windows, which has no call here that waits for it. The
one that looks as if it did tries once a second, ten times. A save takes milliseconds."""

WINDOWS_LOCK_TIMEOUT = 60.0
"""Seconds to try for the lock on Windows, where a file that may not be locked at all gives the same
error as one that is locked. Far longer than all workers take to save one after another."""

_INSTALLED_MARK = "_bores_cache_lock"
"""Attribute that marks numba's save method as already wrapped."""

_held = threading.local()
"""The cache directories this thread holds the lock of, as `directories`."""


def _lock_file(file: typing.IO[bytes], *, platform: str = sys.platform) -> None:
    """Waits for the exclusive lock of an open file. Closing the file releases it."""
    if platform == "win32":
        msvcrt: typing.Any = importlib.import_module("msvcrt")
        deadline = clock.monotonic() + WINDOWS_LOCK_TIMEOUT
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
                        f"no lock on {file.name} within {WINDOWS_LOCK_TIMEOUT:g} s"
                    ) from error
            clock.sleep(WINDOWS_LOCK_INTERVAL)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX)


def _unlock_file(file: typing.IO[bytes], *, platform: str = sys.platform) -> None:
    """Releases the lock of an open file."""
    if platform == "win32":
        msvcrt: typing.Any = importlib.import_module("msvcrt")
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def _open_lock_file(*, directory: Path) -> typing.IO[bytes]:
    """
    Opens the lock file of a cache directory, in the system's temporary directory (named by the
    cache directory's path) if the cache directory cannot be written.
    """
    try:
        return open(directory / LOCK_FILE_NAME, "ab")
    except OSError:
        key = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:16]
        return open(Path(tempfile.gettempdir()) / f"bores-numba-cache-{key}.lock", "ab")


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
    :raises OSError: If no lock file can be opened, in the directory or the temporary one, or on
        Windows if the lock is not to be had within `WINDOWS_LOCK_TIMEOUT`.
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
