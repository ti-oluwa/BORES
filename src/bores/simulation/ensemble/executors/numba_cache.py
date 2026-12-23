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
"""

import contextlib
import errno
import functools
import hashlib
import inspect
import logging
import re
import sys
import tempfile
import typing
from pathlib import Path

import numba

from bores.types import Boolean

__all__ = ["install_numba_cache_lock", "lock_cache_directory"]

logger = logging.getLogger(__name__)

LOCK_FILE_NAME = ".bores-numba-cache.lock"
"""Name of the lock file in a cache directory. It is left there: removing it would let a process
that waits on the old file and one that makes a new one both hold the lock."""

OLDEST_NUMBA_VERSION = (0, 63)
"""First numba version, as `(major, minor)`, the patch is meant for."""

UNSUPPORTED_NUMBA_VERSION = (1, 0)
"""First numba version the patch is not applied to, since its private classes may differ."""

_INSTALLED_MARK = "_bores_cache_lock"
"""Attribute that marks numba's save method as already wrapped."""


def _lock_file(file: typing.IO[bytes]) -> None:
    """Waits for the exclusive lock of an open file. Closing the file releases it."""
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        while True:
            try:
                # Tries for about ten seconds, then raises
                msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX)


def _unlock_file(file: typing.IO[bytes]) -> None:
    """Releases the lock of an open file."""
    if sys.platform == "win32":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def _open_lock_file(*, directory: Path) -> typing.IO[bytes]:
    """Opens the lock file of a cache directory, in the system's temporary directory (named by the
    cache directory's path) if the cache directory cannot be written."""
    try:
        return open(directory / LOCK_FILE_NAME, "ab")
    except OSError:
        key = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:16]
        return open(Path(tempfile.gettempdir()) / f"bores-numba-cache-{key}.lock", "ab")


@contextlib.contextmanager
def lock_cache_directory(*, directory: Path) -> typing.Iterator[None]:
    """
    Holds the lock of a cache directory, waiting for whoever has it.

    It keeps out other processes and other threads of this one. It is released on leaving the
    block, also by an exception, and by the operating system if the process dies. It cannot be
    entered twice by one thread.

    :param directory: The cache directory.
    :returns: A context manager.
    :raises OSError: If no lock file can be opened, in the directory or the temporary one.
    """
    with _open_lock_file(directory=directory) as file:
        _lock_file(file)
        try:
            yield
        finally:
            _unlock_file(file)


def _get_numba_version() -> tuple[int, int] | None:
    """Numba's `(major, minor)`, `None` if its version string has no such form."""
    match = re.match(r"(\d+)\.(\d+)", numba.__version__)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _find_cache_file_class() -> typing.Any | None:
    """Numba's private class that saves a cache entry, `None` if it is not the one expected."""
    from numba.core import caching

    cache_file = getattr(caching, "IndexDataCacheFile", None)
    save = getattr(cache_file, "save", None)
    if cache_file is None or save is None:
        return None
    if list(inspect.signature(save).parameters) != ["self", "key", "data"]:
        return None
    if "cache_path" not in inspect.signature(cache_file).parameters:
        return None
    return cache_file


def install_numba_cache_lock() -> Boolean:
    """
    Makes every numba cache save in this process hold the lock of its cache directory.

    Call it in each worker process before it runs a BORES kernel. Calling it again does nothing.
    It affects this process only, and every numba function in it, not just those of BORES.

    Numba has no public way to do this, so the `save` method of its private class
    `numba.core.caching.IndexDataCacheFile` is replaced. A numba release may rename or change that
    class. The numba version, the class and its signatures are therefore checked first. If they are
    not the ones expected, nothing is replaced and a warning is logged: kernels still compile and
    are cached, but without protection from two processes saving at once.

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
                stack.enter_context(lock_cache_directory(directory=Path(self._cache_path)))
            except OSError as error:
                # An unlocked save could damage the cache. Without the entry, it only compiles again
                logger.warning("A compiled kernel is not cached: no lock on the cache: %s", error)
                return
            original_save(self, key, data)

    setattr(save_with_lock, _INSTALLED_MARK, True)
    cache_file.save = save_with_lock
    return True
