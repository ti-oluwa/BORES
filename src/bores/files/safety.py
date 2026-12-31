"""Names and paths that come from a file or a form, and the files made from them."""

import contextlib
import os
import re
import stat
import typing
from pathlib import Path

from bores.errors import UnsafePathError, ValidationError
from bores.types import Integer

__all__ = [
    "MAXIMUM_NAME_BYTES",
    "check_name",
    "join_below",
    "open_binary_file_for_update",
    "open_new_binary_file",
    "open_new_text_file",
]

MAXIMUM_NAME_BYTES: Integer = 255
"""Most bytes, encoded as UTF-8, that a file name may have. It is what most file systems take."""

_UNSAFE_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\[\]]")
"""Control characters, which log lines and terminals act on, and the brackets of a glob pattern,
which make a name stand for others when it is used as one."""


def check_name(name: typing.Any, *, what: str) -> str:
    """
    Checks that a name is one path component: no separator, no `.` or `..`, no control character, no
    glob bracket, and not longer than a file system takes.

    :param name: What to check.
    :param what: What the name is, for the message: such as `"manifest_file"`.
    :returns: The name.
    :raises ValidationError: If it is not.
    """
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValidationError(f"`{what}` must be a file name, but is {name!r}.")
    if "/" in name or "\\" in name:
        raise ValidationError(f"`{what}` must be a file name without a path, but is {name!r}.")
    if _UNSAFE_CHARACTERS.search(name):
        raise ValidationError(
            f"`{what}` must be a file name without control characters or `[` and `]`, but is "
            f"{name!r}."
        )
    if len(name.encode("utf-8", errors="surrogatepass")) > MAXIMUM_NAME_BYTES:
        raise ValidationError(
            f"`{what}` must be at most {MAXIMUM_NAME_BYTES} bytes long, but has "
            f"{len(name.encode('utf-8', errors='surrogatepass'))}."
        )
    return name


def join_below(root: Path, *names: str) -> Path:
    """
    Joins names to a directory and checks that none of the directories on the way is a link, so that
    what is made or removed there stays inside `root`. A component that does not exist is fine.
    `root` itself may be a link, since results are put on other disks on purpose.

    :param root: The directory.
    :param names: The components below it, each one a name that `check_name` takes.
    :returns: The path.
    :raises ValidationError: If a name is not a name.
    :raises UnsafePathError: If a component below `root` is a symbolic link or, on Windows, a
        junction.
    """
    path = Path(root)
    for name in names:
        path = path / check_name(name, what="path component")
        try:
            status = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(status.st_mode) or _is_junction(status):
            raise UnsafePathError(
                f"{path} is a symbolic link. A results directory holds no links; remove it if you "
                "do not know it."
            )
    return path


def _is_junction(status: os.stat_result) -> bool:
    """Whether a path is a Windows junction or another reparse point that is not a plain file."""
    attributes = getattr(status, "st_file_attributes", 0)
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(attributes & reparse)


def _open_new_descriptor(path: Path) -> int:
    """Makes a file that must not exist yet, without following a link of its name."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= (
        getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    )
    return os.open(path, flags, 0o666)


def open_new_binary_file(path: Path, *, buffering: Integer = -1) -> typing.BinaryIO:
    """
    Opens a file for writing bytes. It must not exist yet, and a link of its name is not followed.

    :param path: The file.
    :param buffering: As for `open`: `0` for a file whose every write goes straight to the system.
    :returns: The open file, which the caller closes.
    :raises FileExistsError: If something is there, a link included.
    """
    descriptor = _open_new_descriptor(path)
    try:
        return os.fdopen(descriptor, "wb", buffering=int(buffering))
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(descriptor)
        raise


def open_new_text_file(path: Path, *, encoding: str, buffering: Integer = -1) -> typing.TextIO:
    """
    Opens a file for writing text. It must not exist yet, and a link of its name is not followed.

    :param path: The file.
    :param encoding: Text encoding.
    :param buffering: As for `open`: `1` for a file that is written line by line.
    :returns: The open file, which the caller closes.
    :raises FileExistsError: If something is there, a link included.
    """
    descriptor = _open_new_descriptor(path)
    try:
        return os.fdopen(descriptor, "w", buffering=int(buffering), encoding=encoding)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(descriptor)
        raise


def open_binary_file_for_update(path: Path, *, buffering: Integer = -1) -> typing.BinaryIO:
    """
    Opens a file for reading and writing bytes, without truncating it. It is made if it does not
    exist, and a link of its name is not followed.

    :param path: The file.
    :param buffering: As for `open`: `0` for a file whose every write goes straight to the system.
    :returns: The open file, positioned at its start, which the caller closes.
    :raises OSError: If the file cannot be opened, or is a link.
    """
    flags = os.O_RDWR | os.O_CREAT
    flags |= (
        getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(path, flags, 0o666)
    try:
        return os.fdopen(descriptor, "r+b", buffering=int(buffering))
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(descriptor)
        raise
