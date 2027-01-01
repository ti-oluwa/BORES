"""What Windows allows as the name and length of a path, checked on every platform where it can be."""

import os
import re
import sys
from pathlib import Path

from bores.types import Boolean, Integer, PathOrStr

__all__ = [
    "WINDOWS_PATH_LIMIT",
    "are_long_paths_enabled",
    "get_path_length_problem",
    "is_reserved_name",
    "to_path",
]


def to_path(path: PathOrStr) -> Path:
    """
    Turns a path as a caller gives it into a `Path`. Public entry points take a `str` or any
    path-like, and everything behind them takes a `Path`, so each casts once, here.

    :param path: A `str` or a path-like, one whose name is `bytes` included.
    :returns: The path.
    """
    return Path(os.fsdecode(path))


RESERVED_NAMES = re.compile(r"(con|prn|aux|nul|(com|lpt)[0-9\u00b9\u00b2\u00b3])", re.IGNORECASE)
"""Names of devices on Windows, which are no files, with any extension or none. `aux.h5` and
`NUL.json` fail there with [WinError 66] or [WinError 5]."""

WINDOWS_PATH_LIMIT = 259
"""Most characters of a path that Windows takes without long path support (`MAX_PATH` of 260 counts
the terminating null). A fact of Windows."""


def is_reserved_name(name: str) -> Boolean:
    """
    Says whether a name means a device on Windows. It is checked for ensemble members on every
    platform, so results can be copied from one to another.

    :param name: The name of a file or directory.
    :returns: Whether it does, such as `"NUL"` or `"con.json"`.
    """
    return RESERVED_NAMES.fullmatch(name.split(".")[0].rstrip()) is not None


def are_long_paths_enabled(*, platform: str = sys.platform) -> Boolean:
    """
    Asks Windows whether this process may use paths longer than `WINDOWS_PATH_LIMIT`, which needs
    Windows 10 version 1607 or newer with `LongPathsEnabled` set, and a program that says it can.

    :param platform: `sys.platform` of the machine.
    :returns: `True` elsewhere, and on Windows if it says so. `False` if it cannot be asked.
    """
    if platform != "win32":
        return True
    try:
        import ctypes

        return bool(ctypes.windll.ntdll.RtlAreLongPathsEnabled())  # type: ignore[attr-defined]
    except Exception:
        return False


def get_path_length_problem(
    path: Path, *, extra: Integer = 0, platform: str = sys.platform
) -> str | None:
    """
    Says why a path, and what is written below it, is too long for Windows, which gives an error
    that does not name the length.

    :param path: The directory or file.
    :param extra: Characters of the longest path below it, with its separator.
    :param platform: `sys.platform` of the machine.
    :returns: A sentence with the length, the limit and what to do, `None` if the path is fine, or
        the platform is not Windows, or Windows takes long paths.
    """
    if platform != "win32" or are_long_paths_enabled(platform=platform):
        return None
    length = len(os.path.abspath(path)) + extra
    if length <= WINDOWS_PATH_LIMIT:
        return None
    return (
        f"The longest path below {path} would have {length} characters, and Windows allows "
        f"{WINDOWS_PATH_LIMIT} unless long paths are turned on (the registry value "
        "LongPathsEnabled, on Windows 10 version 1607 or newer). Use a shorter path, or turn long "
        "paths on."
    )
