"""The files of a results directory: which ones, their names, and writing and reading their JSON."""

import contextlib
import datetime
import decimal
import enum
import json
import os
import re
import sys
import time as clock
import typing
from pathlib import Path
from uuid import uuid4

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.types import Boolean

__all__ = ["EnsembleOutput", "ResultFiles", "is_reserved_name", "retry_while_open"]

T = typing.TypeVar("T")

RESERVED_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
"""Characters Windows does not allow in a file name. A colon would write to a hidden stream."""

RESERVED_NAMES = re.compile(r"(con|prn|aux|nul|(com|lpt)[0-9\u00b9\u00b2\u00b3])", re.IGNORECASE)
"""Names of devices on Windows, which are no files, with any extension or none."""

OPEN_FILE_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
"""Seconds between the tries of `retry_while_open`. A virus scanner or an indexer that looks at a new
file is done with it in less."""

MANIFEST_FILE = "manifest.json"
"""Default of `EnsembleOutput.manifest_file`: the file that marks a directory as holding the results
of an ensemble."""

RESULT_FILE = "summary.json"
"""Default of `EnsembleOutput.result_file`: the file with how a member ended. It is written last, so
a member without one has not ended."""

REPORT_FILE = "report.json"
"""Default of `EnsembleOutput.report_file`: the file with a member's summary vectors."""

HISTORY_FILE = "history.jsonl"
"""Default of `EnsembleOutput.history_file`: the file with a member's step and rejection reports, one
JSON object on each line."""

LOCK_FILE = "ensemble.lock"
"""The file whose lock an ensemble holds while it writes to a results directory. It is fixed on
purpose: two ensembles have to agree on it."""

MEMBERS_DIRECTORY = "members"
"""The directory with a directory for each member. It is part of the format, so it is not a setting."""

LOCKS_DIRECTORY = "locks"
"""The directory with a lock file for each member. It is fixed for the same reason as `LOCK_FILE`."""

PARTIAL_SUFFIX = ".partial"
"""What the name of a file ends with until it is whole. It is fixed, so that what a killed process
left can be found."""


def is_reserved_name(name: str) -> Boolean:
    """
    Says whether a name means a device on Windows. It is checked on every platform, so results can be
    copied from one to another.

    :param name: The name of a file or directory.
    :returns: Whether it does, such as `"NUL"` or `"con.json"`.
    """
    return RESERVED_NAMES.fullmatch(name.split(".")[0].rstrip()) is not None


def _check_file_name(*, name: str, setting: str) -> None:
    """Checks that a setting is the name of a file on every platform, not a path."""
    if not isinstance(name, str) or not name or name in (".", "..") or "\0" in name:
        raise ValidationError(f"`{setting}` must be a file name, but is {name!r}.")
    if "/" in name or "\\" in name:
        raise ValidationError(f"`{setting}` must be a file name without a path, but is {name!r}.")
    if RESERVED_CHARACTERS.search(name) or name[-1] in ". " or is_reserved_name(name):
        raise ValidationError(f"`{setting}` must be a file name Windows allows, but is {name!r}.")


@attrs.frozen(kw_only=True)
class ResultFiles:
    """The names of the files of a results directory."""

    manifest: str = MANIFEST_FILE
    """File of the directory that marks it as holding the results of an ensemble."""

    result: str = RESULT_FILE
    """File of a member with how it ended."""

    report: str = REPORT_FILE
    """File of a member with its summary vectors."""

    history: str = HISTORY_FILE
    """File of a member with its steps."""

    def __attrs_post_init__(self) -> None:
        names = {field.name: getattr(self, field.name) for field in attrs.fields(type(self))}
        for setting, name in names.items():
            _check_file_name(name=name, setting=f"{setting}_file")
        # File systems that ignore case would put two of them in one file
        if len({name.casefold() for name in names.values()}) != len(names):
            raise ValidationError(f"The file names must all differ, but are {names}.")
        if self.manifest.casefold() in (LOCK_FILE, MEMBERS_DIRECTORY, LOCKS_DIRECTORY):
            raise ValidationError(
                f"`manifest_file` must not be {self.manifest!r}, which is taken."
            )


@attrs.frozen(kw_only=True)
class EnsembleOutput:
    """
    What an ensemble writes to disk, and where.

    A results directory holds `manifest.json` and, in `members/<id>`, `summary.json` (how the member
    ended), `report.json` (its summary vectors) and `history.jsonl` (its steps). The names are the
    defaults of the four `..._file` settings. The manifest records the other three, so a directory
    is read with the names it was written with. One ensemble at a time can use it: it holds the lock
    of `ensemble.lock`, and each member that of its file in `locks`.
    """

    directory: Path | None = attrs.field(
        default=None, converter=attrs.converters.optional(lambda value: Path(value).absolute())
    )
    """
    The results directory, made if it is missing. `None` for a temporary one, removed when the
    ensemble's results are no longer used.
    """

    resume: Boolean = False
    """
    Skip the members that finished in an earlier run into `directory` and take their results from
    it. The others, failed and stopped ones included, are run. A member is known by its id, its
    parameters and what its case is made from: the path of the deck with its options and changes, the
    name of the function, or the values of a case that is built. If one of them differs, the resume
    is refused. A change inside a deck's files or a function is not noticed.
    """

    history: Boolean = False
    """Whether to write every step of every member, for `MemberResult.load_history`."""

    manifest_file: str = MANIFEST_FILE
    """Name of the file that marks the directory as holding results. A resume has to give the same."""

    result_file: str = RESULT_FILE
    """Name of the file of a member with how it ended. A resume takes the name the directory has."""

    report_file: str = REPORT_FILE
    """Name of the file of a member with its summary vectors. A resume takes the name the directory
    has."""

    history_file: str = HISTORY_FILE
    """Name of the file of a member with its steps. A resume takes the name the directory has."""

    @property
    def files(self) -> ResultFiles:
        """The four file names."""
        return ResultFiles(
            manifest=self.manifest_file,
            result=self.result_file,
            report=self.report_file,
            history=self.history_file,
        )

    def __attrs_post_init__(self) -> None:
        self.files  # noqa: B018 - checks the names
        if self.resume and self.directory is None:
            raise ValidationError("`resume` needs the `directory` of the earlier run.")


def to_plain(value: typing.Any) -> typing.Any:
    """Turns what JSON has no form for into something it has. Used as a `json` default."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, typing.Mapping):
        return dict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=lambda item: json.dumps(item, default=to_plain))
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (datetime.timedelta, decimal.Decimal)):
        return str(value)
    # A `repr` may hold an address, which differs on every run
    return f"<{type(value).__module__}.{getattr(value, '__qualname__', type(value).__qualname__)}>"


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


def write_file(*, path: Path, content: bytes) -> None:
    """
    Writes a file whole or not at all: under a temporary name first, which no other writer has, then
    renamed.

    :param path: The file. One that is there is replaced.
    :param content: What to write.
    :raises OSError: If it cannot be written. Nothing is left of it then.
    """
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{uuid4().hex[:8]}{PARTIAL_SUFFIX}")
    try:
        with open(temporary, "wb") as file:
            file.write(content)
            file.flush()
            # Without it a power cut can leave the renamed file empty
            os.fsync(file.fileno())
        retry_while_open(lambda: os.replace(temporary, path))
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def to_tuples(fields: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Turns the lists of a JSON object back into tuples."""
    return {
        name: tuple(value) if isinstance(value, list) else value for name, value in fields.items()
    }
