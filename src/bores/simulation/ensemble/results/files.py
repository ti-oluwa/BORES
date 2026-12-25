"""The files of a results directory: which ones, their names, and writing and reading their JSON."""

import contextlib
import datetime
import decimal
import enum
import json
import os
import re
import stat
import typing
from pathlib import Path
from uuid import uuid4

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.filesystem.files import read_file_bytes, retry_while_open, sync_directory
from bores.filesystem.names import is_reserved_name
from bores.filesystem.safety import check_name, open_new_binary_file
from bores.simulation.ensemble.results.states import STATES_FILE, StateOutput, as_state_output
from bores.types import Boolean, Integer

__all__ = [
    "MAXIMUM_HISTORY_LINE_BYTES",
    "MAXIMUM_REPORT_BYTES",
    "MAXIMUM_RESULT_BYTES",
    "EnsembleOutput",
    "ResultFiles",
    "read_json",
]

T = typing.TypeVar("T")

RESERVED_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
"""Characters Windows does not allow in a file name. A colon would write to a hidden stream."""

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

MAXIMUM_RESULT_BYTES: Integer = 64 * 1024**2
"""Most bytes of a manifest or of a member's `summary.json` that are read. Both hold a few kilobytes,
so a larger one is damaged, and the member is run again."""

MAXIMUM_REPORT_BYTES: Integer = 4 * 1024**3
"""Most bytes of a member's `report.json` that are read. It holds every summary vector of the run,
so it grows with the steps and the wells."""

MAXIMUM_HISTORY_LINE_BYTES: Integer = 16 * 1024**2
"""Most bytes of one line of a member's `history.jsonl` that are read: the report of one step."""

PRIVATE_DIRECTORY_MODE = 0o700
"""Permissions of a results directory with `EnsembleOutput.private`."""

TEMPORARY_SUFFIX_LENGTH = len(f".{2**22}-{'0' * 8}.partial")
"""Most characters `write_file` adds to a name: a dot, a process id of up to seven digits, a dash,
eight hexadecimal digits and `.partial`."""

PARTIAL_SUFFIX = ".partial"
"""What the name of a file ends with until it is whole. It is fixed, so that what a killed process
left can be found."""


def _check_file_name(*, name: str, setting: str) -> None:
    """Checks that a setting is the name of a file on every platform, not a path, and not hidden."""
    check_name(name, what=setting)
    if name.startswith("."):
        raise ValidationError(
            f"`{setting}` must not start with a dot, which the directory keeps for its own "
            f"files, but is {name!r}."
        )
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

    states: str = STATES_FILE
    """Store of a member with its model states, without the extension its format gives it."""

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
    ended), `report.json` (its summary vectors) and `history.jsonl` (its steps), and `states.zarr` or
    `states.h5` (its model states) if `states` is set. The names are the defaults of the `..._file`
    settings. The manifest records all but its own, so a directory is read with the names it was
    written with. One ensemble at a time can use it: it holds the lock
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

    private: Boolean = False
    """
    Make the results directory readable by its owner only (`0o700`), which covers every file below
    it. Files otherwise get the permissions of the process's umask, which is what projects that
    share their results rely on. A directory that is there already and that others can open is
    refused, not changed. Not applied on Windows, whose permissions are not read this way. Needs a
    `directory`, since a temporary one is private already.
    """

    history: Boolean = False
    """Whether to write every step of every member, for `MemberResult.load_history`."""

    states: StateOutput | None = attrs.field(default=None, converter=as_state_output)
    """
    The model states to write for every member, for `MemberResult.load_states`: `False` or `None`
    for none, `True` for those a run yields with `yield_states=True`, a collection of accepted step
    numbers or a function of the step's report for the states at those steps, or a `StateOutput`
    that says more, such as the format. They are written where each member runs, so they use no
    memory in this process and travel through no pipe. Needs a `directory`. With `resume`, a member
    that finished in an earlier run without states is run again.
    """

    manifest_file: str = MANIFEST_FILE
    """Name of the file that marks the directory as holding results. A resume has to give the same."""

    result_file: str = RESULT_FILE
    """Name of the file of a member with how it ended. A resume takes the name the directory has."""

    report_file: str = REPORT_FILE
    """Name of the file of a member with its summary vectors. A resume takes the name the directory
    has."""

    history_file: str = HISTORY_FILE
    """Name of the file of a member with its steps. A resume takes the name the directory has."""

    states_file: str = STATES_FILE
    """Name of the store of a member with its model states, without its extension. A resume takes
    the name the directory has."""

    @property
    def files(self) -> ResultFiles:
        """The four file names."""
        return ResultFiles(
            manifest=self.manifest_file,
            result=self.result_file,
            report=self.report_file,
            history=self.history_file,
            states=self.states_file,
        )

    def __attrs_post_init__(self) -> None:
        self.files  # noqa: B018 - checks the names
        if self.resume and self.directory is None:
            raise ValidationError("`resume` needs the `directory` of the earlier run.")
        if self.private and self.directory is None:
            raise ValidationError(
                "`private` needs the `directory`: a temporary one is private already."
            )
        if self.states is not None and self.directory is None:
            raise ValidationError(
                "`states` needs the `directory` to write them to: a temporary directory may be "
                "in memory, and holds the states of every member until the results are dropped."
            )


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
        with open_new_binary_file(temporary) as file:
            file.write(content)
            file.flush()
            # Without it a power cut can leave the renamed file empty
            os.fsync(file.fileno())
        retry_while_open(lambda: os.replace(temporary, path))
        # Without it a power cut can undo the rename and lose the result
        sync_directory(path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def read_json(*, path: Path, maximum_bytes: Integer) -> typing.Any:
    """
    Reads a JSON file of a results directory, which may be damaged or written by someone else.

    :param path: The file.
    :param maximum_bytes: The most bytes it may hold.
    :returns: What it holds.
    :raises FileNotFoundError: If it is missing.
    :raises ValueError: If it is a link, is not a regular file, is larger than `maximum_bytes`, is not JSON
        or is nested too deeply to be read.
    """
    status = path.lstat()
    if stat.S_ISLNK(status.st_mode):
        raise ValueError(f"{path} is a symbolic link")
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(f"{path} is not a regular file")
    if status.st_size > maximum_bytes:
        raise ValueError(f"{path} holds {status.st_size:,} bytes, over the {maximum_bytes:,} read")

    content = read_file_bytes(path)
    if len(content) > maximum_bytes:
        raise ValueError(f"{path} holds {len(content):,} bytes, over the {maximum_bytes:,} read")
    try:
        return json.loads(content)
    except RecursionError as error:
        raise ValueError(f"{path} is nested too deeply to be read") from error


def to_tuples(fields: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Turns the lists of a JSON object back into tuples."""
    return {
        name: tuple(value) if isinstance(value, list) else value for name, value in fields.items()
    }
