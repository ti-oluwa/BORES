"""The files of a results directory: which ones, their names, and writing and reading them."""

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
from bores.files.names import is_reserved_name, to_path
from bores.files.operations import read_file_bytes, retry_while_open, sync_directory
from bores.files.safety import check_name, open_new_binary_file
from bores.serde.utils import safe_json_dumps
from bores.simulation.ensemble.results.formats import (
    check_format,
    drop_none,
    get_format,
    load_data,
)
from bores.simulation.ensemble.results.states import STATES_FILE, StateOutput, as_state_output
from bores.types import Boolean, Integer

if typing.TYPE_CHECKING:
    from bores.outputs.run import OutputPlan

__all__ = [
    "MAXIMUM_HISTORY_LINE_BYTES",
    "MAXIMUM_REPORT_BYTES",
    "MAXIMUM_RESULT_BYTES",
    "EnsembleOutput",
    "ResultFiles",
    "dump_data",
    "dump_report",
    "read_data",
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
    """File of the directory that marks it as holding the results of an ensemble. Its extension,
    `.json`, `.toml`, `.yaml` or `.yml`, is the format of it."""

    result: str = RESULT_FILE
    """File of a member with how it ended, in the format of its extension."""

    report: str = REPORT_FILE
    """File of a member with its summary vectors, in the format of its extension."""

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
        # Their extension chooses the format, and a missing package is found here and not mid-run
        for setting in ("manifest", "result", "report"):
            check_format(name=names[setting], setting=f"{setting}_file")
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

    The extension of `manifest_file`, `result_file` and `report_file` chooses their format: `.json`
    (the default), `.toml` or `.yaml`/`.yml`, and nothing else does. YAML needs PyYAML (`pip
    install bores-framework[yaml]`) and TOML `tomli-w`, and `tomli` before Python 3.11 (`[toml]`),
    and a missing one is an error when the output is made. TOML has no null, so a key whose value is
    `None` is left out of a TOML file and reads back as `None`, and a `None` inside a list is
    refused. `history_file` stays JSON lines.
    """

    directory: Path | None = attrs.field(
        default=None, converter=attrs.converters.optional(lambda value: to_path(value).absolute())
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

    case_files: "OutputPlan | None" = None
    """
    The result files (summary, restart, grid, text reports) each member writes, as this plan says
    them, into its own directory under `members/<id>`. The plan's `directory` is not used, and it
    replaces what is there from an earlier attempt at the member. `None` writes none. Every member
    writes the same grid and static properties files unless the plan has `grid=False` and
    `initial=False`. Needs a `directory`.
    """

    manifest_file: str = MANIFEST_FILE
    """Name of the file that marks the directory as holding results. A resume has to give the same,
    and its extension is the format of the file."""

    result_file: str = RESULT_FILE
    """Name of the file of a member with how it ended, in the format of its extension. A resume takes
    the name the directory has."""

    report_file: str = REPORT_FILE
    """Name of the file of a member with its summary vectors, in the format of its extension. A
    resume takes the name the directory has."""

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
        if self.case_files is not None and self.directory is None:
            raise ValidationError(
                "`case_files` needs the `directory` to write them to: a temporary directory "
                "would hold the files of every member until the results are dropped."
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


def dump_data(*, value: typing.Any, name: str) -> bytes:
    """
    Writes data in the format of a file name.

    :param value: Tables, lists and plain values. Numpy values, enums, paths, sets and tuples are
        turned into plain ones with `to_plain`, and a key that is not text into text, as JSON does.
        TOML has no null, so a key whose value is `None` is left out of it.
    :param name: The name of the file, whose extension chooses the format.
    :returns: The text of the file, UTF-8.
    :raises ValueError: If TOML is asked for and a list holds `None`.
    """
    kind = get_format(name=name, setting="file name")
    if kind == "json":
        return json.dumps(value, default=to_plain, indent=2).encode()
    # What the writers do not know is turned into what JSON has, and read back as the plain
    # tables, lists and values all three formats share
    plain = json.loads(json.dumps(value, default=to_plain))
    if kind == "yaml":
        import yaml

        dumper: typing.Any = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
        return yaml.dump(plain, Dumper=dumper, sort_keys=False, allow_unicode=True).encode()
    import tomli_w

    return tomli_w.dumps(drop_none(plain, name=name)).encode()


def dump_report(*, value: typing.Any, name: str) -> bytes:
    """
    Writes the summary vectors of a member, which are large: JSON is written by a faster encoder.

    :param value: The `dump` of the report.
    :param name: The name of the file, whose extension chooses the format.
    :returns: The text of the file, UTF-8.
    """
    if get_format(name=name, setting="file name") == "json":
        return safe_json_dumps(value)
    return dump_data(value=value, name=name)


def read_data(*, path: Path, maximum_bytes: Integer) -> typing.Any:
    """
    Reads a JSON, TOML or YAML file of a results directory, which may be damaged or written by
    someone else.

    :param path: The file. Its extension chooses the format.
    :param maximum_bytes: The most bytes it may hold.
    :returns: What it holds. A key a TOML file leaves out for its `None` is missing.
    :raises FileNotFoundError: If it is missing.
    :raises ValueError: If it is a link, is not a regular file, is larger than `maximum_bytes`, is
        not of its format, holds a value a result file does not (TOML and YAML) or is nested too
        deeply to be read.
    :raises UnsafeDataError: If a YAML file has an alias, which a result file never has.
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
    return load_data(content=content, name=path.name)


def to_tuples(fields: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Turns the lists of a JSON object back into tuples."""
    return {
        name: tuple(value) if isinstance(value, list) else value for name, value in fields.items()
    }
