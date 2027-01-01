"""
The results directory of an ensemble, and going on from what an earlier run left in it.

**Who may write to it**: use a directory that only you, or people you trust, can write to. The
directory refuses a link in the places it uses, a result file that names another place, and a file
that is not what it claims, but it cannot tell a received directory from one you wrote. Read the
results of someone else, do not resume into them. Files follow the umask: set `umask 077`, or
`EnsembleOutput(private=True)` for a directory only you can open. `summary.json` holds the path of the
deck and, for a failed member, the traceback, so look at it before the directory is shared.
"""

import logging
import os
import shutil
import stat
import sys
import tempfile
import typing
import weakref
from pathlib import Path

import attrs

from bores.errors import LocalLocksError, UnsafePathError, ValidationError
from bores.files.locks import FileLock
from bores.files.names import get_path_length_problem
from bores.files.operations import refresh_directory
from bores.files.safety import join_below
from bores.outputs.run import OutputError
from bores.profiling import RunProfile
from bores.serde.stores.base import DIRECTORY_STORE_EXTRA_LENGTH
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.hints import Hint
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.results.base import MemberResult
from bores.simulation.ensemble.results.files import (
    LOCK_FILE,
    LOCKS_DIRECTORY,
    MAXIMUM_RESULT_BYTES,
    MEMBERS_DIRECTORY,
    PRIVATE_DIRECTORY_MODE,
    TEMPORARY_SUFFIX_LENGTH,
    EnsembleOutput,
    ResultFiles,
    dump_data,
    read_data,
    to_tuples,
    write_file,
)
from bores.simulation.ensemble.results.formats import FORMAT_EXTENSIONS, drop_none, get_format
from bores.simulation.ensemble.results.identity import (
    Digester,
    describe_source,
    describe_source_alternatives,
    dump_parameters,
    is_opaque,
    make_plain,
)
from bores.simulation.ensemble.results.states import (
    STATE_FORMATS,
    estimate_state_bytes,
    get_states_file,
)
from bores.simulation.ensemble.scheduler import MemberState
from bores.simulation.monitoring.metrics import Metric
from bores.solvers.newton.ledger import MaterialBalanceLedger
from bores.types import Boolean

__all__ = ["ResultsDirectory"]

logger = logging.getLogger(__name__)

CHECKPOINTS_SUFFIX = ".checkpoints.zarr"
"""What the name of the store of a member's checkpoints adds to that of its store of states, at
most."""

RESULTS_FORMAT = 1
"""Version of the files of a results directory. It is fixed on purpose: it says how to read them, so
it is not a setting."""


class ResultsDirectory:
    """
    Where an ensemble keeps its files. A temporary one is removed when nothing refers to it.

    Making one takes the lock of the directory, so no other ensemble writes to it until `release`.
    """

    def __init__(self, *, output: EnsembleOutput, ensemble: Ensemble) -> None:
        """
        :param output: Where to write, and whether to go on from what is there.
        :param ensemble: The ensemble, for its name and members.
        :raises ValidationError: If the directory holds results and they are not to be resumed, or
            another ensemble is writing to it.
        """
        self.is_temporary = output.directory is None
        self.files = output.files
        self.keeps_history = output.history
        """Whether this run writes the history of its members, so that a member an earlier run
        finished without one is run again."""
        self.states = output.states
        """The states this run writes for its members, so that a member an earlier run finished
        without any is run again."""
        self.lock: FileLock | None = None
        """Keeps other ensembles out, `None` for a temporary directory."""
        self.sources: dict[str, str] = {}
        self.source_alternatives: dict[str, list[str]] = {}
        """Other texts for a deck that is a file (relative path, size and digest), by member id."""
        """What each member's case is made from, by id. Empty for a temporary directory, which is
        never resumed."""
        self.positional_ids = frozenset(
            str(index) for index, member in enumerate(ensemble.members) if member.id == str(index)
        )
        """Ids that say no more than where a member is in the list."""
        self._manifest = {
            "format": RESULTS_FORMAT,
            "name": ensemble.name,
            "members": ensemble.member_ids,
        }
        if output.directory is None:
            self.path = Path(tempfile.mkdtemp(prefix="bores-ensemble-"))
            weakref.finalize(self, shutil.rmtree, self.path, ignore_errors=True)
            return

        self.path = output.directory
        self._check_path_length(ensemble=ensemble)
        self._check_unused(resume=output.resume)
        self._make_directory(private=output.private)
        try:
            self.lock = FileLock(path=self.path / LOCK_FILE, refuse_local_locks=True).acquire()
        except TimeoutError as error:
            raise ValidationError(
                f"Another ensemble is writing to {self.path}. Wait for it to end, or choose "
                "another directory."
            ) from error
        except LocalLocksError as error:
            raise ValidationError(f"{self.path} cannot be shared by machines. {error}") from error
        except UnsafePathError as error:
            raise ValidationError(f"{self.path} cannot be used. {error}") from error
        try:
            # It may have been used while the lock was not held
            self._check_unused(resume=output.resume)
            self._check_for_links(ensemble=ensemble, files=self.files)
            if output.resume:
                self.files = self._read_files(default=self.files)
                self._check_for_links(ensemble=ensemble, files=self.files)
            self._check_state_space(ensemble=ensemble)
            digester = Digester()
            self.sources = {
                str(member.id): describe_source(member=member, digester=digester)
                for member in ensemble.members
            }
            self.source_alternatives = {
                str(member.id): describe_source_alternatives(
                    member=member, digester=digester, directory=self.path
                )
                for member in ensemble.members
            }
        except BaseException:
            self.release()
            raise

    def _make_directory(self, *, private: Boolean) -> None:
        """
        Makes the directory, readable by its owner only if `private`.

        :param private: Whether others may not open it.
        :raises ValidationError: If it is there already, `private` is set and others can open it.
        """
        if not private or sys.platform == "win32":
            self.path.mkdir(parents=True, exist_ok=True)
            return
        try:
            self.path.mkdir(mode=PRIVATE_DIRECTORY_MODE, parents=True)
        except FileExistsError:
            mode = stat.S_IMODE(self.path.stat().st_mode)
            if mode & 0o077:
                raise ValidationError(
                    f"{self.path} is open to others (mode {mode:04o}), and `private=True` asks for "
                    "a directory only its owner can open. Change its mode with `chmod 700`, or "
                    "choose another directory."
                ) from None

    def _check_for_links(self, *, ensemble: Ensemble, files: ResultFiles) -> None:
        """
        Checks that the places an ensemble reads and writes below the directory are not links, which
        a received or a shared directory can use to have files outside it read or removed.

        :param ensemble: The ensemble, whose members' places are checked.
        :param files: The names of the files.
        :raises UnsafePathError: If one is a symbolic link.
        """
        join_below(self.path, MEMBERS_DIRECTORY)
        join_below(self.path, LOCKS_DIRECTORY)
        join_below(self.path, files.manifest)
        for member_id in ensemble.member_ids:
            self.get_member_directory(str(member_id))
            self.get_member_lock(str(member_id))

    def _check_path_length(self, *, ensemble: Ensemble, platform: str = sys.platform) -> None:
        """
        :raises ValidationError: If, on Windows without long paths, the longest file of a member
            would have a path longer than the system takes. It says how long, and what to do.
        """
        longest_id = max((len(str(member_id)) for member_id in ensemble.member_ids), default=0)
        longest_name = max(len(name) for name in attrs.astuple(self.files))
        prefix = len(os.sep) + len(MEMBERS_DIRECTORY) + len(os.sep) + longest_id + len(os.sep)
        extra = prefix + longest_name + TEMPORARY_SUFFIX_LENGTH
        if ensemble.output.states is not None:
            # A store is a directory, and its entries are files in it
            extra = max(
                extra,
                prefix
                + len(self.files.states)
                + len(CHECKPOINTS_SUFFIX)
                + DIRECTORY_STORE_EXTRA_LENGTH,
            )
        problem = get_path_length_problem(self.path, extra=extra, platform=platform)
        if problem is not None:
            raise ValidationError(f"{problem} Member ids add up to {longest_id} characters.")

    def _check_state_space(self, *, ensemble: Ensemble) -> None:
        """
        Checks that the disk has room for at least one state of the largest case that is given
        built, besides the free space that is to stay. It is a lower bound: how many states there
        will be is not known, and a case that is built in the worker is not seen.

        :param ensemble: The ensemble.
        :raises ValidationError: If it does not.
        """
        output = self.states
        if output is None:
            return

        largest = max(
            (
                estimate_state_bytes(case=member.case, precision=output.precision)
                for member in ensemble.members
                if isinstance(member.case, SimulationCase)
            ),
            default=0,
        )
        free = shutil.disk_usage(self.path).free
        if free < output.minimum_free_space + largest:
            raise ValidationError(
                f"There are {free} bytes free on the disk of {self.path}. One state of the largest "
                f"case is about {largest} bytes and {output.minimum_free_space} have to stay free "
                "(`StateOutput.minimum_free_space`), so no state could be written."
            )

    def _check_unused(self, *, resume: Boolean) -> None:
        """
        :param resume: Whether results that are there are to be resumed.
        :raises ValidationError: If there are some and they are not. Their manifest is found
            in any of the formats.
        """
        stem = Path(self.files.manifest).stem
        # The manifest of an earlier run in another format marks the directory as used as well
        names = {self.files.manifest, *(stem + extension for extension in FORMAT_EXTENSIONS)}
        if not resume and any((self.path / name).exists() for name in names):
            raise ValidationError(
                f"{self.path} has the results of an ensemble already. Pass `resume=True` to "
                "go on from them, or choose another directory."
            )

    def write_manifest(self) -> None:
        """
        Marks the directory as holding the results of the ensemble. Until then it can still be
        given to another one.

        :raises OSError: If it cannot be written.
        """
        names = {
            "result": self.files.result,
            "report": self.files.report,
            "history": self.files.history,
            "states": self.files.states,
        }
        write_file(
            path=join_below(self.path, self.files.manifest),
            content=dump_data(value={**self._manifest, "files": names}, name=self.files.manifest),
        )

    def release(self) -> None:
        """Lets other ensembles write to the directory. Its files can still be read."""
        if self.lock is not None:
            self.lock.release()

    def _read_files(self, *, default: ResultFiles) -> ResultFiles:
        """
        :param default: The names to use for what the manifest does not name.
        :returns: The file names the directory was written with, so that what is there is read
            as written. The `default` if there is no manifest or it names none.
        """
        try:
            names = read_data(
                path=join_below(self.path, default.manifest), maximum_bytes=MAXIMUM_RESULT_BYTES
            )["files"]
            return ResultFiles(
                manifest=default.manifest,
                result=names["result"],
                report=names["report"],
                history=names["history"],
                # A directory written before the states were kept has no name for them
                states=names.get("states", default.states),
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            if not isinstance(error, FileNotFoundError):
                logger.warning(
                    "The file names of %s are not in its manifest, so %s are used: %s",
                    self.path,
                    default,
                    error,
                )
            return default

    def get_member_directory(self, member_id: str) -> Path:
        """
        :param member_id: Id of a member.
        :returns: The directory of its files, which may not exist yet.
        :raises UnsafePathError: If it, or the directory of the members, is a symbolic link.
        """
        return join_below(self.path, MEMBERS_DIRECTORY, member_id)

    def get_member_lock(self, member_id: str) -> Path | None:
        """
        :param member_id: Id of a member.
        :returns: The file whose lock its worker holds, `None` for a temporary directory. A worker
            can outlive a killed parent for a moment, when the next ensemble has the directory.
        """
        if self.is_temporary:
            return None
        return join_below(self.path, LOCKS_DIRECTORY, f"{member_id}.lock")

    def write_result(self, *, result: MemberResult) -> None:
        """
        Writes how a member ended.

        :param result: The result.
        :raises OSError: If it cannot be written.
        """
        summary = result.summary
        content = {
            "format": RESULTS_FORMAT,
            "member": result.id,
            "status": result.status,
            "reason": result.reason,
            "attempts": result.attempts,
            "wall_time": result.wall_time,
            "peak_memory": result.peak_memory,
            "parameters": make_plain(result.parameters),
            "source": self.sources.get(result.id),
            "source_alternatives": self.source_alternatives.get(result.id, []),
            "warnings": result.warnings,
            "has_report": (result.directory / self.files.report).exists(),
            "states": (
                None
                if result.states_file is None
                else {
                    "file": result.states_file,
                    "count": result.state_count,
                    "failures": result.state_failures,
                }
            ),
            "summary": None if summary is None else attrs.asdict(summary),
            "failure": None if result.failure is None else attrs.asdict(result.failure),
        }
        result.directory.mkdir(parents=True, exist_ok=True)
        write_file(
            path=result.directory / self.files.result,
            content=dump_data(value=content, name=self.files.result),
        )

    def _read_result_file(self, *, directory: Path) -> typing.Any:
        """
        Reads the result file of a member. If it is missing, the directories that hold it are
        refreshed and it is read once more, since on NFS a file another host wrote may not be
        seen for 30 seconds, and a finished member would be run again.

        :raises FileNotFoundError: If the member has no result file.
        :raises ValueError: If it is not a regular file, is too large or is not JSON.
        """
        path = directory / self.files.result
        try:
            return read_data(path=path, maximum_bytes=MAXIMUM_RESULT_BYTES)
        except FileNotFoundError:
            refresh_directory(directory)
            refresh_directory(directory.parent)
            return read_data(path=path, maximum_bytes=MAXIMUM_RESULT_BYTES)

    def _comparable(self, *, parameters: typing.Mapping[str, typing.Any], written: str) -> str:
        """
        :param parameters: The parameters of a member now.
        :param written: Their text, as `dump_parameters` gives it.
        :returns: What a result file of this directory holds for equal parameters: a TOML file
            leaves out the parameters whose value is `None`, so they are left out here too.
        """
        if get_format(name=self.files.result, setting="result_file") != "toml":
            return written
        try:
            return dump_parameters(drop_none(make_plain(parameters)))
        except ValueError:
            # A list with a null cannot be in a TOML file, so these are not what it holds
            return written

    def _check_states_file(self, name: typing.Any) -> None:
        """
        :param name: The `states.file` a result file holds.
        :raises UnsafePathError: If it is not the name the states of a member get in this
            directory, in one of the formats: a result file that names another place would have a
            store of somewhere else read as the member's.
        """
        expected = {get_states_file(stem=self.files.states, format=fmt) for fmt in STATE_FORMATS}  # type: ignore[arg-type]
        if not isinstance(name, str) or name not in expected:
            raise UnsafePathError(
                f"A result file names {name!r} for the states of a member, which is none of "
                f"{sorted(expected)}."
            )

    def read_finished(self, *, member: Member, metrics: tuple[Metric, ...]) -> MemberResult | None:
        """
        Reads the result of a member an earlier run finished.

        :param member: The member.
        :param metrics: The metrics of this run, for the result's history.
        :returns: The result, `None` if the member did not finish, its file cannot be read, its
            parameters cannot be compared, or this run keeps histories and the member has none.
        :raises ValidationError: If the member had other parameters or another source then, or
            nothing but its position tells which member it is.
        """
        member_id = str(member.id)
        directory = self.get_member_directory(member_id)
        try:
            content = self._read_result_file(directory=directory)
            if content["format"] != RESULTS_FORMAT:
                raise ValueError(f"format {content['format']!r} is not {RESULTS_FORMAT}")
            if content["status"] != MemberState.FINISHED.value:
                return None

            summary = _load_run_summary(content["summary"])
            stored = dump_parameters(content["parameters"])
            fields = {
                "reason": _check_type(content.get("reason"), str, allow_none=True, name="reason"),
                "attempts": _check_type(content["attempts"], int, name="attempts"),
                "wall_time": _check_type(content["wall_time"], (int, float), name="wall_time"),
                "peak_memory": _check_type(
                    content.get("peak_memory"), (int, float), allow_none=True, name="peak_memory"
                ),
                "warnings": _check_strings(content.get("warnings", ()), name="warnings"),
            }
            if content.get("has_report", False) and not (directory / self.files.report).exists():
                raise ValueError(f"its summary vectors, {self.files.report}, are missing")
            if self.keeps_history and not (directory / self.files.history).exists():
                raise ValueError(
                    f"it has no history, {self.files.history}, and this run keeps one"
                )
            states = content.get("states")
            if self.states is not None and states is None:
                raise ValueError("it wrote no states, and this run keeps them")
            if states is not None:
                self._check_states_file(states["file"])
                fields.update(
                    states_file=states["file"],
                    state_count=int(states["count"]),
                    state_failures=int(states.get("failures", 0)),
                )
                if not (directory / states["file"]).exists():
                    # What the member did is known, so it is not run again for the lost states
                    logger.warning(
                        "Member %r finished earlier, but its states, %s, are gone: "
                        "`load_states()` will raise.",
                        member_id,
                        states["file"],
                    )
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(
                "Member %r is run again: its earlier result cannot be read: %s", member_id, error
            )
            return None

        parameters = dump_parameters(member.parameters)
        if stored != self._comparable(parameters=member.parameters, written=parameters):
            raise ValidationError(
                f"Member {member_id!r} finished earlier with other parameters ({stored}). Give it "
                "another id, or use another directory."
            )
        if is_opaque(parameters):
            logger.warning(
                "Member %r is run again: its parameters may differ from those of its earlier "
                "result (%s).",
                member_id,
                parameters,
            )
            return None

        source, earlier = self.sources[member_id], content.get("source")
        # The same deck found by its relative path, or by its content, at another mount point
        earlier_texts = {earlier, *content.get("source_alternatives", ())}
        is_same_deck = bool(earlier_texts & set(self.source_alternatives.get(member_id, ())))
        if earlier is not None and earlier != source and not is_same_deck:
            raise ValidationError(
                f"Member {member_id!r} finished earlier with another case: {earlier}, and now "
                f"{source}. A deck counts as the same if its absolute path, its path relative to "
                "the results directory, or its size and content match. Give it another id, or "
                "use another directory."
            )
        if (
            (earlier is None or is_opaque(source))
            and member_id in self.positional_ids
            and not member.parameters
        ):
            raise ValidationError(
                f"Member {member_id!r} finished earlier, but it only has its position for an id, "
                f"and nothing tells whether it still is the same ({source}). Give the members ids "
                "to resume them."
            )
        return MemberResult(
            id=member_id,
            status=MemberState.FINISHED,
            parameters=member.parameters,
            summary=summary,
            **fields,
            resumed=True,
            directory=directory,
            metrics=metrics,
            storage=self,
            files=self.files,
        )


_SUMMARY_TYPES: dict[str, tuple[typing.Any, Boolean]] = {
    "steps": (int, False),
    "rejections": (int, False),
    "newton_iterations": (int, False),
    "active_cells": (int, False),
    "time": ((int, float), False),
    "wall_time": ((int, float), False),
    "stopped_by_schedule": (bool, False),
    "stop_reason": (str, True),
    "maximum_mass_balance_error": ((int, float), False),
}
"""Types of the fields of a `RunSummary` that a result file holds, and whether each may be `None`."""


def _check_type(
    value: typing.Any, kind: typing.Any, *, name: str, allow_none: Boolean = False
) -> typing.Any:
    """
    :param value: What a result file holds.
    :param kind: The type or types it must have. A `bool` is not an `int` here.
    :param name: What it is called, for the message.
    :param allow_none: Whether `None` is accepted.
    :returns: The value.
    :raises ValueError: If it has another type.
    """
    if value is None and allow_none:
        return value
    allowed = kind if isinstance(kind, tuple) else (kind,)
    if (isinstance(value, bool) and bool not in allowed) or not isinstance(value, allowed):
        raise ValueError(
            f"{name!r} holds {value!r}, not a {' or '.join(t.__name__ for t in allowed)}"
        )
    return value


def _check_strings(value: typing.Any, *, name: str) -> tuple[str, ...]:
    """
    :returns: The strings of a list a result file holds.
    :raises ValueError: If it is not a list of strings.
    """
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name!r} does not hold a list of strings")
    return tuple(value)


def _load_run_summary(fields: typing.Mapping[str, typing.Any]) -> RunSummary:
    """
    Makes a `RunSummary` from its JSON object.

    :raises ValueError: If a field has the wrong type.
    """
    for name, (kind, allow_none) in _SUMMARY_TYPES.items():
        if name in fields:
            _check_type(fields[name], kind, allow_none=allow_none, name=name)
    rest = {
        name: value
        for name, value in fields.items()
        if name not in {"profile", "output_errors", "hints"}
    }
    summary = RunSummary(**to_tuples(rest))
    summary.output_errors = [OutputError(**error) for error in fields.get("output_errors") or ()]
    summary.hints = tuple(Hint(**hint) for hint in fields.get("hints") or ())
    profile = fields.get("profile")
    if profile is not None:
        summary.profile = RunProfile(
            accepted=list(profile["accepted"]),
            wasted=list(profile["wasted"]),
            setup_seconds=profile["setup_seconds"],
        )
    if fields.get("ledger") is not None:
        summary.ledger = MaterialBalanceLedger(**to_tuples(fields["ledger"]))
    return summary
