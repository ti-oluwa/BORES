"""The results directory of an ensemble, and going on from what an earlier run left in it."""

import json
import logging
import shutil
import tempfile
import typing
import weakref
from pathlib import Path

import attrs

from bores.errors import ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.results.base import MemberResult
from bores.simulation.ensemble.results.files import (
    EnsembleOutput,
    ResultFiles,
    to_plain,
    to_tuples,
    write_file,
)
from bores.simulation.ensemble.scheduler import MemberState
from bores.simulation.monitoring.metrics import Metric
from bores.solvers.ledger import MaterialBalanceLedger

__all__ = ["ResultsDirectory"]

logger = logging.getLogger(__name__)

RESULTS_FORMAT = 1
"""Version of the files of a results directory. It is fixed on purpose: it says how to read them, so
it is not a setting."""


def _dump_parameters(parameters: typing.Mapping[str, typing.Any]) -> str:
    """Writes parameters as text that is the same for equal ones, to compare them on a resume."""
    return json.dumps(dict(parameters), default=to_plain, sort_keys=True)


class ResultsDirectory:
    """Where an ensemble keeps its files. A temporary one is removed when nothing refers to it."""

    def __init__(self, *, output: EnsembleOutput, ensemble: Ensemble) -> None:
        """
        :param output: Where to write, and whether to go on from what is there.
        :param ensemble: The ensemble, for its name and members.
        :raises ValidationError: If the directory holds results and they are not to be resumed.
        """
        self.is_temporary = output.directory is None
        self.files = output.files
        if output.directory is None:
            self.path = Path(tempfile.mkdtemp(prefix="bores-ensemble-"))
            weakref.finalize(self, shutil.rmtree, self.path, ignore_errors=True)
        else:
            self.path = output.directory
            if (self.path / self.files.manifest).exists() and not output.resume:
                raise ValidationError(
                    f"{self.path} has the results of an ensemble already. Pass `resume=True` to "
                    "go on from them, or choose another directory."
                )
            self.path.mkdir(parents=True, exist_ok=True)
            if output.resume:
                self.files = self._read_files(default=self.files)

        manifest = {
            "format": RESULTS_FORMAT,
            "name": ensemble.name,
            "members": ensemble.member_ids,
            "files": {
                "result": self.files.result,
                "report": self.files.report,
                "history": self.files.history,
            },
        }
        write_file(
            path=self.path / self.files.manifest,
            content=json.dumps(manifest, indent=2).encode(),
        )

    def _read_files(self, *, default: ResultFiles) -> ResultFiles:
        """
        :param default: The names to use for what the manifest does not name.
        :returns: The file names the directory was written with, so that what is there is read
            as written. The `default` if there is no manifest or it names none.
        """
        try:
            names = json.loads((self.path / default.manifest).read_bytes())["files"]
            return ResultFiles(
                manifest=default.manifest,
                result=names["result"],
                report=names["report"],
                history=names["history"],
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
        """
        return self.path / "members" / member_id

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
            "parameters": dict(result.parameters),
            "summary": None if summary is None else attrs.asdict(summary),
            "failure": None if result.failure is None else attrs.asdict(result.failure),
        }
        result.directory.mkdir(parents=True, exist_ok=True)
        write_file(
            path=result.directory / self.files.result,
            content=json.dumps(content, default=to_plain, indent=2).encode(),
        )

    def read_finished(self, *, member: Member, metrics: tuple[Metric, ...]) -> MemberResult | None:
        """
        Reads the result of a member an earlier run finished.

        :param member: The member.
        :param metrics: The metrics of this run, for the result's history.
        :returns: The result, `None` if the member did not finish or its file cannot be read.
        :raises ValidationError: If the member had other parameters then.
        """
        member_id = str(member.id)
        directory = self.get_member_directory(member_id)
        try:
            content = json.loads((directory / self.files.result).read_bytes())
            if content["format"] != RESULTS_FORMAT:
                raise ValueError(f"format {content['format']!r} is not {RESULTS_FORMAT}")
            if content["status"] != MemberState.FINISHED.value:
                return None

            summary = _load_run_summary(content["summary"])
            stored = _dump_parameters(content["parameters"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(
                "Member %r is run again: its earlier result cannot be read: %s", member_id, error
            )
            return None

        if stored != _dump_parameters(member.parameters):
            raise ValidationError(
                f"Member {member_id!r} finished earlier with other parameters ({stored}). Give it "
                "another id, or use another directory."
            )
        return MemberResult(
            id=member_id,
            status=MemberState.FINISHED,
            parameters=member.parameters,
            summary=summary,
            reason=content["reason"],
            attempts=content["attempts"],
            wall_time=content["wall_time"],
            peak_memory=content["peak_memory"],
            resumed=True,
            directory=directory,
            metrics=metrics,
            storage=self,
            files=self.files,
        )


def _load_run_summary(fields: typing.Mapping[str, typing.Any]) -> RunSummary:
    """Makes a `RunSummary` from its JSON object."""
    summary = RunSummary(**to_tuples(fields))
    if fields["ledger"] is not None:
        summary.ledger = MaterialBalanceLedger(**to_tuples(fields["ledger"]))
    return summary
