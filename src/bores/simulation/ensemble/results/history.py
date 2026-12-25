"""The steps of a member on disk: writing them as they come, and reading them back."""

import errno
import json
import shutil
import typing
from pathlib import Path

import attrs

from bores.filesystem.safety import open_new_text_file
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.results.files import (
    MAXIMUM_HISTORY_LINE_BYTES,
    to_plain,
    to_tuples,
)
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport
from bores.types import Integer

__all__ = ["HISTORY_MINIMUM_FREE_SPACE", "HISTORY_SPACE_CHECK_LINES", "HistoryWriter"]

HISTORY_MINIMUM_FREE_SPACE: Integer = 64 * 1024 * 1024
"""Bytes that must stay free on the disk of a history file. A history ends, with the error a full
disk gives, when the disk has less, so a long run does not take the last of it."""

HISTORY_SPACE_CHECK_LINES: Integer = 256
"""Lines written between two looks at the free space of the disk."""


class HistoryWriter(RunObserver):
    """Writes each report of a run to a file as it comes, so a run that is killed keeps the steps
    it took. `read_history` reads it. A line that cannot be written, as on a full disk, ends the
    file and not the run: `error` says so."""

    def __init__(
        self, *, path: Path, minimum_free_space: Integer = HISTORY_MINIMUM_FREE_SPACE
    ) -> None:
        """
        :param path: The file, made when the run starts.
        :param minimum_free_space: Bytes that must stay free on its disk. The file ends when it
            would take the disk below this.
        """
        self.path = path
        self.minimum_free_space = minimum_free_space
        self._lines = 0
        self.file: typing.TextIO | None = None
        self.last_step: Integer = 0
        """The last accepted step that was written."""
        self.error: Exception | None = None
        """Why the file ends before the run did, `None` if it does not."""

    def write(self, *, kind: str, report: RunInfo | StepReport | RejectionReport) -> None:
        """
        Appends one line.

        :param kind: `"info"`, `"step"` or `"rejection"`.
        :param report: What to write.
        """
        if self.file is None:
            return
        try:
            if self._lines % HISTORY_SPACE_CHECK_LINES == 0:
                free = shutil.disk_usage(self.path.parent).free
                if free < self.minimum_free_space:
                    raise OSError(
                        errno.ENOSPC,
                        f"{free:,} bytes are free and {self.minimum_free_space:,} must stay free",
                    )
            self._lines += 1
            fields = attrs.asdict(report, filter=lambda attribute, _: attribute.name != "runspec")
            line = {"kind": kind, **fields}
            self.file.write(json.dumps(line, default=to_plain) + "\n")
        except (OSError, TypeError, ValueError) as error:
            self.error = error
            self.close()

    def close(self) -> None:
        """Closes the file, if it is open."""
        file, self.file = self.file, None
        if file is None:
            return
        try:
            file.close()
        except OSError as error:
            # What the disk had no room for before is tried again here
            self.error = self.error or error

    def describe_error(self) -> str | None:
        """
        :returns: What is missing from the file and why, `None` if it is whole.
        """
        if self.error is None:
            return None
        return (
            f"The history ends at step {self.last_step}, since it could not be written: "
            f"{type(self.error).__name__}: {self.error}"
        )

    def on_run_start(self, info: RunInfo) -> None:
        try:
            # Line buffered, so what was written survives the process
            self.file = open_new_text_file(self.path, encoding="utf-8", buffering=1)
        except OSError as error:
            self.error = error
        self.write(kind="info", report=attrs.evolve(info, metrics=()))

    def on_step_accepted(self, report: StepReport) -> None:
        self.write(kind="step", report=report)
        if self.error is None:
            self.last_step = report.step

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.write(kind="rejection", report=report)

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        self.close()


def read_history(*, path: Path, metrics: tuple[Metric, ...]) -> HistoryObserver:
    """
    Rebuilds the history a `HistoryWriter` wrote. A last line cut short is left out.

    :param path: The file.
    :param metrics: The metrics of the run.
    :returns: An observer as if it had watched the run.
    :raises ValueError: If a line is longer than `MAXIMUM_HISTORY_LINE_BYTES`, is not JSON or is
        nested too deeply to be read.
    """
    history = HistoryObserver()
    with open(path, encoding="utf-8") as file:
        while line := file.readline(MAXIMUM_HISTORY_LINE_BYTES + 1):
            if len(line) > MAXIMUM_HISTORY_LINE_BYTES:
                raise ValueError(
                    f"{path} has a line over {MAXIMUM_HISTORY_LINE_BYTES:,} characters"
                )

            if not line.endswith("\n"):
                break
            try:
                fields = to_tuples(json.loads(line))
            except RecursionError as error:
                raise ValueError(f"{path} has a line nested too deeply to be read") from error

            kind = fields.pop("kind")
            if kind == "info":
                fields["metrics"] = metrics
                history.on_run_start(RunInfo(**fields))
            elif kind == "step":
                fields["wells"] = tuple(WellReport(**well) for well in fields["wells"])
                history.on_step_accepted(StepReport(**fields))
            else:
                history.on_step_rejected(RejectionReport(**fields))
    return history
