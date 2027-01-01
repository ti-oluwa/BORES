"""
Summary and restart files written one for each report step, instead of one file for the run.

A summary file of a report step (`.S0001`, `.A0001` as text) holds the steps of that report step.
A restart file (`.X0001`, `.F0001`) holds one group, without the `SEQNUM` record a unified file
marks its groups with, as the number is in the name. One specification file serves them all.
"""

from pathlib import Path

import attrs

from bores.outputs.naming import CaseFiles, SeparateFile
from bores.outputs.restart import RestartFile, RestartLayout, RestartWriter
from bores.outputs.resume import SummaryCut, find_summary_cut
from bores.outputs.summary import SummaryLayout, SummaryWriter
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, UnitSystem

__all__ = [
    "SeparateRestartWriter",
    "SeparateSummaryCut",
    "SeparateSummaryWriter",
    "find_separate_restart_cut",
    "find_separate_summary_cut",
]


@attrs.frozen(kw_only=True, slots=True)
class SeparateSummaryCut:
    """Where the summary files of the report steps are cut back to."""

    cut: SummaryCut
    """The steps kept in all the files, with the byte offset and report number of the last file
    that keeps any."""

    later: tuple[Path, ...]
    """The files whose steps are all after the time, which are removed."""


def find_separate_summary_cut(
    *, files: CaseFiles, formatted: Boolean, time: Number
) -> SeparateSummaryCut | None:
    """
    Finds what to keep of the summary files of the report steps to continue a run from a time.

    :param files: The files of the case.
    :param formatted: Whether they are text.
    :param time: The elapsed time to keep up to, in the unit of the file.
    :returns: The cut, `None` if there are no such files.
    """
    found = files.separate_steps(SeparateFile.SUMMARY, formatted=formatted)
    if not found:
        return None

    rows = 0
    last = SummaryCut(rows=0, keep_until=0, last_time=None, last_report=0)
    later: list[Path] = []
    for step, path in found:
        cut = find_summary_cut(path=path, time=time)
        if cut.rows == 0:
            later.append(path)
            continue

        rows += cut.rows
        last = attrs.evolve(cut, last_report=step)

    return SeparateSummaryCut(cut=attrs.evolve(last, rows=rows), later=tuple(later))


def find_separate_restart_cut(
    *, files: CaseFiles, formatted: Boolean, time: Number
) -> tuple[list[tuple[int, Path, float]], list[Path]]:
    """
    Sorts the restart files of the report steps into those up to a time and those after it.

    :param files: The files of the case.
    :param formatted: Whether they are text.
    :param time: The elapsed time to keep up to, in the unit of the file.
    :returns: The report step, path and time of each file kept, in order, and the paths of the
        others, which are removed. A file with no whole group is one of the others.
    """
    kept: list[tuple[int, Path, float]] = []
    later: list[Path] = []
    for step, path in files.separate_steps(SeparateFile.RESTART, formatted=formatted):
        with RestartFile(path) as restart:
            if restart.cut_after(time=time)[0]:
                kept.append((step, path, float(restart.times[0])))
            else:
                later.append(path)
    return kept, later


class SeparateSummaryWriter:
    """
    Appends the steps of a summary to the file of the report step each belongs to, as a
    `SummaryWriter` does to one file.
    """

    def __init__(
        self,
        *,
        files: CaseFiles,
        layout: SummaryLayout,
        model_unit_system: UnitSystem,
        formatted: Boolean = False,
        cut: SummaryCut | None = None,
        sync_interval: Number = 30.0,
    ) -> None:
        """
        :param files: The files of the case.
        :param layout: The vectors of the files.
        :param model_unit_system: The unit system of the values that are appended.
        :param formatted: Whether to write text.
        :param cut: For a run that continues, what the files that are there keep.
        :param sync_interval: Seconds between the times a file is forced to disk, besides on
            close.
        """
        self.files = files
        """The files of the case."""

        self.layout = layout
        """The vectors of the files."""

        self.model_unit_system = model_unit_system
        """The unit system of the values."""

        self.formatted = formatted
        """Whether the files are text."""

        self.sync_interval = sync_interval
        """Seconds between the times a file is forced to disk."""

        self.step = 0 if cut is None else int(cut.rows)
        """The number of the next `MINISTEP`."""

        self.report: Integer = -1
        """The report step of the file that is open, `-1` for none."""

        self.writer: SummaryWriter | None = None
        """The writer of the file that is open."""

        if cut is not None and cut.rows:
            self.writer = self.open_writer(
                report=cut.last_report,
                append=True,
                keep_until=cut.keep_until,
            )
            self.report = cut.last_report

    def open_writer(
        self, *, report: Integer, append: Boolean = False, keep_until: Integer | None = None
    ) -> SummaryWriter:
        """
        Opens the file of one report step.

        :param report: The report step.
        :param append: Continue the file that is there.
        :param keep_until: With `append`, the byte offset to cut the file back to.
        :returns: Its writer.
        """
        return SummaryWriter(
            layout=self.layout,
            model_unit_system=self.model_unit_system,
            path=self.files.step_path(SeparateFile.SUMMARY, step=report, formatted=self.formatted),
            formatted=self.formatted,
            append=append,
            keep_until=keep_until,
            overwrite=not append,
            first_step=self.step,
            first_report=report if append else 0,
            sync_interval=self.sync_interval,
        )

    def add_step(
        self,
        *,
        time: Number,
        values: NumberArray[OneDimension],
        report: Integer,
        commit: Boolean = True,
    ) -> None:
        """
        Adds the values of every vector at one time to the file of its report step, as
        `SummaryWriter.add_step` does.

        :param time: The elapsed time, in the unit of the model.
        :param values: One value for each vector after `TIME` and `YEARS`.
        :param report: The report step the step belongs to.
        :param commit: Whether to write the step now.
        """
        if self.writer is None or report != self.report:
            self.close()
            self.writer = self.open_writer(report=report)
            self.report = report

        self.writer.add_step(time=time, values=values, report=report, commit=commit)
        self.step = self.writer.step

    def commit(self) -> None:
        """Writes the steps added so far and flushes them."""
        if self.writer is not None:
            self.writer.commit()
            self.step = self.writer.step

    def close(self) -> None:
        """Forces the file that is open to disk and closes it."""
        writer, self.writer = self.writer, None
        self.report = -1
        if writer is not None:
            writer.writer.close()


class SeparateRestartWriter:
    """Writes each group of a restart into a file of its own, numbered by its report step."""

    def __init__(
        self,
        *,
        files: CaseFiles,
        layout: RestartLayout,
        formatted: Boolean = False,
        sync_interval: Number = 30.0,
    ) -> None:
        """
        :param files: The files of the case.
        :param layout: What the groups share.
        :param formatted: Whether to write text.
        :param sync_interval: Seconds between the times a file is forced to disk.
        """
        self.files = files
        """The files of the case."""

        self.layout = layout
        """What the groups share."""

        self.formatted = formatted
        """Whether the files are text."""

        self.sync_interval = sync_interval
        """Seconds between the times a file is forced to disk."""

    def add_group(self, *, sequence: Integer, **group: object) -> None:
        """
        Writes one group into the file of its report step, as `RestartWriter.add_group` does.
        A group that cannot be written leaves no file.

        :param sequence: The number of the report step, `0` for the state at the start.
        :param group: The other arguments of `RestartWriter.add_group`.
        """
        path = self.files.step_path(SeparateFile.RESTART, step=sequence, formatted=self.formatted)
        writer = RestartWriter(
            layout=self.layout,
            path=path,
            formatted=self.formatted,
            overwrite=True,
            numbered=False,
            sync_interval=self.sync_interval,
        )
        try:
            writer.add_group(sequence=sequence, **group)  # type: ignore[arg-type]
            writer.close()
        except BaseException:
            writer.writer.close()
            path.unlink(missing_ok=True)
            raise

    def close(self) -> None:
        """Does nothing: each file is closed as it is written."""
